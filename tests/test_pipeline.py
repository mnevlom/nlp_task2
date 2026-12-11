"""Тесты пайплайна на маленьких известных примерах.

Запуск:  python -m unittest discover -s tests -v
Проверяются именно те свойства, которые ТЗ требует зафиксировать:
сохранение родительских связей, HTML/Unicode, дефисные формы,
выравнивание токенов и расчёт метрик.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.collect import parse_article
from src.evaluate import prf
from src.mapping import feats_to_str, opencorpora_to_ud
from src.preprocess import clean_v1, html_to_exact_text
from src.tokenizer import normalize_form, tokenize_razdel, tokenize_re


HTML_CACHE = ROOT / "data/raw/html/vibe_1047830.html"


@unittest.skipUnless(HTML_CACHE.exists(),
                     "нет кэша HTML (в публичном репозитории он не хранится); "
                     "запустите python run_all.py с сетью")
class TestParents(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        html = HTML_CACHE.read_text(encoding="utf-8")
        cls.article, cls.rows = parse_article(html, "vibe_1047830",
                                              "https://habr.com/ru/articles/1047830/comments/")

    def test_counts(self):
        self.assertEqual(len(self.rows), 158)

    def test_no_orphans_and_single_root(self):
        ids = {r["comment_id"] for r in self.rows}
        for r in self.rows:
            if r["parent_id"] is not None:
                self.assertIn(r["parent_id"], ids)
                self.assertNotEqual(r["parent_id"], r["comment_id"])

    def test_roots_have_thread_self(self):
        roots = [r for r in self.rows if r["parent_id"] is None]
        self.assertEqual(len(roots), 40)
        for r in roots:
            self.assertEqual(r["thread_id"], r["comment_id"])
            self.assertEqual(r["depth"], 0)

    def test_depth_consistency(self):
        by_id = {r["comment_id"]: r for r in self.rows}
        for r in self.rows:
            if r["parent_id"]:
                self.assertEqual(r["depth"], by_id[r["parent_id"]]["depth"] + 1)
                self.assertEqual(r["thread_id"], by_id[r["parent_id"]]["thread_id"])


class TestHtmlAndUnicode(unittest.TestCase):
    def test_entities_decoded_once(self):
        html = "<div><p>a &amp;lt; b</p></div>"
        self.assertEqual(html_to_exact_text(html), "a &lt; b")

    def test_yo_and_nbsp_preserved(self):
        clean, _ = clean_v1("Всё\u00a0хорошо,\u00a0ёжик")
        self.assertIn("ё", clean)
        self.assertNotIn("\u00a0", clean)
        self.assertEqual(clean, "Всё хорошо, ёжик")

    def test_zero_width_removed(self):
        clean, _ = clean_v1("ко\u200bд")
        self.assertEqual(clean, "код")

    def test_paragraph_kept(self):
        clean, _ = clean_v1("первый\n\n\n\nвторой")
        self.assertEqual(clean, "первый\n\nвторой")

    def test_pos_map_runs(self):
        # карта позиций позиционная: символ может быть заменён (nbsp -> пробел),
        # но индекс в исходной строке должен совпадать
        raw = "a   b\u00a0c"
        clean, runs = clean_v1(raw)
        self.assertEqual(clean, "a b c")
        covered = []
        for cs, rs, ln in runs:
            covered.extend(range(cs, cs + ln))
            for k in range(ln):
                got, want = clean[cs + k], raw[rs + k]
                self.assertTrue(got == want or (got == " " and want.isspace()),
                                f"{cs + k}: {got!r} vs {want!r}")
        self.assertEqual(sorted(covered), list(range(len(clean))))


class TestTokenization(unittest.TestCase):
    def test_hyphen_forms_single_token(self):
        for tok in ("кто-нибудь", "вайб-кодинг", "ИИ-агент", "чуть-чуть"):
            t0 = [t["surface"] for t in tokenize_re(tok)]
            t1 = [t["surface"] for t in tokenize_razdel(tok)]
            self.assertEqual(t0, [tok])
            self.assertEqual(t1, [tok])

    def test_url_single_token(self):
        t0 = tokenize_re("см. https://habr.com/ru/articles/1/ тут")
        urls = [t["surface"] for t in t0 if t["kind"] == "url"]
        self.assertEqual(urls, ["https://habr.com/ru/articles/1/"])

    def test_repeat_normalization(self):
        form, flags = normalize_form("нууу")
        self.assertEqual(form, "ну")
        self.assertIn("repeat_collapsed", flags)

    def test_mixed_class(self):
        t = tokenize_re("JS-слоп")
        self.assertEqual(t[0]["kind"], "word_mixed")


class TestMapping(unittest.TestCase):
    def test_pymorphy_tags_match_ud(self):
        import pymorphy3
        morph = pymorphy3.MorphAnalyzer()
        cases = {
            "модели": ("NOUN", {"Case"}),
            "красивый": ("ADJ", {"Case", "Gender"}),
            "закрыт": ("VERB", {"VerbForm", "Variant"}),
            "бежать": ("VERB", {"VerbForm"}),
            "и": ("CCONJ", set()),
            "который": ("DET", set()),
        }
        for word, (upos, feats) in cases.items():
            got = None
            for p in morph.parse(word):
                u, f, _ = opencorpora_to_ud(p.tag)
                if u == upos and feats.issubset(f):
                    got = (u, f)
                    break
            self.assertIsNotNone(got, f"{word} не дал ожидаемого {upos}")

    def test_finite_verb_has_fin(self):
        import pymorphy3
        morph = pymorphy3.MorphAnalyzer()
        upos, feats, _ = opencorpora_to_ud(morph.parse("делает")[0].tag)
        self.assertEqual(upos, "VERB")
        self.assertEqual(feats.get("VerbForm"), "Fin")

    def test_punctuation_mapped(self):
        import pymorphy3
        morph = pymorphy3.MorphAnalyzer()
        upos, _, _ = opencorpora_to_ud(morph.parse(".")[0].tag)
        self.assertEqual(upos, "PUNCT")


class TestMetrics(unittest.TestCase):
    def test_prf_simple(self):
        r = prf(n_gold=10, n_pred=10, n_tp=5)
        self.assertAlmostEqual(r["precision"], 0.5)
        self.assertAlmostEqual(r["recall"], 0.5)
        self.assertAlmostEqual(r["f1"], 0.5)

    def test_prf_perfect_and_empty(self):
        self.assertEqual(prf(4, 4, 4)["f1"], 1.0)
        self.assertEqual(prf(0, 0, 0)["f1"], 0.0)

    def test_gold_alignment_is_clean(self):
        rep = json.loads((ROOT / "data/gold/gold_alignment_report.json")
                         .read_text(encoding="utf-8"))
        self.assertEqual(rep["problems"], [])
        self.assertGreater(rep["natural_tokens"], 400)
        self.assertGreater(rep["synthetic_tokens"], 80)


if __name__ == "__main__":
    unittest.main()

