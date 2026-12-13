"""Тесты пайплайна (P2). Не зависят от приватного кэша: HTML-фикстуры в файле.

Запуск: python -m unittest discover -s tests -v
"""
from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.collect import parse_article
from src.common import comment_url
from src.evaluate import prf
from src.html_text import clean_v1, extract, map_span
from src.mapping import opencorpora_to_ud
from src.scoring import compare
from src.tokenizer import (coverage_gaps, normalize_form, tokenize_hybrid,
                           tokenize_razdel, tokenize_re)

ARTICLE_HTML = """
<html><head><title>Тест</title></head><body>
<h1 class="tm-title">Тестовая статья</h1>
<span class="tm-article-datetime-published"><time datetime="2026-01-02T03:04:05Z">2 янв</time></span>
<section class="tm-comment-thread">
  <article class="tm-comment-thread__comment" id="100">
    <a class="tm-user-info__username" href="/ru/users/a/">author_a</a>
    <time datetime="2026-01-02T04:00:00Z">4:00</time>
    <div class="tm-comment__body-content">
      <p>Первый комментарий.</p>
    </div>
  </article>
  <div class="tm-comment-thread__children">
    <section class="tm-comment-thread">
      <article class="tm-comment-thread__comment" id="101">
        <a class="tm-user-info__username" href="/ru/users/b/">author_b</a>
        <time datetime="2026-01-02T04:05:00Z">4:05</time>
        <div class="tm-comment__body-content">
          <blockquote><p>Первый комментарий.</p></blockquote>
          <p>Мой ответ с <code>inline_code</code> и ссылкой
             <a href="https://example.org">тут</a>.</p>
          <p>Код:</p><pre><code>print(1)</code></pre>
          <figure><img alt="схема"/></figure>
          <details><summary>Спойлер</summary>Авторский текст спойлера.</details>
        </div>
      </article>
      <div class="tm-comment-thread__children">
        <section class="tm-comment-thread">
          <article class="tm-comment-thread__comment" id="102">
            <a class="tm-user-info__username" href="/ru/users/c/">author_c</a>
            <time datetime="2026-01-02T04:10:00Z">4:10</time>
            <div class="tm-comment__body-content"><p>Третий уровень.</p></div>
          </article>
        </section>
      </div>
    </section>
  </div>
</section>
</body></html>
"""


class TestCollect(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.article, cls.rows = parse_article(
            ARTICLE_HTML, "avito_1",
            "https://habr.com/ru/companies/avito/articles/1/comments/")

    def test_tree(self):
        by_id = {r["comment_id"]: r for r in self.rows}
        self.assertEqual(by_id["100"]["parent_id"], None)
        self.assertEqual(by_id["101"]["parent_id"], "100")
        self.assertEqual(by_id["102"]["parent_id"], "101")
        self.assertEqual(by_id["102"]["depth"], 2)
        self.assertEqual(by_id["102"]["thread_id"], "100")
        self.assertEqual(by_id["100"]["thread_id"], "100")

    def test_url_preserves_company_path(self):
        self.assertEqual(self.rows[0]["source_url"],
                         "https://habr.com/ru/companies/avito/articles/1/#comment_100")
        self.assertEqual(comment_url("https://habr.com/ru/articles/9/comments/", "7"),
                         "https://habr.com/ru/articles/9/#comment_7")

    def test_quote_excluded_from_author(self):
        c = next(r for r in self.rows if r["comment_id"] == "101")
        self.assertNotIn("Первый комментарий", c["raw_text"])
        self.assertIn("Первый комментарий", c["raw_text_full"])
        self.assertIn("Мой ответ", c["raw_text"])
        self.assertTrue(c["has_quote"])

    def test_no_word_gluing(self):
        c = next(r for r in self.rows if r["comment_id"] == "101")
        # слова по краям удалённых элементов не склеиваются
        self.assertNotIn("ссылкойтут", c["raw_text"])
        self.assertIn("ссылкой", c["raw_text"])
        self.assertIn("тут", c["raw_text"])

    def test_media_placeholder_outside_author(self):
        c = next(r for r in self.rows if r["comment_id"] == "101")
        self.assertNotIn("изображение", c["raw_text"])
        self.assertIn("изображение", c["raw_text_full"])

    def test_spoiler_kept_with_type(self):
        c = next(r for r in self.rows if r["comment_id"] == "101")
        self.assertIn("спойлера", c["raw_text"])
        self.assertTrue(any(s["kind"] == "spoiler" for s in c["segments"]))


class TestHtmlText(unittest.TestCase):
    def test_nfc_many_to_one(self):
        clean, runs = clean_v1("е\u0308то")
        self.assertEqual(clean, "ёто")
        self.assertEqual(map_span(runs, 0, 1), (0, 2))

    def test_zwj_preserved(self):
        clean, _ = clean_v1("👩\u200d💻")
        self.assertIn("\u200d", clean)

    def test_zero_width_and_nbsp(self):
        clean, _ = clean_v1("ко\u200bд\u00a0и ещё")
        self.assertEqual(clean, "код и ещё")

    def test_paragraphs(self):
        clean, _ = clean_v1("раз\n\n\n\nдва")
        self.assertEqual(clean, "раз\n\nдва")

    def test_quotes_and_code(self):
        ext = extract("<p>Я</p><blockquote>цитата</blockquote>"
                      "<pre>code</pre><p>ответ</p>")
        # абзацы сохраняются, слова не склеиваются
        self.assertEqual(ext["author_text_exact"].replace("\n", " ").strip(), "Я  ответ")
        self.assertNotIn("Яответ", ext["author_text_exact"].replace(" ", ""))
        self.assertIn("цитата", ext["full_text_exact"])
        self.assertIn("code", ext["full_text_exact"])


class TestTokenizer(unittest.TestCase):
    def test_hyphen_single(self):
        for t in ("кто-нибудь", "вайб-кодинг", "чуть-чуть"):
            self.assertEqual([x["surface"] for x in tokenize_re(t)], [t])
            self.assertEqual([x["surface"] for x in tokenize_razdel(t)], [t])

    def test_t2_protects_url_and_path(self):
        t2 = [x["surface"] for x in tokenize_hybrid(
            "см. https://habr.com/ru/articles/1/. и src/main.py")]
        self.assertIn("https://habr.com/ru/articles/1/", t2)
        self.assertIn("src/main.py", t2)
        self.assertNotIn("https", t2)

    def test_coverage_no_gaps(self):
        for text in ("¯\\_(ツ)_/¯", "DoDы", "70-80", "👩\u200d💻"):
            for fn in (tokenize_re, tokenize_razdel, tokenize_hybrid):
                self.assertEqual(coverage_gaps(text, fn(text)), [], (text, fn))

    def test_normalization_flags(self):
        form, flags = normalize_form("нууу")
        self.assertEqual(form, "ну")
        self.assertIn("repeat_collapsed", flags)


class TestScoring(unittest.TestCase):
    def gold(self, **kw):
        base = {"lemma": "код", "upos": "NOUN",
                "feats": "Animacy=Inan,Case=Nom,Gender=Masc,Number=Sing",
                "alt": "", "note": ""}
        base.update(kw)
        return base

    def pred(self, **kw):
        base = {"lemma": "код", "upos": "NOUN",
                "feats": "Animacy=Inan,Case=Nom,Gender=Masc,Number=Sing"}
        base.update(kw)
        return base

    def test_voice_error_detected(self):
        g = self.gold(upos="VERB", lemma="закрыть",
                      feats="Aspect=Perf,Tense=Past,VerbForm=Part,Voice=Pass")
        p = self.pred(upos="VERB", lemma="закрыть",
                      feats="Aspect=Perf,Tense=Past,VerbForm=Part,Voice=Act")
        self.assertFalse(compare(g, p)["full_strict"])

    def test_missing_required_feature(self):
        g = self.gold(feats="Case=Acc,Number=Sing")
        p = self.pred(feats="Number=Sing")
        r = compare(g, p)
        self.assertFalse(r["full_strict"])
        self.assertIn("Case", r["missing_features"])

    def test_alternative_counts_as_lenient(self):
        g = self.gold(upos="ADV", lemma="пофиг", feats="", alt="PRED")
        p = self.pred(upos="ADV", lemma="пофиг", feats="")
        self.assertTrue(compare(g, p)["full_strict"])
        g2 = self.gold(upos="ADV", lemma="пофиг", feats="", alt="ADV:Case=Nom")
        self.assertTrue(compare(g2, p)["full_lenient"])

    def test_yo_and_pos_error(self):
        g = self.gold(lemma="молодёжь")
        p = self.pred(lemma="молодежь", upos="PROPN")
        r = compare(g, p)
        self.assertFalse(r["lemma_ok"])
        self.assertTrue(r["lemma_ok_no_yo"])
        self.assertFalse(r["full_strict"])

    def test_not_aligned(self):
        r = compare(self.gold(), None)
        self.assertFalse(r["aligned"])
        self.assertFalse(r["full_strict"])

    def test_prf(self):
        self.assertAlmostEqual(prf(10, 10, 5)["f1"], 0.5)
        self.assertEqual(prf(4, 4, 4)["f1"], 1.0)
        self.assertEqual(prf(0, 0, 0)["f1"], 0.0)


class TestTaxonomySpanKey(unittest.TestCase):
    def test_spans_not_ordinals(self):
        """Разная первый токен, одинаковые последующие spans — сдвига нет."""
        from src.scoring import index_predictions
        preds = [
            {"doc_id": "d", "start": 0, "end": 3, "lemma": "a", "upos": "X", "feats": ""},
            {"doc_id": "d", "start": 4, "end": 7, "lemma": "b", "upos": "X", "feats": ""},
        ]
        idx = index_predictions(preds)
        self.assertEqual(idx[("d", 4, 7)]["lemma"], "b")
        self.assertNotIn(("d", 1, 2), idx)


class TestGoldAndArtifacts(unittest.TestCase):
    def test_alignment_clean(self):
        rep = json.loads((ROOT / "data/gold/gold_alignment_report.json")
                         .read_text(encoding="utf-8"))
        self.assertEqual(rep["problems"], [])
        self.assertEqual(rep["status"], "ok")

    def test_gold_spans_match_text(self):
        texts = json.loads((ROOT / "data/gold/doc_texts.json")
                           .read_text(encoding="utf-8"))
        with open(ROOT / "data/gold/gold_tokens.csv", encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                text = texts["natural"].get(r["doc_id"]) or texts["synthetic"][r["doc_id"]]
                s, e = int(r["start"]), int(r["end"])
                self.assertEqual(text[s:e], r["surface"], r["doc_id"])

    def test_synthetic_processed_by_all_models(self):
        syn = {f"syn{i:02d}" for i in range(1, 16)}
        for model in ("M0", "M0raw", "M0_T2", "M1", "M2a", "M2b", "M2c"):
            path = ROOT / "data/processed" / f"tokens_{model}.jsonl"
            if not path.exists():
                self.skipTest(f"нет {path.name}")
            docs = set()
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    d = json.loads(line)
                    if d["is_synthetic"]:
                        docs.add(d["doc_id"])
            self.assertEqual(docs, syn, model)

    def test_wsd_artifact(self):
        w = json.loads((ROOT / "results/wsd_mini_experiment.json")
                       .read_text(encoding="utf-8"))
        self.assertGreaterEqual(w["n"], 8)
        self.assertIn("coverage", w)
        self.assertIn("precision_covered", w)
        for case in w["cases"]:
            self.assertIn("abstain_reason", case)
            self.assertIsNotNone(case["expected"]) if case["origin"] != "synthetic_control" else None


class TestWsdRule(unittest.TestCase):
    def setUp(self):
        from src.phenomena import sense_of, tokenize_words
        self.sense_of = sense_of
        self.words = tokenize_words

    def span(self, text, word):
        return next((s, e) for s, e, w in self.words(text) if w == word)

    def test_two_senses(self):
        t1 = "У агента другой ключ API."
        self.assertEqual(self.sense_of(t1, self.span(t1, "ключ"))[0], "credential")
        t2 = "В лесу бьёт ключ."
        self.assertEqual(self.sense_of(t2, self.span(t2, "ключ"))[0], "spring")

    def test_abstain_without_markers(self):
        t = "Ключ от квартиры лежит в кармане."
        pred, _, reason = self.sense_of(t, self.span(t, "ключ"))
        self.assertIsNone(pred)
        self.assertEqual(reason, "no_markers")

    def test_conflict_abstains(self):
        t = "Я сохранил код, а потом приготовил суп из репы."
        pred, _, reason = self.sense_of(t, self.span(t, "репы"))
        self.assertIsNone(pred)
        self.assertEqual(reason, "conflict")

    def test_window_ignores_far_marker(self):
        t = "api " + "слово " * 12 + "ключ тут"
        pred, _, reason = self.sense_of(t, self.span(t, "ключ"))
        self.assertIsNone(pred)
        self.assertEqual(reason, "no_markers")



class TestHumanReview(unittest.TestCase):
    """Ревью пользователя — постоянный слой: применяется и не затирается агентом."""

    def clean(self, v):
        return (v or "").replace("|", ";").replace("\n", " ").strip()

    def test_gold_matches_human_review(self):
        import csv
        rev = {(r["doc_id"], str(int(r["tok_id"]))): r for r in csv.DictReader(
            open(ROOT / "data/gold/human_review.csv", encoding="utf-8-sig"))}
        gold = list(csv.DictReader(
            open(ROOT / "data/gold/gold_tokens.csv", encoding="utf-8-sig")))
        self.assertEqual(len(gold), 622)
        diffs = []
        for g in gold:
            key = (g["doc_id"], g["tok_id"])
            r = rev.get(key)
            if r is None:
                diffs.append((key, "нет в ревью"))
                continue
            for f in ("lemma", "upos", "feats", "alt"):
                if self.clean(r[f]) != self.clean(g[f]):
                    diffs.append((key, f, g[f], r[f]))
        self.assertEqual(diffs, [])
        self.assertEqual({g["annotation_status"] for g in gold}, {"human_verified"})

    def test_apply_is_idempotent(self):
        import subprocess
        stats_path = ROOT / "data/gold/human_review_stats.json"
        env = {"PYTHONPATH": str(ROOT), "PYTHONIOENCODING": "utf-8"}
        import os
        subprocess.run([sys.executable, str(ROOT / "src/apply_human_review.py")],
                       cwd=ROOT, env={**os.environ, **env}, check=True,
                       capture_output=True)
        first = json.loads(stats_path.read_text(encoding="utf-8"))
        subprocess.run([sys.executable, str(ROOT / "src/apply_human_review.py")],
                       cwd=ROOT, env={**os.environ, **env}, check=True,
                       capture_output=True)
        second = json.loads(stats_path.read_text(encoding="utf-8"))
        self.assertEqual(second["files_changed"], 0)
        self.assertEqual(first["manual_decisions"], 38)

    def test_agent_keeps_human_rows(self):
        import hashlib
        import subprocess
        import os
        def digest(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()
        paths = [ROOT / "data/gold/gold_annotations.tsv",
                 ROOT / "data/gold/gold_synthetic.tsv"]
        before = [digest(p) for p in paths]
        env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONIOENCODING": "utf-8"}
        subprocess.run([sys.executable, str(ROOT / "src/gold_audit.py")],
                       cwd=ROOT, env=env, check=True, capture_output=True)
        subprocess.run([sys.executable, str(ROOT / "src/apply_human_review.py")],
                       cwd=ROOT, env=env, check=True, capture_output=True)
        after = [digest(p) for p in paths]
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
