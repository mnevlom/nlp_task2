"""Шаг 7. Морфоанализ: M0 (pymorphy3), M1 (natasha), M2a/M2b (гибрид).

M0  — словарный baseline: токены Razdel, pymorphy3, первый разбор + все альтернативы.
M1  — контекстная модель: сегментация и тегирование natasha, лемма через MorphVocab.
M2a — M1 + лемматизация, согласованная с контекстной частью речи (pymorphy выбирает
      лемму среди разборов, у которых UPOS совпадает с решением natasha).
M2b — M2a + «спасение» токенов, которые natasha пометила как X: для них берётся
      словарный разбор pymorphy, если он есть (иначе токен остаётся X).
M2a и M2b задуманы как абляции: меняется ровно один компонент.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pymorphy3
from natasha import (Doc, MorphVocab, NewsEmbedding, NewsMorphTagger,
                     Segmenter)

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.common import PROCESSED, ensure_dirs, env_versions, read_jsonl, write_jsonl
    from src.mapping import (feats_to_str, opencorpora_to_ud, parse_feats)
    from src.tokenizer import normalize_form, tokenize_razdel
else:
    from .common import PROCESSED, ensure_dirs, env_versions, read_jsonl, write_jsonl
    from .mapping import feats_to_str, opencorpora_to_ud, parse_feats
    from .tokenizer import normalize_form, tokenize_razdel

PYMORPH_VERSION = "pymorphy3+dict OpenCorpora"


class DictAnalyzer:
    def __init__(self) -> None:
        self.morph = pymorphy3.MorphAnalyzer()

    def analyze(self, form: str) -> dict:
        parses = self.morph.parse(form)
        alts = []
        for p in parses:
            upos, feats, unmapped = opencorpora_to_ud(p.tag)
            methods = [m[0].__class__.__name__ for m in p.methods_stack]
            # «словарность» строго: UnknownPrefixAnalyzer разбирает слово как
            # «неизвестная приставка + известное слово», это НЕ словарная статья
            if "UnknownPrefixAnalyzer" in methods:
                method = "prefix_guess"
            elif "FakeDictionary" in methods and "KnownSuffixAnalyzer" in methods:
                method = "suffix_guess"
            elif "DictionaryAnalyzer" in methods:
                method = "dictionary"
            elif "KnownPrefixAnalyzer" in methods:
                method = "known_prefix_guess"
            else:
                method = "other_guess"
            in_dict = method == "dictionary"
            alts.append({
                "lemma": p.normal_form, "upos": upos, "feats": feats_to_str(feats),
                "score": round(float(p.score), 4), "raw_tag": str(p.tag),
                "in_dict": in_dict, "method": method, "unmapped": unmapped,
            })
        best = alts[0]
        return {
            "lemma": best["lemma"], "upos": best["upos"], "feats": best["feats"],
            "raw_tag": best["raw_tag"], "alternatives": alts,
            "in_dict": best["in_dict"], "method": best["method"],
        }


class ContextAnalyzer:
    def __init__(self) -> None:
        self.seg = Segmenter()
        self.vocab = MorphVocab()
        self.emb = NewsEmbedding()
        self.tagger = NewsMorphTagger(self.emb)

    def analyze(self, text: str) -> list[dict]:
        doc = Doc(text)
        doc.segment(self.seg)
        doc.tag_morph(self.tagger)
        out = []
        for tok in doc.tokens:
            feats = dict(tok.feats or {})
            lemma = ""
            try:
                lemma = self.vocab.lemmatize(tok.text, tok.pos, feats) or ""
            except Exception:
                lemma = ""
            out.append({
                "start": tok.start, "end": tok.stop, "surface": tok.text,
                "lemma": lemma, "upos": tok.pos, "feats": feats_to_str(feats),
                "raw_tag": f"{tok.pos} {' '.join(sorted(feats))}".strip(),
            })
        return out


def pick_lemma_by_pos(cand: dict, want_upos: str, want_feats: dict) -> dict | None:
    """Лучший разбор pymorphy с той же частью речи, что предсказала natasha."""
    best = None
    for alt in cand["alternatives"]:
        if alt["upos"] != want_upos:
            continue
        af = parse_feats(alt["feats"])
        agree = 0
        for key in ("Case", "Number", "Gender", "Tense"):
            if key in want_feats and key in af:
                agree += int(af[key] == want_feats[key])
        score = agree * 10 + alt["score"]
        if best is None or score > best[0]:
            best = (score, alt)
    return best[1] if best else None


def run(comments: list[dict], version: str, mode: str) -> list[dict]:
    dict_an = DictAnalyzer()
    ctx_an = ContextAnalyzer() if mode != "M0" else None
    rows: list[dict] = []
    for c in comments:
        text = c["text"]
        cid = c["comment_id"]
        if mode == "M0":
            preds = []
            for tok in tokenize_razdel(text):
                res = dict_an.analyze(tok["form_norm"])
                feats = parse_feats(res["feats"])
                preds.append({
                    "start": tok["start"], "end": tok["end"],
                    "surface": tok["surface"], "lemma": res["lemma"],
                    "upos": res["upos"], "feats": feats_to_str(feats),
                    "raw_tag": res["raw_tag"], "alternatives": res["alternatives"],
                    "is_guess": not res["in_dict"], "method": res["method"],
                    "token_kind": tok["kind"],
                })
        else:
            preds = []
            for tok in ctx_an.analyze(text):
                surface = tok["surface"]
                form, _flags = normalize_form(surface)
                cand = dict_an.analyze(form)
                lemma, upos, feats = tok["lemma"], tok["upos"], tok["feats"]
                is_guess = False
                if mode in ("M2a", "M2b"):
                    want = parse_feats(feats)
                    chosen = pick_lemma_by_pos(cand, upos, want)
                    if chosen is not None:
                        lemma = chosen["lemma"]
                    elif mode == "M2b":
                        # правило для аббревиатур и смешанных латино-кириллических
                        # написаний: леммой считается сама форма. Основание: словарь
                        # трактует «ИИ» как форму слова «ия», а дефисные гибриды
                        # не склоняются; см. журнал исследований.
                        is_upper = (surface.isupper() and len(surface) >= 2
                                    and any(c.isalpha() for c in surface))
                        mixed = (re.search(r"[A-Za-z]", surface) is not None
                                 and re.search(r"[А-Яа-яЁё]", surface) is not None)
                        if (is_upper or mixed) and upos in ("NOUN", "PROPN", "X"):
                            lemma = surface.lower()
                    if upos == "X":
                        is_guess = True
                preds.append({
                    "start": tok["start"], "end": tok["end"], "surface": surface,
                    "lemma": lemma, "upos": upos, "feats": feats,
                    "raw_tag": tok["raw_tag"], "alternatives": cand["alternatives"],
                    "is_guess": is_guess, "token_kind": None,
                })
        for i, p in enumerate(preds):
            p.update({"comment_id": cid, "model": version, "tok_id": i,
                      "sent_id": next((s["sent_id"] for s in c["sentences"]
                                       if s["start"] <= p["start"] < s["end"]), -1)})
        rows.extend(preds)
    return rows


def main() -> None:
    ensure_dirs()
    comments = read_jsonl(PROCESSED / "tokens.jsonl")
    versions = env_versions()
    for name, mode in [("tokens_M0.jsonl", "M0"), ("tokens_M1.jsonl", "M1"),
                       ("tokens_M2a.jsonl", "M2a"), ("tokens_M2b.jsonl", "M2b")]:
        rows = run(comments, mode, mode)
        write_jsonl(PROCESSED / name, rows)
        print(name, len(rows))
    (PROCESSED / "morph_env.json").write_text(
        json.dumps(versions, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()






