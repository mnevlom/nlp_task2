"""Шаг 7. Морфоанализ: M0, M0_raw, M0_T2, M1, M2a, M2b, M2c.

* M0      — pymorphy3 на токенах T1, вход после нормализации (повтор букв).
* M0_raw  — то же, но вход без нормализации: абляция нормализации.
* M0_T2   — pymorphy3 на токенах T2: изолирует эффект токенизации.
* M1      — natasha: собственная сегментация, контекстные POS/граммемы, MorphVocab.
* M2a     — M1 + лемма из разбора pymorphy, согласованного по POS (soft score).
* M2b     — M2a + правило аббревиатур/смешанных написаний (отклонено ранее,
             сохранено как зафиксированная абляция).
* M2c     — M1 + осторожный выбор леммы: кандидат принимается, только если
             нет противоречий по Case/Number/Gender/Tense/Person.

Сегментация natasha на этом корпусе совпадает с Razdel (проверено: 5465/5465
спанов), поэтому M1 можно сопоставлять с T1 по интервалам; T2 проверяется
отдельно на M0.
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
    from src.common import (PROCESSED, ensure_dirs, env_versions, read_jsonl,
                            write_jsonl)
    from src.mapping import feats_to_str, opencorpora_to_ud, parse_feats
    from src.tokenizer import normalize_form
else:
    from .common import (PROCESSED, ensure_dirs, env_versions, read_jsonl,
                         write_jsonl)
    from .mapping import feats_to_str, opencorpora_to_ud, parse_feats
    from .tokenizer import normalize_form

MATCH_FEATURES = ("Case", "Number", "Gender", "Tense", "Person")


class DictAnalyzer:
    def __init__(self) -> None:
        self.morph = pymorphy3.MorphAnalyzer()

    def analyze(self, form: str) -> dict:
        alts = []
        for p in self.morph.parse(form):
            upos, feats, unmapped = opencorpora_to_ud(p.tag)
            methods = [m[0].__class__.__name__ for m in p.methods_stack]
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
            alts.append({
                "lemma": p.normal_form, "upos": upos, "feats": feats_to_str(feats),
                "score": round(float(p.score), 4), "raw_tag": str(p.tag),
                "in_dict": method == "dictionary", "method": method,
                "unmapped": unmapped,
            })
        best = alts[0]
        return {"lemma": best["lemma"], "upos": best["upos"], "feats": best["feats"],
                "raw_tag": best["raw_tag"], "alternatives": alts,
                "in_dict": best["in_dict"], "method": best["method"]}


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
            try:
                lemma = self.vocab.lemmatize(tok.text, tok.pos, feats) or ""
            except Exception as exc:  # не маскируем пустой строкой без диагностики
                lemma = ""
                print(f"lemma error {tok.text!r}: {type(exc).__name__}", file=sys.stderr)
            out.append({"start": tok.start, "end": tok.stop, "surface": tok.text,
                        "lemma": lemma, "upos": tok.pos, "feats": feats_to_str(feats),
                        "raw_tag": f"{tok.pos} {' '.join(sorted(feats))}".strip()})
        return out


def pick_lemma_soft(cand: dict, want_upos: str, want_feats: dict) -> dict | None:
    """M2a: мягкий выбор (agree*10 + score), как в первой версии."""
    best = None
    for alt in cand["alternatives"]:
        if alt["upos"] != want_upos:
            continue
        af = parse_feats(alt["feats"])
        agree = sum(1 for k in MATCH_FEATURES
                    if k in want_feats and k in af and af[k] == want_feats[k])
        score = agree * 10 + alt["score"]
        if best is None or score > best[0]:
            best = (score, alt)
    return best[1] if best else None


def pick_lemma_strict(cand: dict, want_upos: str, want_feats: dict) -> dict | None:
    """M2c: кандидат отвергается при любом противоречии по общей категории."""
    for alt in cand["alternatives"]:
        if alt["upos"] != want_upos:
            continue
        af = parse_feats(alt["feats"])
        conflict = any(k in want_feats and k in af and af[k] != want_feats[k]
                       for k in MATCH_FEATURES)
        if not conflict:
            return alt
    return None


def run_dict(docs: list[dict], token_key: str, use_norm: bool, version: str) -> list[dict]:
    an = DictAnalyzer()
    rows = []
    for d in docs:
        for tok in d[token_key]:
            form = tok["form_norm"] if use_norm else tok["surface"]
            res = an.analyze(form)
            rows.append({
                "doc_id": d["doc_id"], "is_synthetic": d["is_synthetic"],
                "subset": d["subset"], "model": version,
                "tok_id": len(rows), "start": tok["start"], "end": tok["end"],
                "surface": tok["surface"], "lemma": res["lemma"],
                "upos": res["upos"], "feats": res["feats"],
                "raw_tag": res["raw_tag"], "alternatives": res["alternatives"],
                "method": res["method"], "is_guess": not res["in_dict"],
                "token_kind": tok["kind"],
            })
    return rows


def run_context(docs: list[dict], mode: str) -> list[dict]:
    ctx = ContextAnalyzer()
    dict_an = DictAnalyzer()
    rows = []
    for d in docs:
        preds = ctx.analyze(d["text"])
        for i, tok in enumerate(preds):
            lemma, upos, feats = tok["lemma"], tok["upos"], tok["feats"]
            surface = tok["surface"]
            if mode != "M1":
                form, _ = normalize_form(surface)
                cand = dict_an.analyze(form)
                if mode == "M2a":
                    chosen = pick_lemma_soft(cand, upos, parse_feats(feats))
                elif mode == "M2c":
                    chosen = pick_lemma_strict(cand, upos, parse_feats(feats))
                else:  # M2b
                    chosen = pick_lemma_soft(cand, upos, parse_feats(feats))
                if chosen is not None:
                    lemma = chosen["lemma"]
                elif mode == "M2b":
                    is_upper = (surface.isupper() and len(surface) >= 2
                                and any(c.isalpha() for c in surface))
                    mixed = (re.search(r"[A-Za-z]", surface) is not None
                             and re.search(r"[А-Яа-яЁё]", surface) is not None)
                    if (is_upper or mixed) and upos in ("NOUN", "PROPN", "X"):
                        lemma = surface.lower()
            rows.append({
                "doc_id": d["doc_id"], "is_synthetic": d["is_synthetic"],
                "subset": d["subset"], "model": mode,
                "tok_id": i, "start": tok["start"], "end": tok["end"],
                "surface": surface, "lemma": lemma, "upos": upos,
                "feats": feats, "raw_tag": tok["raw_tag"],
                "alternatives": [], "method": "context",
                "is_guess": upos == "X", "token_kind": None,
            })
    return rows


def main() -> None:
    ensure_dirs()
    docs = read_jsonl(PROCESSED / "tokens.jsonl")
    versions = env_versions()
    jobs = [
        ("tokens_M0.jsonl", lambda: run_dict(docs, "t1", True, "M0")),
        ("tokens_M0raw.jsonl", lambda: run_dict(docs, "t1", False, "M0raw")),
        ("tokens_M0_T2.jsonl", lambda: run_dict(docs, "t2", False, "M0_T2")),
        ("tokens_M1.jsonl", lambda: run_context(docs, "M1")),
        ("tokens_M2a.jsonl", lambda: run_context(docs, "M2a")),
        ("tokens_M2b.jsonl", lambda: run_context(docs, "M2b")),
        ("tokens_M2c.jsonl", lambda: run_context(docs, "M2c")),
    ]
    for name, fn in jobs:
        rows = fn()
        write_jsonl(PROCESSED / name, rows)
        print(name, len(rows))
    (PROCESSED / "morph_env.json").write_text(
        json.dumps(versions, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
