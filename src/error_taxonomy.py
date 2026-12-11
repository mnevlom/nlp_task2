"""Шаг 12. Классификация ошибок морфоанализа (пункт 3.3).

Каждое расхождение с эталоном относится к одной категории. Категории
взаимоисключающие и назначаются по приоритету: сначала проблемы сопоставления
и токенизации, затем лемма (OOV / омонимия / норма словаря), затем часть речи,
затем грамматические признаки.
"""
from __future__ import annotations

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pymorphy3

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.common import PROCESSED, RESULTS, ensure_dirs, read_jsonl
    from src.mapping import parse_feats
else:
    from .common import PROCESSED, RESULTS, ensure_dirs, read_jsonl
    from .mapping import parse_feats

MORPH = pymorphy3.MorphAnalyzer()


def norm(s: str) -> str:
    return (s or "").strip().lower().replace("ё", "е")


def dict_lemma(lemma: str) -> str | None:
    """Словарная лемма слова или None, если само слово не словарное.

    Нужно, чтобы не спутать конвенцию словаря («люди» -> «человек») с ошибкой
    на неизвестном слове: для OOV pymorphy тоже выдаёт «лемму», но это угадывание.
    """
    try:
        p = MORPH.parse(lemma)[0]
    except Exception:
        return None
    methods = [m[0].__class__.__name__ for m in p.methods_stack]
    guess = {"UnknownPrefixAnalyzer", "FakeDictionary", "KnownSuffixAnalyzer",
             "KnownPrefixAnalyzer", "HyphenatedWordsAnalyzer",
             "AbbreviationsAnalyzer"}
    if guess & set(methods) or "DictionaryAnalyzer" not in methods:
        return None
    return p.normal_form


def classify(g: dict, pred: dict | None, method: str | None) -> str:
    if pred is None:
        return "not_aligned"
    g_lemma = g["gold_lemma"].strip().lower()
    p_lemma = pred["lemma"].strip().lower()
    g_feats = parse_feats(g["gold_feats"])
    p_feats = parse_feats(pred["feats"])
    if g["gold_upos"] == "PUNCT":
        return "ok" if pred["upos"] == "PUNCT" else "upos_error"
    if (g_lemma == p_lemma and g["gold_upos"] == pred["upos"]
            and all(p_feats.get(k) == v for k, v in g_feats.items())):
        return "ok"
    if g_lemma != p_lemma and norm(g_lemma) == norm(p_lemma):
        return "yo_only"
    if g_lemma != p_lemma:
        d_lemma = dict_lemma(g_lemma)
        if d_lemma is not None and norm(p_lemma) == norm(d_lemma):
            return "convention"
        if method and method != "dictionary":
            return "lemma_oov"
        if g["gold_upos"] != pred["upos"]:
            return "lemma_pos_homonymy"
        return "lemma_other"
    if g["gold_upos"] != pred["upos"]:
        # UD различает связку (AUX) и полнозначный глагол (VERB); разметчики
        # расходятся, поэтому расхождение VERB/AUX у «быть» — конвенция, не ошибка
        if pred["upos"] == "AUX" and norm(g_lemma) == "быть":
            return "convention_aux"
        return "upos_error"
    for feat in g_feats:
        if p_feats.get(feat) != g_feats[feat]:
            if feat == "Case":
                return "case_error"
            return f"feat_error_{feat}"
    return "ok"


def main() -> None:
    ensure_dirs()
    audit = list(csv.DictReader(open(RESULTS / "error_audit.csv",
                                     encoding="utf-8-sig")))
    methods = {(r["comment_id"], int(r["tok_id"])): r.get("method")
               for r in read_jsonl(PROCESSED / "tokens_M0.jsonl")}
    preds = {m: read_jsonl(PROCESSED / f"tokens_{m}.jsonl")
             for m in ("M0", "M1", "M2a")}

    pmaps = {m: {(r["comment_id"], int(r["tok_id"])): r for r in rows}
             for m, rows in preds.items()}

    out = []
    agg = {m: Counter() for m in ("M0", "M1", "M2a")}
    examples = defaultdict(list)
    for row in audit:
        key = (row["comment_id"], int(row["example_id"].split(":")[1]))
        rec = {"example_id": row["example_id"], "subset": row["subset"],
               "comment_id": row["comment_id"], "token": row["token"],
               "gold": f'{row["gold_lemma"]}|{row["gold_upos"]}|{row["gold_feats"]}',
               "context": row["context"][:160],
               "source_url": row["source_url"],
               "method_M0": methods.get(key) or ""}
        for m in ("M0", "M1", "M2a"):
            p = pmaps[m].get(key)
            pred = None
            if p:
                pred = {"lemma": p["lemma"], "upos": p["upos"], "feats": p["feats"]}
            cat = classify(row, pred, methods.get(key) if m == "M0" else None)
            rec[f"prediction_{m}"] = row[f"pred_{m}"]
            rec[f"error_type_{m}"] = cat
            agg[m][cat] += 1
            if cat not in ("ok",) and len(examples[(m, cat)]) < 4:
                examples[(m, cat)].append(row["token"])
        out.append(rec)

    with open(RESULTS / "error_taxonomy.csv", "w", encoding="utf-8-sig",
              newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)

    summary = {}
    for m, cnt in agg.items():
        total = sum(cnt.values())
        summary[m] = {"total": total,
                      "ok": cnt.get("ok", 0),
                      "errors": {k: v for k, v in cnt.most_common()
                                 if k != "ok"}}
    (RESULTS / "error_taxonomy_summary.json").write_text(
        __import__("json").dumps({"summary": summary,
                                  "examples": {f"{m}:{c}": v for (m, c), v in examples.items()}},
                                 ensure_ascii=False, indent=2), encoding="utf-8")
    for m, s in summary.items():
        print(m, s["total"], "токенов, ошибок:", s["total"] - s["ok"])
        for k, v in s["errors"].items():
            print(f"   {k:24s} {v:3d}  e.g. {', '.join(examples[(m, k)])}")


if __name__ == "__main__":
    main()





