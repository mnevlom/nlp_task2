"""Шаг 12. Аудит и классификация ошибок на единых правилах (P0.5).

Сопоставление — по `(doc_id, start, end)`. Для каждого эталонного токена
сохраняются независимые флаги (токенизация, лемма, POS, признаки, ё, OOV,
конвенция) и один основной тип по явному приоритету. Отсутствие выравнивания
не считается правильным разбором.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import pymorphy3

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.common import GOLD, PROCESSED, RESULTS, ensure_dirs, read_jsonl
    from src.mapping import parse_feats
    from src.scoring import FEATURES, compare, index_predictions, is_evaluable, key
else:
    from .common import GOLD, PROCESSED, RESULTS, ensure_dirs, read_jsonl
    from .mapping import parse_feats
    from .scoring import FEATURES, compare, index_predictions, is_evaluable, key

MODELS = ["M0", "M0raw", "M0_T2", "M1", "M2a", "M2b", "M2c"]
MORPH = pymorphy3.MorphAnalyzer()

PRIORITY = ["not_aligned", "upos_error", "lemma_oov", "lemma_pos_homonymy",
            "lemma_other", "case_error", "feat_error", "yo_only", "convention",
            "ok"]


def dict_lemma(lemma: str) -> str | None:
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


def classify(gold: dict, pred: dict | None) -> dict:
    flags = {"not_aligned": pred is None}
    if pred is None:
        return {"flags": {**flags, "ok": False}, "primary": "not_aligned"}

    r = compare(gold, pred)
    g_lemma = gold["lemma"].strip().lower()
    p_lemma = (pred.get("lemma") or "").strip().lower()
    g_feats = parse_feats(gold["feats"])

    flags["lemma_error"] = not r["lemma_ok"]
    flags["lemma_yo_only"] = (not r["lemma_ok"]
                              and r["lemma_ok_no_yo"])
    flags["upos_error"] = not r["upos_ok"]
    bad_feats = [f for f in FEATURES if r.get(f"feat_{f}") is False]
    flags["feature_errors"] = bad_feats
    flags["missing_features"] = r["missing_features"]
    flags["case_error"] = "Case" in bad_feats
    flags["oov"] = pred.get("method") in {"prefix_guess", "suffix_guess",
                                          "known_prefix_guess", "other_guess"}
    d_lemma = dict_lemma(g_lemma)
    flags["convention"] = (r["lemma_ok"] is False and d_lemma is not None
                           and p_lemma == d_lemma.strip().lower()
                           and not r["lemma_ok_no_yo"])
    flags["typo"] = "опечатка" in (gold.get("note") or "").lower()
    flags["ok"] = r["full_strict"]
    flags["ok_lenient"] = r["full_lenient"]

    primary = "ok"
    if r["full_strict"]:
        primary = "ok"
    elif r["full_lenient"]:
        primary = "alt_accepted"
    elif flags["upos_error"] and flags["lemma_error"] and not flags["lemma_yo_only"]:
        primary = "lemma_pos_homonymy"
    elif flags["upos_error"]:
        primary = "upos_error"
    elif flags["lemma_yo_only"]:
        primary = "yo_only"
    elif flags["lemma_error"] and flags["oov"]:
        primary = "lemma_oov"
    elif flags["lemma_error"] and flags["convention"]:
        primary = "convention"
    elif flags["lemma_error"]:
        primary = "lemma_other"
    elif flags["case_error"]:
        primary = "case_error"
    elif bad_feats:
        primary = "feat_error_" + bad_feats[0]
    return {"flags": flags, "primary": primary}


def main() -> None:
    ensure_dirs()
    gold = list(csv.DictReader(open(GOLD / "gold_tokens.csv",
                                    encoding="utf-8-sig")))
    preds = {m: index_predictions(read_jsonl(PROCESSED / f"tokens_{m}.jsonl"))
             for m in MODELS}

    audit = []
    for g in gold:
        k = key(g)
        rec = {
            "example_id": f'{g["doc_id"]}:{g["tok_id"]}',
            "doc_id": g["doc_id"], "tok_id": g["tok_id"], "subset": g["subset"],
            "is_synthetic": g["is_synthetic"],
            "start": g["start"], "end": g["end"], "token": g["surface"],
            "context": "",
            "gold": f'{g["lemma"]}|{g["upos"]}|{g["feats"]}',
            "alt": g["alt"], "note": g["note"],
            "source_url": "", "evaluable": int(is_evaluable(g)),
        }
        for m in MODELS:
            p = preds[m].get(k)
            rec[f"pred_{m}"] = (f'{p["lemma"]}|{p["upos"]}|{p["feats"]}'
                                if p else "NOT_ALIGNED")
        audit.append(rec)

    # контексты и URL берём из корпуса/документов
    docs = {d["doc_id"]: d for d in read_jsonl(PROCESSED / "tokens.jsonl")}
    clean = {d["doc_id"]: d for d in
             read_jsonl(PROCESSED.parent / "interim" / "comments_clean.jsonl")}
    corpus = {r["comment_id"]: r for r in read_jsonl(PROCESSED / "corpus.jsonl")}

    tax_rows = []
    summary = {m: Counter() for m in MODELS}
    for rec in audit:
        doc = docs[rec["doc_id"]]
        text = doc["text"]
        s, e = int(rec["start"]), int(rec["end"])
        rec["context"] = text[max(0, s - 45):e + 45].replace("\n", " ")
        rec["source_url"] = clean[rec["doc_id"]].get("source_url", "")
        row = {"example_id": rec["example_id"], "doc_id": rec["doc_id"],
               "subset": rec["subset"], "token": rec["token"],
               "gold": rec["gold"], "source_url": rec["source_url"],
               "context": rec["context"]}
        for m in MODELS:
            k = (rec["doc_id"], s, e)
            g = {"doc_id": rec["doc_id"], "start": s, "end": e,
                 "lemma": rec["gold"].split("|")[0],
                 "upos": rec["gold"].split("|")[1],
                 "feats": rec["gold"].split("|")[2],
                 "alt": rec["alt"], "note": rec["note"]}
            res = classify(g, preds[m].get(k))
            row[f"type_{m}"] = res["primary"]
            row[f"flags_{m}"] = ";".join(
                kk for kk, vv in res["flags"].items()
                if vv and kk not in ("ok", "ok_lenient") and not isinstance(vv, list))
            summary[m][res["primary"]] += 1
        tax_rows.append(row)

    with open(RESULTS / "error_audit.csv", "w", encoding="utf-8-sig",
              newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(audit[0].keys()))
        w.writeheader(); w.writerows(audit)
    with open(RESULTS / "error_taxonomy.csv", "w", encoding="utf-8-sig",
              newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(tax_rows[0].keys()))
        w.writeheader(); w.writerows(tax_rows)

    out = {"scopes": {}, "models": MODELS}
    for m in MODELS:
        for scope in ("natural_all", "dev", "holdout", "synthetic"):
            sub = [r for r in tax_rows
                   if r["subset"] == scope or (scope == "natural_all"
                                               and r["subset"] in ("dev", "holdout"))]
            c = Counter(r[f"type_{m}"] for r in sub)
            out["scopes"][f"{m}:{scope}"] = dict(c.most_common())
    (RESULTS / "error_taxonomy_summary.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    for m in ("M0", "M1", "M2a"):
        c = Counter(r[f"type_{m}"] for r in tax_rows
                    if r["subset"] in ("dev", "holdout"))
        ok = c.get("ok", 0)
        print(f"{m}: {sum(c.values())} токенов, ok={ok}, ошибок={sum(c.values()) - ok}")
        for k, v in c.most_common():
            if k != "ok":
                print(f"   {k:22s} {v}")


if __name__ == "__main__":
    main()
