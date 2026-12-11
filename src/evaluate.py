"""Шаг 8. Оценка токенизации и морфоанализа относительно ручного эталона.

Все метрики считаются на явных знаменателях. Пунктуация исключается из
основных морфологических метрик и показывается отдельно. Токены сопоставляются
только по точному совпадению интервалов [start, end) в одной строке.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.common import (GOLD, PROCESSED, RESULTS, ensure_dirs, read_jsonl,
                            write_jsonl)
    from src.mapping import parse_feats
    from src.tokenizer import tokenize_razdel, tokenize_re
else:
    from .common import (GOLD, PROCESSED, RESULTS, ensure_dirs, read_jsonl,
                         write_jsonl)
    from .mapping import parse_feats
    from .tokenizer import tokenize_razdel, tokenize_re

FEATURES = ["Case", "Number", "Gender", "Tense", "Person", "VerbForm", "Aspect",
            "Mood", "Degree", "Variant", "Animacy"]
ANALYZED_MODELS = ["M0", "M1", "M2a", "M2b"]


def load_gold() -> list[dict]:
    with open(GOLD / "gold_tokens.csv", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def prf(n_gold: int, n_pred: int, n_tp: int) -> dict:
    p = n_tp / n_pred if n_pred else 0.0
    r = n_tp / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
            "tp": n_tp, "n_gold": n_gold, "n_pred": n_pred}


def tokenization_metrics(gold: list[dict], tokens_doc: dict, system: str) -> dict:
    by_doc = defaultdict(list)
    for g in gold:
        if g["is_synthetic"] == "True":
            continue
        by_doc[g["doc_id"]].append(g)
    tp = n_gold = n_pred = 0
    per_split = defaultdict(lambda: [0, 0, 0])
    for doc_id, gs in by_doc.items():
        pred = tokens_doc.get(doc_id, {}).get(system, [])
        gspans = {(int(g["start"]), int(g["end"])) for g in gs}
        pspans = {(t["start"], t["end"]) for t in pred}
        split = gs[0]["subset"]
        tp += len(gspans & pspans)
        n_gold += len(gspans)
        n_pred += len(pspans)
        per_split[split][0] += len(gspans & pspans)
        per_split[split][1] += len(gspans)
        per_split[split][2] += len(pspans)
    out = {"system": system, "scope": "natural_all", **prf(n_gold, n_pred, tp)}
    rows = [out]
    for split, (a, b, c) in sorted(per_split.items()):
        rows.append({"system": system, "scope": split, **prf(b, c, a)})
    return rows


def norm_lemma(lemma: str) -> str:
    return (lemma or "").strip().lower().replace("ё", "е")


def parse_alt(alt: str) -> list[dict]:
    """Допустимые альтернативы из колонки alt: «UPOS[:Feat=V,Feat=V]» через ';'."""
    out = []
    for chunk in (alt or "").split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        upos, _, feat_s = chunk.partition(":")
        out.append({"upos": upos.strip(), "feats": parse_feats(feat_s)})
    return out


def compare(gold_tok: dict, pred: dict) -> dict:
    g_lemma = gold_tok["lemma"].strip().lower()
    p_lemma = (pred or {}).get("lemma", "").strip().lower()
    g_feats = parse_feats(gold_tok["feats"])
    p_feats = parse_feats((pred or {}).get("feats", ""))
    res = {
        "lemma_ok": g_lemma == p_lemma,
        "lemma_ok_yo": norm_lemma(g_lemma) == norm_lemma(p_lemma),
        "upos_ok": gold_tok["upos"] == (pred or {}).get("upos"),
    }
    for feat in FEATURES:
        if feat in g_feats:
            res[f"feat_{feat}"] = p_feats.get(feat) == g_feats[feat]
    res["full_ok"] = (res["lemma_ok"] and res["upos_ok"] and
                      all(res.get(f"feat_{f}", True) for f in g_feats))

    # мягкий зачёт: совпадение с одной из допустимых альтернатив эталона
    alt_ok = False
    for alt in parse_alt(gold_tok.get("alt", "")):
        if (pred or {}).get("upos") != alt["upos"]:
            continue
        if res["lemma_ok"] and all(p_feats.get(k) == v for k, v in alt["feats"].items()):
            alt_ok = True
            break
    res["alt_ok"] = alt_ok
    res["full_ok_lenient"] = res["full_ok"] or alt_ok
    return res


def morphology_metrics(gold: list[dict], preds: list[dict], model: str,
                       split_filter: set[str], name: str) -> dict:
    pmap = {(p["comment_id"], p["start"], p["end"]): p for p in preds}
    rows = []
    for g in gold:
        if g["is_synthetic"] == "True" or g["subset"] not in split_filter:
            continue
        rows.append(g)
    content = [g for g in rows if g["upos"] != "PUNCT"]
    aligned = [g for g in content
               if (g["doc_id"], int(g["start"]), int(g["end"])) in pmap]
    metrics = {
        "model": model, "scope": name,
        "gold_tokens": len(rows), "gold_content_tokens": len(content),
        "aligned_content_tokens": len(aligned),
        "alignment_coverage": round(len(aligned) / len(content), 4) if content else 0.0,
    }
    if not aligned:
        return metrics
    cnt = Counter()
    feat_den = Counter()
    feat_ok = Counter()
    for g in aligned:
        p = pmap[(g["doc_id"], int(g["start"]), int(g["end"]))]
        r = compare(g, p)
        cnt["lemma"] += r["lemma_ok"]
        cnt["lemma_yo"] += r["lemma_ok_yo"]
        cnt["upos"] += r["upos_ok"]
        cnt["full"] += r["full_ok"]
        cnt["full_lenient"] += r["full_ok_lenient"]
        cnt["alt_matched"] += r["alt_ok"]
        for feat in FEATURES:
            if f"feat_{feat}" in r:
                feat_den[feat] += 1
                feat_ok[feat] += r[f"feat_{feat}"]
    n = len(aligned)
    for key in ("lemma", "lemma_yo", "upos", "full", "full_lenient", "alt_matched"):
        metrics[f"{key}_acc"] = round(cnt[key] / n, 4)
        metrics[f"{key}_num"] = cnt[key]
        metrics[f"{key}_den"] = n
    for feat in FEATURES:
        if feat_den[feat]:
            metrics[f"acc_{feat}"] = round(feat_ok[feat] / feat_den[feat], 4)
            metrics[f"n_{feat}"] = feat_den[feat]
    # end-to-end recall: знаменатель — все эталонные токены (включая пунктуацию)
    e2e = 0
    for g in rows:
        p = pmap.get((g["doc_id"], int(g["start"]), int(g["end"])))
        if p is None:
            continue
        r = compare(g, p)
        if g["upos"] == "PUNCT":
            e2e += int(p["upos"] == "PUNCT")
        else:
            e2e += int(r["full_ok"])
    metrics["e2e_full_recall"] = round(e2e / len(rows), 4)
    metrics["e2e_num"] = e2e
    metrics["e2e_den"] = len(rows)
    return metrics


def oracle_coverage(gold: list[dict], preds: list[dict]) -> dict:
    """Доля токенов, где правильный разбор есть среди кандидатов pymorphy3."""
    pmap = {(p["comment_id"], p["start"], p["end"]): p for p in preds}
    ok = den = 0
    for g in gold:
        if g["is_synthetic"] == "True" or g["upos"] == "PUNCT":
            continue
        p = pmap.get((g["doc_id"], int(g["start"]), int(g["end"])))
        if p is None:
            continue
        den += 1
        g_lemma = g["lemma"].strip().lower()
        g_feats = parse_feats(g["feats"])
        for alt in p["alternatives"]:
            if alt["lemma"].strip().lower() != g_lemma:
                continue
            if alt["upos"] != g["upos"]:
                continue
            af = parse_feats(alt["feats"])
            if all(af.get(k) == v for k, v in g_feats.items()):
                ok += 1
                break
    return {"oracle_num": ok, "oracle_den": den,
            "oracle_coverage": round(ok / den, 4) if den else 0.0}


def main() -> None:
    ensure_dirs()
    gold = load_gold()
    tokens_doc = {}
    for row in read_jsonl(PROCESSED / "tokens.jsonl"):
        tokens_doc[row["comment_id"]] = {"T0": row["t0"], "T1": row["t1"]}

    tok_rows = []
    for system in ("T0", "T1"):
        tok_rows.extend(tokenization_metrics(gold, tokens_doc, system))

    # токенизация на синтетических примерах: те же правила, отдельный знаменатель
    syn = [g for g in gold if g["is_synthetic"] == "True"]
    syn_docs = defaultdict(list)
    for g in syn:
        syn_docs[g["doc_id"]].append(g)
    doc_texts = json.loads((GOLD / "doc_texts.json").read_text(encoding="utf-8"))
    for system, fn in (("T0", tokenize_re), ("T1", tokenize_razdel)):
        tp = n_gold = n_pred = 0
        for doc_id, gs in syn_docs.items():
            text = doc_texts["synthetic"][doc_id]
            pred = fn(text)
            gspans = {(int(g["start"]), int(g["end"])) for g in gs}
            pspans = {(t["start"], t["end"]) for t in pred}
            tp += len(gspans & pspans)
            n_gold += len(gspans)
            n_pred += len(pspans)
        tok_rows.append({"system": system, "scope": "synthetic",
                         **prf(n_gold, n_pred, tp)})

    with open(RESULTS / "tokenization_metrics.csv", "w", encoding="utf-8-sig",
              newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["system", "scope", "precision",
                                           "recall", "f1", "tp", "n_gold",
                                           "n_pred", "note"])
        w.writeheader()
        for r in tok_rows:
            w.writerow(r)

    morph_rows = []
    for model in ANALYZED_MODELS:
        preds = read_jsonl(PROCESSED / f"tokens_{model}.jsonl")
        morph_rows.append(morphology_metrics(gold, preds, model,
                                             {"dev", "holdout"}, "natural_all"))
        morph_rows.append(morphology_metrics(gold, preds, model, {"dev"}, "dev"))
        morph_rows.append(morphology_metrics(gold, preds, model, {"holdout"},
                                             "holdout"))
    m0 = read_jsonl(PROCESSED / "tokens_M0.jsonl")
    orc = oracle_coverage(gold, m0)
    morph_rows.append({"model": "M0", "scope": "oracle", **orc})

    keys = ["model", "scope", "gold_tokens", "gold_content_tokens",
            "aligned_content_tokens", "alignment_coverage", "lemma_acc",
            "lemma_num", "lemma_den", "lemma_yo_acc", "upos_acc", "upos_num",
            "upos_den", "full_acc", "full_num", "full_den", "full_lenient_acc",
            "full_lenient_num", "full_lenient_den", "alt_matched_acc", "e2e_full_recall",
            "e2e_num", "e2e_den", "oracle_coverage", "oracle_num", "oracle_den"]
    feat_keys = [f"acc_{f}" for f in FEATURES] + [f"n_{f}" for f in FEATURES]
    with open(RESULTS / "morphology_metrics.csv", "w", encoding="utf-8-sig",
              newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys + feat_keys, extrasaction="ignore")
        w.writeheader()
        for r in morph_rows:
            w.writerow(r)

    # аудит расхождений
    pmaps = {m: {(p["comment_id"], p["start"], p["end"]): p
                 for p in read_jsonl(PROCESSED / f"tokens_{m}.jsonl")}
             for m in ANALYZED_MODELS}
    texts = {r["comment_id"]: r["text"] for r in read_jsonl(PROCESSED / "tokens.jsonl")}
    audit = []
    for g in gold:
        if g["is_synthetic"] == "True":
            continue
        key = (g["doc_id"], int(g["start"]), int(g["end"]))
        rec = {"example_id": f"{g['doc_id']}:{g['tok_id']}", "subset": g["subset"],
               "comment_id": g["doc_id"], "token": g["surface"],
               "gold_lemma": g["lemma"], "gold_upos": g["upos"],
               "gold_feats": g["feats"], "alternatives": g["alt"], "note": g["note"],
               "source_url": f"https://habr.com/ru/articles/{g['doc_id']}/"
                             f"#comment_{g['doc_id']}"
               if g["doc_id"].isdigit() else ""}
        text = texts[g["doc_id"]]
        s, e = int(g["start"]), int(g["end"])
        rec["context"] = text[max(0, s - 45):e + 45].replace("\n", " ")
        for m in ANALYZED_MODELS:
            p = pmaps[m].get(key)
            rec[f"pred_{m}"] = (f"{p['lemma']}|{p['upos']}|{p['feats']}"
                                if p else "NOT_ALIGNED")
            if p:
                r = compare(g, p)
                rec[f"ok_{m}"] = "1" if r["full_ok"] else "0"
                rec[f"lemma_ok_{m}"] = "1" if r["lemma_ok"] else "0"
                rec[f"upos_ok_{m}"] = "1" if r["upos_ok"] else "0"
        rec["any_error"] = "1" if any(rec.get(f"ok_{m}") == "0"
                                     for m in ANALYZED_MODELS) else "0"
        audit.append(rec)
    with open(RESULTS / "error_audit.csv", "w", encoding="utf-8-sig",
              newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(audit[0].keys()))
        w.writeheader()
        w.writerows(audit)

    print("tokenization:")
    for r in tok_rows:
        print(" ", r)
    print("morphology:")
    for r in morph_rows:
        print(f"  {r['model']:4s} {r['scope']:12s} sp={r.get('aligned_content_tokens')}/"
              f"{r.get('gold_content_tokens')} lemma={r.get('lemma_acc')} "
              f"upos={r.get('upos_acc')} full={r.get('full_acc')} "
              f"e2e={r.get('e2e_full_recall')} lenient={r.get('full_lenient_acc')}")


if __name__ == "__main__":
    main()



