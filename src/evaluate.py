"""Шаг 8. Оценка токенизации и морфоанализа (переработанный протокол, P0.5).

Раздельно считаются:
  * токенизация T0/T1/T2 — естественная часть (dev / исторический holdout /
    natural_all) и синтетика;
  * морфология каждой модели на natural_all / dev / holdout / synthetic;
  * alignment coverage, лемма строго и без ё, UPOS, каждый признак,
    full strict / no-ё / lenient, end-to-end recall, oracle coverage;
  * последовательные сравнения моделей (исправлено / испорчено / ...).

Метрики считаются на «оцениваемых» токенах — словах; пунктуация оценивается
отдельно и в основной знаменатель не входит.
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
    from src.scoring import (FEATURES, compare, index_predictions, is_evaluable,
                             key, sequential)
    from src.tokenizer import tokenize_hybrid, tokenize_razdel, tokenize_re
else:
    from .common import (GOLD, PROCESSED, RESULTS, ensure_dirs, read_jsonl,
                         write_jsonl)
    from .scoring import (FEATURES, compare, index_predictions, is_evaluable,
                          key, sequential)
    from .tokenizer import tokenize_hybrid, tokenize_razdel, tokenize_re

MODELS = ["M0", "M0raw", "M0_T2", "M1", "M2a", "M2b", "M2c"]
SCOPES = ["natural_all", "dev", "holdout", "synthetic"]
TOKENIZERS = {"T0": tokenize_re, "T1": tokenize_razdel, "T2": tokenize_hybrid}


def load_gold() -> list[dict]:
    with open(GOLD / "gold_tokens.csv", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def gold_by_scope(gold: list[dict]) -> dict[str, list[dict]]:
    out = {"natural_all": [g for g in gold if g["is_synthetic"] == "False"],
           "dev": [g for g in gold if g["subset"] == "dev"],
           "holdout": [g for g in gold if g["subset"] == "holdout"],
           "synthetic": [g for g in gold if g["subset"] == "synthetic"]}
    return out


def prf(n_gold: int, n_pred: int, n_tp: int) -> dict:
    p = n_tp / n_pred if n_pred else 0.0
    r = n_tp / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
            "tp": n_tp, "n_gold": n_gold, "n_pred": n_pred}


# --------------------------------------------------------------------------- #
def tokenization_rows(gold: list[dict], docs: dict[str, dict]) -> list[dict]:
    rows = []
    scopes = {
        "natural_all": [g for g in gold if g["is_synthetic"] == "False"],
        "dev": [g for g in gold if g["subset"] == "dev"],
        "holdout": [g for g in gold if g["subset"] == "holdout"],
        "synthetic": [g for g in gold if g["subset"] == "synthetic"],
    }
    for sys_name, fn in TOKENIZERS.items():
        for scope, gs in scopes.items():
            by_doc = defaultdict(list)
            for g in gs:
                by_doc[g["doc_id"]].append(g)
            tp = n_gold = n_pred = 0
            for doc_id, doc_gold in by_doc.items():
                text = docs[doc_id]["clean_text_v1"]
                pred = fn(text)
                gspans = {(int(g["start"]), int(g["end"])) for g in doc_gold}
                pspans = {(t["start"], t["end"]) for t in pred}
                tp += len(gspans & pspans)
                n_gold += len(gspans)
                n_pred += len(pspans)
            rows.append({"system": sys_name, "scope": scope,
                         **prf(n_gold, n_pred, tp)})
    return rows


def morphology_rows(gold: list[dict]) -> list[dict]:
    scopes = gold_by_scope(gold)
    rows = []
    for model in MODELS:
        preds = index_predictions(read_jsonl(PROCESSED / f"tokens_{model}.jsonl"))
        for scope, gs in scopes.items():
            rows.append(evaluate_scope(gs, preds, model, scope))
    # oracle coverage — только для словарной модели
    for model, scope in (("M0", "natural_all"), ("M0", "synthetic")):
        preds = index_predictions(read_jsonl(PROCESSED / f"tokens_{model}.jsonl"))
        rows.append(oracle(scope_r(gold, scope), preds, model, scope))
    return rows


def scope_r(gold: list[dict], scope: str) -> list[dict]:
    return gold_by_scope(gold)[scope]


def evaluate_scope(gs: list[dict], preds: dict, model: str, scope: str) -> dict:
    evaluable = [g for g in gs if is_evaluable(g)]
    aligned = [g for g in evaluable if key(g) in preds]
    cnt = Counter()
    feat_den = Counter()
    feat_ok = Counter()
    for g in aligned:
        r = compare(g, preds[key(g)])
        cnt["lemma"] += r["lemma_ok"]
        cnt["lemma_no_yo"] += r["lemma_ok_no_yo"]
        cnt["upos"] += r["upos_ok"]
        cnt["full"] += r["full_strict"]
        cnt["full_no_yo"] += r["full_strict_no_yo"]
        cnt["full_lenient"] += r["full_lenient"]
        cnt["alt"] += r["alt_ok"]
        cnt["missing_feature"] += bool(r["missing_features"])
        for f in FEATURES:
            if f"feat_{f}" in r:
                feat_den[f] += 1
                feat_ok[f] += r[f"feat_{f}"]

    n = len(aligned)
    row = {
        "model": model, "scope": scope,
        "gold_word_tokens": len(evaluable),
        "aligned": n,
        "alignment_coverage": round(n / len(evaluable), 4) if evaluable else 0.0,
        "gold_punct_tokens": len(gs) - len(evaluable),
    }
    for k in ("lemma", "lemma_no_yo", "upos", "full", "full_no_yo",
              "full_lenient", "alt", "missing_feature"):
        row[f"{k}_num"] = cnt[k]
        row[f"{k}_den"] = n
        row[f"{k}_acc"] = round(cnt[k] / n, 4) if n else 0.0

    # end-to-end recall: знаменатель — все оцениваемые токены эталона
    e2e = 0
    for g in evaluable:
        p = preds.get(key(g))
        if p is not None and compare(g, p)["full_strict"]:
            e2e += 1
    row["e2e_num"] = e2e
    row["e2e_den"] = len(evaluable)
    row["e2e_recall"] = round(e2e / len(evaluable), 4) if evaluable else 0.0

    # отдельно «с пунктуацией» — как справочная метрика
    with_punct = 0
    for g in gs:
        p = preds.get(key(g))
        if p is None:
            continue
        if g["upos"] == "PUNCT":
            with_punct += int(p["upos"] == "PUNCT")
        else:
            with_punct += int(compare(g, p)["full_strict"])
    row["e2e_with_punct_num"] = with_punct
    row["e2e_with_punct_den"] = len(gs)
    row["e2e_with_punct"] = round(with_punct / len(gs), 4) if gs else 0.0

    for f in FEATURES:
        if feat_den[f]:
            row[f"acc_{f}"] = round(feat_ok[f] / feat_den[f], 4)
            row[f"n_{f}"] = feat_den[f]
    return row


def oracle(gs: list[dict], preds: dict, model: str, scope: str) -> dict:
    ok = den = 0
    for g in gs:
        if not is_evaluable(g):
            continue
        p = preds.get(key(g))
        if p is None:
            continue
        den += 1
        g_lemma = g["lemma"].strip().lower()
        g_feats = __import__("src.mapping", fromlist=["parse_feats"]).parse_feats(g["feats"])
        for alt in p.get("alternatives", []):
            if alt["lemma"].strip().lower() != g_lemma or alt["upos"] != g["upos"]:
                continue
            af = __import__("src.mapping", fromlist=["parse_feats"]).parse_feats(alt["feats"])
            if all(af.get(k) == v for k, v in g_feats.items()):
                ok += 1
                break
    return {"model": model, "scope": f"oracle_{scope}",
            "oracle_num": ok, "oracle_den": den,
            "oracle_coverage": round(ok / den, 4) if den else 0.0}


def main() -> None:
    ensure_dirs()
    gold = load_gold()
    clean = {d["doc_id"]: d for d in
             read_jsonl(PROCESSED.parent / "interim" / "comments_clean.jsonl")}

    tok_rows = tokenization_rows(gold, clean)
    with open(RESULTS / "tokenization_metrics.csv", "w", encoding="utf-8-sig",
              newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(tok_rows[0].keys()))
        w.writeheader()
        w.writerows(tok_rows)

    morph = morphology_rows(gold)
    feat_cols = [f"acc_{f}" for f in FEATURES] + [f"n_{f}" for f in FEATURES]
    base_cols = ["model", "scope", "gold_word_tokens", "aligned",
                 "alignment_coverage", "gold_punct_tokens",
                 "lemma_num", "lemma_den", "lemma_acc",
                 "lemma_no_yo_num", "lemma_no_yo_acc",
                 "upos_num", "upos_acc",
                 "full_num", "full_acc", "full_no_yo_num", "full_no_yo_acc",
                 "full_lenient_num", "full_lenient_acc",
                 "alt_num", "alt_acc", "missing_feature_num",
                 "e2e_num", "e2e_den", "e2e_recall",
                 "e2e_with_punct_num", "e2e_with_punct_den", "e2e_with_punct",
                 "oracle_num", "oracle_den", "oracle_coverage"]
    with open(RESULTS / "morphology_metrics.csv", "w", encoding="utf-8-sig",
              newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=base_cols + feat_cols,
                           extrasaction="ignore")
        w.writeheader()
        for r in morph:
            w.writerow(r)

    # последовательные сравнения
    seq_rows = []
    preds = {m: index_predictions(read_jsonl(PROCESSED / f"tokens_{m}.jsonl"))
             for m in MODELS}
    scopes = gold_by_scope(gold)
    for a, b in (("M0", "M0raw"), ("M0", "M0_T2"), ("M0", "M1"),
                 ("M1", "M2a"), ("M1", "M2c"), ("M2a", "M2c")):
        for scope in ("natural_all", "dev", "holdout", "synthetic"):
            gs = [g for g in scopes[scope] if is_evaluable(g)]
            s = sequential(gs, preds[a], preds[b])
            seq_rows.append({"from": a, "to": b, "scope": scope, **s,
                             "net_fixed": s["fixed"] - s["broken"]})
    with open(RESULTS / "model_comparison.csv", "w", encoding="utf-8-sig",
              newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(seq_rows[0].keys()))
        w.writeheader()
        w.writerows(seq_rows)

    print("ТОКЕНИЗАЦИЯ")
    for r in tok_rows:
        print(f'  {r["system"]} {r["scope"]:12s} P={r["precision"]:.3f} '
              f'R={r["recall"]:.3f} F1={r["f1"]:.3f} ({r["tp"]}/{r["n_gold"]}/{r["n_pred"]})')
    print("\nМОРФОЛОГИЯ")
    for r in morph:
        if "aligned" not in r:
            continue
        print(f'  {r["model"]:6s} {r["scope"]:12s} n={r["aligned"]}/{r["gold_word_tokens"]} '
              f'lemma={r["lemma_acc"]:.3f} (no-ё {r["lemma_no_yo_acc"]:.3f}) '
              f'upos={r["upos_acc"]:.3f} full={r["full_acc"]:.3f} '
              f'lenient={r["full_lenient_acc"]:.3f} e2e={r["e2e_recall"]:.3f}')
    for r in morph:
        if r["model"] == "M0" and r["scope"].startswith("oracle"):
            print(f'  oracle {r["scope"]}: {r["oracle_num"]}/{r["oracle_den"]} '
                  f'= {r["oracle_coverage"]:.3f}')
    print("\nСРАВНЕНИЕ МОДЕЛЕЙ (full strict)")
    for r in seq_rows:
        if r["scope"] in ("natural_all", "synthetic"):
            print(f'  {r["from"]}->{r["to"]:6s} {r["scope"]:11s} '
                  f'fixed={r["fixed"]:3d} broken={r["broken"]:3d} '
                  f'both_ok={r["both_ok"]:3d} both_wrong={r["both_wrong"]:3d}')


if __name__ == "__main__":
    main()
