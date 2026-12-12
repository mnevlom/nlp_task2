"""Единые правила сравнения эталона и предсказаний (P0.5).

Один `compare()` для метрик и для классификации ошибок, чтобы числа не
расходились. Сопоставление — только по точному интервалу `(doc_id, start, end)`.

Термины:
  * strict     — лемма, UPOS и все признаки, заданные эталоном, совпали;
  * no_yo      — то же, но лемма сравнивается без различия е/ё;
  * lenient    — strict ИЛИ совпадение с одной из допустимых альтернатив `alt`;
  * aligned    — интервал есть в предсказании модели.
"""
from __future__ import annotations

from .mapping import parse_feats

FEATURES = ["Case", "Number", "Gender", "Animacy", "Tense", "Person",
            "VerbForm", "Aspect", "Mood", "Degree", "Voice", "Variant"]


def norm_yo(s: str) -> str:
    return (s or "").strip().lower().replace("ё", "е")


def key(tok: dict) -> tuple:
    return (tok["doc_id"], int(tok["start"]), int(tok["end"]))


def parse_alt(alt: str) -> list[dict]:
    out = []
    for chunk in (alt or "").split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        upos, _, feat_s = chunk.partition(":")
        out.append({"upos": upos.strip(), "feats": parse_feats(feat_s)})
    return out


def compare(gold: dict, pred: dict | None) -> dict:
    g_feats = parse_feats(gold["feats"])
    res = {"aligned": pred is not None}
    if pred is None:
        res.update({"lemma_ok": False, "lemma_ok_no_yo": False, "upos_ok": False,
                    "full_strict": False, "full_strict_no_yo": False,
                    "full_lenient": False, "alt_ok": False,
                    "missing_features": sorted(g_feats)})
        for f in FEATURES:
            if f in g_feats:
                res[f"feat_{f}"] = False
        return res

    p_feats = parse_feats(pred.get("feats", ""))
    g_lemma = (gold["lemma"] or "").strip().lower()
    p_lemma = (pred.get("lemma") or "").strip().lower()
    res["lemma_ok"] = g_lemma == p_lemma
    res["lemma_ok_no_yo"] = norm_yo(g_lemma) == norm_yo(p_lemma)
    res["upos_ok"] = gold["upos"] == pred.get("upos")

    feat_ok = {}
    missing = []
    for f in FEATURES:
        if f not in g_feats:
            continue
        if f not in p_feats:
            missing.append(f)
            feat_ok[f] = False
        else:
            feat_ok[f] = p_feats[f] == g_feats[f]
        res[f"feat_{f}"] = feat_ok[f]
    res["missing_features"] = missing

    all_feats = all(feat_ok.values())
    res["full_strict"] = res["lemma_ok"] and res["upos_ok"] and all_feats
    res["full_strict_no_yo"] = (res["lemma_ok_no_yo"] and res["upos_ok"]
                                and all_feats)

    alt_ok = False
    for alt in parse_alt(gold.get("alt", "")):
        if pred.get("upos") != alt["upos"]:
            continue
        if not res["lemma_ok"]:
            continue
        if all(p_feats.get(k) == v for k, v in alt["feats"].items()):
            alt_ok = True
            break
    res["alt_ok"] = alt_ok
    res["full_lenient"] = res["full_strict"] or alt_ok
    return res


def is_evaluable(gold: dict) -> bool:
    """Морфологически оцениваемые токены: слова, а не пунктуация."""
    return gold["upos"] != "PUNCT"


def index_predictions(rows: list[dict]) -> dict[tuple, dict]:
    return {key(r): r for r in rows}


def sequential(gold_rows: list[dict], pred_a: dict, pred_b: dict) -> dict:
    """Сравнение двух моделей на одних и тех же эталонных токенах."""
    out = {"fixed": 0, "broken": 0, "both_ok": 0, "both_wrong": 0,
           "a_missing": 0, "b_missing": 0, "total": 0}
    for g in gold_rows:
        k = key(g)
        a = pred_a.get(k)
        b = pred_b.get(k)
        out["total"] += 1
        if a is None:
            out["a_missing"] += 1
        if b is None:
            out["b_missing"] += 1
        ca = compare(g, a)["full_strict"] if a is not None else False
        cb = compare(g, b)["full_strict"] if b is not None else False
        if ca and cb:
            out["both_ok"] += 1
        elif cb:
            out["fixed"] += 1
        elif ca:
            out["broken"] += 1
        else:
            out["both_wrong"] += 1
    return out
