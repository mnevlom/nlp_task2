"""Шаг 9. Статистика корпуса и поиск контекстов для пункта 4.

Считаются только описательные характеристики этого корпуса (не оценки
употребительности в русском языке). Правило подсчёта слов задано явно:
слово = максимальная последовательность букв/цифр с внутренними дефисами,
содержащая хотя бы одну букву.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.common import (DATA, GOLD, PROCESSED, RAW, RESULTS, ensure_dirs,
                            read_jsonl)
    from src.tokenizer import tokenize_razdel
else:
    from .common import (DATA, GOLD, PROCESSED, RAW, RESULTS, ensure_dirs,
                         read_jsonl)
    from .tokenizer import tokenize_razdel

WORD_KINDS = {"word_cyr", "word_lat", "word_mixed"}



def write_index(corpus, tokens, callback=None) -> None:
    """Публичный индекс корпуса: ID, ссылки, длины, dev/holdout — без текстов."""
    gold_docs = set()
    gold_path = GOLD / "gold_tokens.csv"
    if gold_path.exists():
        with open(gold_path, encoding="utf-8-sig") as fh:
            gold_docs = {r["doc_id"] for r in csv.DictReader(fh)}
    split = {}
    man = GOLD / "split_manifest.json"
    if man.exists():
        import json as _json
        split = {str(x["comment_id"]): x["split"]
                 for x in _json.loads(man.read_text(encoding="utf-8"))["sample"]}
    rows = []
    for c in sorted(corpus, key=lambda x: (x["article_id"], int(x["comment_id"]))):
        t = tokens[c["comment_id"]]["t1"]
        rows.append({
            "article_id": c["article_id"], "article_url": c["article_url"],
            "comment_id": c["comment_id"],
            "parent_id": c["parent_id"] or "", "thread_id": c["thread_id"],
            "depth": c["depth"], "published_at": c["published_at"],
            "source_url": c["source_url"], "author_alias": c["author_alias"],
            "chars": len(c["raw_text"]),
            "words": sum(1 for x in t if x["kind"].startswith("word")),
            "tokens": len(t),
            "has_quote": int(c["has_quote"]),
            "text_status": c.get("text_status", "ok"),
            "in_gold_sample": int(c["comment_id"] in gold_docs),
            "split": split.get(c["comment_id"], "main"),
        })
    with open(DATA / "corpus_index.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("corpus_index.csv:", len(rows), "строк")


def main() -> None:
    ensure_dirs()
    corpus = read_jsonl(PROCESSED / "corpus.jsonl")
    tokens = {r["comment_id"]: r for r in read_jsonl(PROCESSED / "tokens.jsonl")}
    raw_articles = json.loads((RAW / "articles.json").read_text(encoding="utf-8"))
    sel_log = json.loads((PROCESSED / "selection_log.json").read_text(encoding="utf-8"))

    rows = []
    kinds = Counter()
    words_total = 0
    lengths = []
    per_article = defaultdict(lambda: {"comments": 0, "words": 0, "tokens": 0,
                                       "threads": set(), "published": set()})
    for c in corpus:
        t = tokens[c["comment_id"]]
        toks = t["t1"]
        words = [x for x in toks if x["kind"] in WORD_KINDS]
        lengths.append(len(words))
        words_total += len(words)
        for x in toks:
            kinds[x["kind"]] += 1
        pa = per_article[c["article_id"]]
        pa["comments"] += 1
        pa["words"] += len(words)
        pa["tokens"] += len(toks)
        pa["threads"].add(c["thread_id"])
        pa["published"].add(c["published_at"][:10])

    for aid, pa in per_article.items():
        art = next(a for a in raw_articles if a["article_id"] == aid)
        rows.append({
            "article_id": aid,
            "article_title": art["article_title"],
            "published_from": min(pa["published"]),
            "published_to": max(pa["published"]),
            "comments": pa["comments"],
            "threads": len(pa["threads"]),
            "tokens": pa["tokens"],
            "words": pa["words"],
            "mean_words_per_comment": round(pa["words"] / pa["comments"], 2),
        })

    with open(RESULTS / "corpus_stats.csv", "w", encoding="utf-8-sig",
              newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    global_stats = {
        "articles": len(per_article),
        "comments": len(corpus),
        "threads": len({(c["article_id"], c["thread_id"]) for c in corpus}),
        "tokens_total": sum(len(tokens[c["comment_id"]]["t1"]) for c in corpus),
        "words_total": words_total,
        "punct_tokens": kinds["punct"],
        "url_tokens": kinds["url"],
        "emoji_tokens": kinds["emoji"],
        "mixed_tokens": kinds["word_mixed"],
        "latin_tokens": kinds["word_lat"],
        "num_tokens": kinds["num"],
        "other_tokens": kinds["other"],
        "mean_words_per_comment": round(words_total / len(corpus), 2),
        "median_words_per_comment": sorted(lengths)[len(lengths) // 2],
        "max_words_per_comment": max(lengths),
        "date_min": min(c["published_at"] for c in corpus),
        "date_max": max(c["published_at"] for c in corpus),
        "comments_with_quote": sum(1 for c in corpus if c["has_quote"]),
        "missing_metadata": sum(1 for c in corpus
                                 if not c["published_at"] or not c["parent_id"]
                                 and c["depth"] > 0),
        "excluded_comments": len(sel_log["excluded_comments"]),
        "excluded_threads": len(sel_log["excluded_threads"]),
        "selection_counts": sel_log["counts_per_article"],
    }
    (RESULTS / "corpus_stats.json").write_text(
        json.dumps(global_stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(global_stats, ensure_ascii=False, indent=2))
    write_index(corpus, tokens)

    # --- контексты для анализа явлений --------------------------------
    targets = ["ключ", "реп", "язык", "ветк", "слоп", "вайб", "агент", "оркестр",
               "спавн", "сабагент", "джун", "промпт", "коммит", "фикс", "хайп",
               "токен", "модел", "данны", "собак", "мыш", "окн", "лук"]
    conc: dict[str, list[dict]] = defaultdict(list)
    for c in corpus:
        toks = tokens[c["comment_id"]]["t1"]
        for i, x in enumerate(toks):
            if x["kind"] not in WORD_KINDS:
                continue
            low = x["surface"].lower()
            for tgt in targets:
                if low.startswith(tgt):
                    conc[tgt].append({
                        "comment_id": c["comment_id"],
                        "article_id": c["article_id"],
                        "surface": x["surface"],
                        "context": tokens[c["comment_id"]]["text"][max(0, x["start"] - 60):x["end"] + 60].replace("\n", " "),
                        "source_url": c["source_url"],
                    })
    (RESULTS / "concordances.json").write_text(
        json.dumps(conc, ensure_ascii=False, indent=2), encoding="utf-8")
    for tgt, items in conc.items():
        print(f"{tgt:10s} {len(items):3d}", "|", items[0]["surface"] if items else "")


if __name__ == "__main__":
    main()

