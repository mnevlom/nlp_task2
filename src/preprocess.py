"""Шаг 3. Предобработка: единый вход для естественных и сконструированных текстов.

Слои текста (все координаты — по извлечённому тексту, не по HTML):
  full_text_exact    — всё, включая цитаты и блоки кода (контекст для п. 5)
  author_text_exact  — авторская проза без чужих цитат, блоков кода и заглушек медиа
  clean_text_v1      — минимальная очистка (NFC, технические пробелы) + карта координат

Позиции токенов в clean_text_v1 переводятся в author_text_exact через
`pos_map_runs` (см. src/html_text.py:map_span) — карта допускает many-to-one
для составных символов (е + U+0308 -> ё).
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.common import (GOLD, INTERIM, PROCESSED, RAW, RESULTS, comment_url,
                            ensure_dirs, read_jsonl, write_jsonl)
    from src.html_text import clean_v1, extract
else:
    from .common import (GOLD, INTERIM, PROCESSED, RAW, RESULTS, comment_url,
                         ensure_dirs, read_jsonl, write_jsonl)
    from .html_text import clean_v1, extract

# конец предложения: . ! ? … с закрывающими скобками/кавычками, если далее
# пробел и заглавная (или конец строки/текста)
SENT_END = re.compile(r"[.!?…]+[\"'»”)]*(?=\s+[A-ZА-ЯЁ«\"(]|\s*$|\n)")
ABBREV = {
    "т.е", "т.д", "т.п", "т.к", "др", "пр", "г", "гг", "в", "вв", "см", "напр",
    "им", "ул", "стр", "рис", "табл", "млн", "млрд", "тыс", "руб", "грн",
    "напр", "т.н", "т.н", "д", "п", "ч", "ст", "ср", "проф", "акад",
}
LOWER_AFTER_DOT = re.compile(r"\.[ \t]+([а-яёa-z])")


def split_sentences(text: str) -> tuple[list[dict], int]:
    """Сегментация на предложения; возвращает (предложения, число подозрений).

    Подозрение — точка + пробел + строчная буква: такой разрыв не режем
    (после сокращений и инициалов это норма), но считаем для диагностики.
    """
    bounds: list[tuple[int, int]] = []
    start = 0
    for m in SENT_END.finditer(text):
        end = m.end()
        chunk = text[start:end]
        tail = re.findall(r"([A-Za-zА-Яа-яЁё]+)\.$", chunk)
        if tail and tail[-1].lower() in ABBREV:
            continue
        if len(chunk.strip()) < 2:
            continue
        bounds.append((start, end))
        start = end
        while start < len(text) and text[start] in " \n":
            start += 1
    if start < len(text) and text[start:].strip():
        bounds.append((start, len(text)))

    sents = []
    for idx, (s, e) in enumerate(bounds):
        chunk = text[s:e]
        lead = len(chunk) - len(chunk.lstrip())
        trail = len(chunk) - len(chunk.rstrip())
        s2, e2 = s + lead, e - trail
        if s2 >= e2:
            continue
        sents.append({"sent_id": len(sents), "start": s2, "end": e2,
                      "text": text[s2:e2]})
    return sents, len(LOWER_AFTER_DOT.findall(text))


def load_synthetic() -> list[dict]:
    path = GOLD / "synthetic_texts.csv"
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            out.append({"doc_id": row["doc_id"], "text": row["text"]})
    return out


def build_doc(rec: dict) -> dict:
    html = rec.get("raw_html") or ""
    ext = extract(html)
    author = ext["author_text_exact"]
    clean, runs = clean_v1(author)
    sents, lower_dots = split_sentences(clean)
    return {
        "comment_id": rec["comment_id"],
        "doc_id": rec["comment_id"],
        "article_id": rec["article_id"],
        "thread_id": rec["thread_id"],
        "parent_id": rec["parent_id"],
        "depth": rec["depth"],
        "source_url": rec["source_url"],
        "published_at": rec["published_at"],
        "is_synthetic": False,
        "subset": rec.get("subset", "main"),
        "full_text_exact": ext["full_text_exact"],
        "author_text_exact": author,
        "clean_text_v1": clean,
        "pos_map_runs": runs,
        "segments": ext["segments"],
        "seg_counts": ext["counts"],
        "has_quote": ext["has_quote"],
        "has_code_block": ext["has_code_block"],
        "has_inline_code": ext["has_inline_code"],
        "has_media": ext["has_media"],
        "spoiler_chars": ext["spoiler_chars"],
        "sentences": sents,
        "lower_after_dot": lower_dots,
    }


def build_synthetic(syn: dict) -> dict:
    text = syn["text"]
    clean, runs = clean_v1(text)
    sents, lower_dots = split_sentences(clean)
    return {
        "comment_id": syn["doc_id"],
        "doc_id": syn["doc_id"],
        "article_id": "",
        "thread_id": "",
        "parent_id": None,
        "depth": 0,
        "source_url": "",
        "published_at": "",
        "is_synthetic": True,
        "subset": "synthetic",
        "full_text_exact": text,
        "author_text_exact": text,
        "clean_text_v1": clean,
        "pos_map_runs": runs,
        "segments": [{"kind": "prose", "text": clean}],
        "seg_counts": {"prose": len(clean)},
        "has_quote": False,
        "has_code_block": False,
        "has_inline_code": False,
        "has_media": False,
        "spoiler_chars": 0,
        "sentences": sents,
        "lower_after_dot": lower_dots,
    }


def main() -> None:
    ensure_dirs()
    rows = read_jsonl(PROCESSED / "corpus.jsonl")
    docs = [build_doc(r) for r in rows]
    synth = [build_synthetic(s) for s in load_synthetic()]
    all_docs = docs + synth
    write_jsonl(INTERIM / "comments_clean.jsonl", all_docs)

    # примеры для отчёта: где реально что-то удалялось, плюс несколько обычных
    example_rows = []
    interesting = [d for d in docs if d["has_quote"] or d["has_code_block"] or d["has_media"]]
    plain = [d for d in docs if d not in interesting][:5]
    for d in (interesting + plain):
        removed = [f'{s["kind"]}({len(s["text"])})' for s in d["segments"]
                   if not s.get("in_author")]
        example_rows.append({
            "comment_id": d["comment_id"],
            "source_url": d["source_url"],
            "has_quote": int(d["has_quote"]),
            "has_code_block": int(d["has_code_block"]),
            "has_inline_code": int(d["has_inline_code"]),
            "has_media": int(d["has_media"]),
            "spoiler_chars": d["spoiler_chars"],
            "removed_segments": "; ".join(removed),
            "full_text_sample": d["full_text_exact"][:220].replace("\n", " "),
            "author_text_sample": d["author_text_exact"][:220].replace("\n", " "),
            "clean_text_sample": d["clean_text_v1"][:220].replace("\n", " "),
            "reason": "цитата/код/медиа исключены из авторского текста",
        })
    with open(RESULTS / "preprocess_examples.csv", "w", encoding="utf-8-sig",
              newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(example_rows[0].keys()))
        w.writeheader()
        w.writerows(example_rows)

    stats = {
        "comments": len(docs),
        "synthetic": len(synth),
        "with_quote": sum(1 for d in docs if d["has_quote"]),
        "with_code_block": sum(1 for d in docs if d["has_code_block"]),
        "with_inline_code": sum(1 for d in docs if d["has_inline_code"]),
        "with_media": sum(1 for d in docs if d["has_media"]),
        "spoiler_chars": sum(d["spoiler_chars"] for d in docs),
        "sentences": sum(len(d["sentences"]) for d in all_docs),
        "lower_after_dot": sum(d["lower_after_dot"] for d in all_docs),
        "docs_without_sentences": sum(1 for d in all_docs if not d["sentences"]),
        "author_shorter_than_full": sum(1 for d in docs
                                        if len(d["author_text_exact"]) < len(d["full_text_exact"])),
    }
    (INTERIM / "preprocess_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
