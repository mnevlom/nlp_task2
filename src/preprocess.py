"""Шаг 3. Предобработка: точный текст из HTML, clean_text_v1, предложения.

Слои текста:
  raw_html       -> исходная разметка тела комментария (источник истины)
  raw_text_exact -> текст из HTML с сохранением исходных пробелов/переносов,
                    цитаты и код помечены отдельными сегментами
  clean_text_v1  -> минимальная безопасная очистка: NFC, технические пробелы,
                    удаление символов нулевой ширины; регистр, ё, дефисы,
                    пунктуация, эмодзи и иностранные включения сохраняются
Карта позиций clean_text_v1 -> raw_text_exact хранится отрезками запусков.
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path

from bs4 import BeautifulSoup

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.common import INTERIM, PROCESSED, ensure_dirs, read_jsonl, write_jsonl
else:
    from .common import INTERIM, PROCESSED, ensure_dirs, read_jsonl, write_jsonl

ZERO_WIDTH = "\u200b\u200c\u200d\ufeff\u2060"
UNICODE_SPACES = "\u00a0\u2007\u202f\u2009\u200a\u2002\u2003\t"

# конец предложения: . ! ? … (с учётом многоточий и закрывающих скобок/кавычек)
SENT_END = re.compile(r"[.!?…]+[\"'»”)]*(?=\s+[A-ZА-ЯЁ«\"(]|\s*$|\n)")
ABBREV = {
    "т.е", "т.д", "т.п", "т.к", "др", "пр", "г", "гг", "в", "вв", "см", "напр",
    "им", "ул", "стр", "рис", "табл", "млн", "млрд", "тыс", "руб", "грн",
}


def html_to_exact_text(html: str) -> str:
    """Текст из HTML с исходными пробелами; цитата/код/спойлер — отдельными абзацами."""
    if not html:
        return ""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup.find_all("br"):
        tag.replace_with("\n")
    for tag in soup.find_all("img"):
        tag.replace_with(" [изображение] ")
    for tag in soup.find_all("iframe"):
        tag.replace_with(" [встроенное видео] ")
    for tag in soup.find_all("blockquote"):
        tag.replace_with("\n" + tag.get_text(" ") + "\n")
    for tag in soup.find_all(["details"]):
        tag.replace_with("\n" + tag.get_text("\n") + "\n")
    for tag in soup.find_all("p"):
        tag.insert_before("\n\n")
    text = soup.get_text("")
    text = text.replace("\xa0", "\u00a0")
    text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_v1(text: str) -> tuple[str, list[list[int]]]:
    """Возвращает очищенный текст и карту позиций отрезками [clean_start, raw_start, len].

    Правила (только техническая обвязка):
      1) NFC; 2) символы нулевой ширины удаляются;
      3) юникодные пробелы -> обычный пробел;
      4) повторы пробелов -> один; пробелы вокруг переводов строк удаляются;
      5) 3+ переводов строк -> два (абзац сохраняется).
    Буквы, цифры, пунктуация, регистр и ё не меняются.
    """
    text = unicodedata.normalize("NFC", text)
    chars: list[tuple[str, int]] = []
    for i, ch in enumerate(text):
        if ch in ZERO_WIDTH:
            continue
        if ch in UNICODE_SPACES:
            ch = " "
        chars.append((ch, i))

    # 4a: пробелы вокруг переводов строк
    filtered: list[tuple[str, int]] = []
    for ch, i in chars:
        if ch == " " and filtered and filtered[-1][0] == "\n":
            continue
        filtered.append((ch, i))
    # 4b: пробел перед переводом строки убирается
    tmp: list[tuple[str, int]] = []
    for ch, i in filtered:
        if ch == "\n" and tmp and tmp[-1][0] == " ":
            tmp.pop()
        tmp.append((ch, i))
    # 4c: повторы пробелов и переводов строк
    out: list[tuple[str, int]] = []
    for ch, i in tmp:
        if out and ch == " " and out[-1][0] == " ":
            continue
        if out and ch == "\n" and out[-1][0] == "\n":
            run = 0
            for prev, _ in reversed(out):
                if prev == "\n":
                    run += 1
                else:
                    break
            if run >= 2:
                continue
        out.append((ch, i))

    while out and out[0][0].isspace():
        out.pop(0)
    while out and out[-1][0].isspace():
        out.pop()

    clean = "".join(ch for ch, _ in out)
    runs: list[list[int]] = []
    for pos, (_, raw_i) in enumerate(out):
        if runs and runs[-1][1] + runs[-1][2] == raw_i and runs[-1][0] + runs[-1][2] == pos:
            runs[-1][2] += 1
        else:
            runs.append([pos, raw_i, 1])
    return clean, runs


def split_sentences(text: str) -> list[dict]:
    """Сегментация на предложения с сохранением границ в символах."""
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
        s2, e2 = s + lead, e - (len(chunk) - len(chunk.rstrip()))
        if s2 >= e2:
            continue
        sents.append({"sent_id": idx, "start": s2, "end": e2, "text": text[s2:e2]})
    return sents


def main() -> None:
    ensure_dirs()
    rows = read_jsonl(PROCESSED / "corpus.jsonl")
    out = []
    stats = {"comments": len(rows), "changed_by_v1": 0, "sentences": 0,
             "no_sentences": 0}
    for row in rows:
        exact = html_to_exact_text(row["raw_html"])
        clean, runs = clean_v1(exact)
        sents = split_sentences(clean)
        if exact != clean:
            stats["changed_by_v1"] += 1
        stats["sentences"] += len(sents)
        if not sents:
            stats["no_sentences"] += 1
        out.append({
            "comment_id": row["comment_id"],
            "article_id": row["article_id"],
            "thread_id": row["thread_id"],
            "parent_id": row["parent_id"],
            "depth": row["depth"],
            "source_url": row["source_url"],
            "published_at": row["published_at"],
            "raw_text": row["raw_text"],
            "raw_text_exact": exact,
            "clean_text_v1": clean,
            "pos_map_runs": runs,
            "segments": row["segments"],
            "sentences": sents,
        })
    write_jsonl(INTERIM / "comments_clean.jsonl", out)
    (INTERIM / "preprocess_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(stats)
    ex = next(o for o in out if o["raw_text_exact"] != o["clean_text_v1"])
    print("пример изменений v1:", repr(ex["raw_text_exact"][:120]), "->",
          repr(ex["clean_text_v1"][:120]))


if __name__ == "__main__":
    main()
