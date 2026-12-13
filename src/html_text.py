"""Единый экстрактор текста комментария из HTML.

Один экстрактор для всего пайплайна: и `collect.py`, и `preprocess.py` берут
текст отсюда, поэтому цитата, код и медиа больше не могут «вернуться» в
авторский текст на втором проходе.

Слои:
  * `author_text_exact` — авторская проза: абзацы, inline-код, текст ссылок,
    спойлер с авторским текстом. Цитаты чужих реплик, блоки кода и заглушки
    медиа исключены; на месте исключённого блока ставится разделитель, чтобы
    слова по краям не склеивались.
  * `full_text_exact` — всё, включая цитаты и код (контекст для пункта 5).
  * `segments` — типизированные фрагменты в порядке документа.

Координаты считаются в извлечённом тексте, а не в HTML: обещать смещения
HTML-документа здесь нельзя.
"""
from __future__ import annotations

import re
import unicodedata

from bs4 import BeautifulSoup, NavigableString, Tag

# типы, которые входят в авторский текст
AUTHOR_KINDS = {"prose", "space", "br", "block", "inline_code", "link", "spoiler"}
# типы, которые исключаются из авторского текста (но остаются в full/segments)
EXCLUDED_KINDS = {"quote", "code_block", "image", "embed"}

BLOCK_TAGS = {"p", "div", "section", "li", "ul", "ol", "h1", "h2", "h3", "h4",
              "h5", "h6", "table", "tr", "td", "th", "figure", "figcaption",
              "details", "summary"}

WS = re.compile(r"[ \t]+")
NLS = re.compile(r"[ \t]*\n[ \t]*")
MANY_NL = re.compile(r"\n{3,}")


def _norm_ws(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = WS.sub(" ", text)
    text = NLS.sub("\n", text)
    text = MANY_NL.sub("\n\n", text)
    return text.strip()


def extract(html: str) -> dict:
    """HTML тела комментария -> авторский текст, полный текст, сегменты."""
    if not html:
        return {"author_text_exact": "", "full_text_exact": "",
                "segments": [], "counts": {}, "has_quote": False,
                "has_code_block": False, "has_inline_code": False,
                "has_media": False, "spoiler_chars": 0}

    soup = BeautifulSoup(html, "lxml")
    segs: list[dict] = []

    def push(kind: str, text: str, **extra) -> None:
        segs.append({"kind": kind, "text": text, **extra})

    def walk(node) -> None:
        for child in node.children:
            if isinstance(child, NavigableString):
                text = str(child)
                if text.strip():
                    push("prose", text)
                elif text:
                    push("space", " ")
                continue
            if not isinstance(child, Tag):
                continue
            name = child.name
            if name == "blockquote":
                push("quote", _norm_ws(child.get_text(" ")))
            elif name == "pre":
                push("code_block", child.get_text())
            elif name == "code":
                push("inline_code", child.get_text())
            elif name == "details":
                # спойлер: это авторский текст, но отдельного типа — решение
                # описано в REPORT/annotation_guidelines: включаем в авторский
                # текст, чтобы не терять содержание, и помечаем тип.
                push("block", "\n\n")
                push("spoiler", _norm_ws(child.get_text("\n")))
                push("block", "\n\n")
            elif name == "img":
                push("image", child.get("alt") or "")
            elif name == "iframe":
                push("embed", "")
            elif name == "a":
                text = _norm_ws(child.get_text(" "))
                push("link", text, href=child.get("href", ""))
            elif name == "br":
                push("br", "\n")
            elif name in BLOCK_TAGS:
                push("block", "\n\n")
                walk(child)
                push("block", "\n\n")
            else:
                walk(child)

    walk(soup)

    author_parts: list[str] = []
    author_pos = 0
    full_parts: list[str] = []
    counted = {k: 0 for k in sorted({s["kind"] for s in segs})}
    for seg in segs:
        counted[seg["kind"]] = counted.get(seg["kind"], 0) + len(seg["text"])
        if seg["kind"] in AUTHOR_KINDS:
            seg["in_author"] = True
            seg["author_start"] = author_pos
            seg["author_end"] = author_pos + len(seg["text"])
            author_parts.append(seg["text"])
            author_pos += len(seg["text"])
        else:
            seg["in_author"] = False
            # разделитель, чтобы слова по краям удалённого блока не склеились
            if seg["text"].strip() or seg["kind"] in ("image", "embed"):
                author_parts.append(" ")
                author_pos += 1
        if seg["kind"] == "image":
            full_parts.append(" [изображение] ")
        elif seg["kind"] == "embed":
            full_parts.append(" [встроенное видео] ")
        else:
            full_parts.append(seg["text"])

    author = _norm_ws("".join(author_parts))
    full = _norm_ws("".join(full_parts))
    return {
        "author_text_exact": author,
        "full_text_exact": full,
        "segments": segs,
        "counts": counted,
        "has_quote": any(s["kind"] == "quote" for s in segs),
        "has_code_block": any(s["kind"] == "code_block" for s in segs),
        "has_inline_code": any(s["kind"] == "inline_code" for s in segs),
        "has_media": any(s["kind"] in ("image", "embed") for s in segs),
        "spoiler_chars": counted.get("spoiler", 0),
    }


# --------------------------------------------------------------------------- #
# очистка v1 с картой координат exact -> clean
# --------------------------------------------------------------------------- #
TECH_ZERO_WIDTH = {"\u200b", "\ufeff", "\u2060"}   # ZWJ/ZWNJ (200C/200D) сохраняем
UNICODE_SPACES = set("\u00a0\u2007\u202f\u2009\u200a\u2002\u2003\u2028\u2029\t")


def _is_mark(ch: str) -> bool:
    return unicodedata.category(ch).startswith("M")


def nfc_chars(text: str) -> list[tuple[str, list[int]]]:
    """NFC по кластерам «база + комбинирующие знаки» с привязкой к индексам.

    Для «е» + U+0308 получается один символ «ё», ссылающийся сразу на два
    исходных индекса (many-to-one).
    """
    out: list[tuple[str, list[int]]] = []
    i, n = 0, len(text)
    while i < n:
        j = i + 1
        while j < n and _is_mark(text[j]):
            j += 1
        cluster = text[i:j]
        nfc = unicodedata.normalize("NFC", cluster)
        idxs = list(range(i, j))
        if len(nfc) == 1:
            out.append((nfc, idxs))
        elif len(nfc) == len(idxs):
            out.extend((ch, [idxs[k]]) for k, ch in enumerate(nfc))
        else:
            out.extend((ch, idxs[:]) for ch in nfc)
        i = j
    return out


def clean_v1(exact: str) -> tuple[str, list[list[int]]]:
    """NFC + технические пробелы. Возвращает текст и карту запусков.

    Карта: [clean_start, clean_len, exact_start, exact_len]. Для составных
    символов exact_len может быть больше clean_len (many-to-one).
    """
    chars = nfc_chars(exact)

    # символы нулевой ширины (кроме ZWJ/ZWNJ) удаляются
    chars = [(ch, idx) for ch, idx in chars if ch not in TECH_ZERO_WIDTH]
    # юникодные пробелы -> обычный
    chars = [(" " if ch in UNICODE_SPACES else ch, idx) for ch, idx in chars]

    # пробелы вокруг переводов строк и повторы
    step1: list[tuple[str, list[int]]] = []
    for ch, idx in chars:
        if ch == " " and step1 and step1[-1][0] == "\n":
            continue
        step1.append((ch, idx))

    step2: list[tuple[str, list[int]]] = []
    for ch, idx in step1:
        if ch == "\n" and step2 and step2[-1][0] == " ":
            step2.pop()
        step2.append((ch, idx))

    out: list[tuple[str, list[int]]] = []
    for ch, idx in step2:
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
        out.append((ch, idx))

    while out and out[0][0].isspace():
        out.pop(0)
    while out and out[-1][0].isspace():
        out.pop()

    clean = "".join(ch for ch, _ in out)

    runs: list[list[int]] = []
    clean_pos = 0
    for ch, idxs in out:
        start = idxs[0]
        length = idxs[-1] - idxs[0] + 1
        linear = (length == 1)
        if runs and linear and runs[-1][2] + runs[-1][3] == start \
                and runs[-1][0] + runs[-1][1] == clean_pos \
                and runs[-1][1] == runs[-1][3]:
            runs[-1][1] += 1
            runs[-1][3] += 1
        elif runs and linear and runs[-1][0] + runs[-1][1] == clean_pos \
                and runs[-1][1] == runs[-1][3] and runs[-1][2] + runs[-1][3] == start:
            runs[-1][1] += 1
            runs[-1][3] += 1
        else:
            runs.append([clean_pos, 1, start, length])
        clean_pos += 1
    return clean, runs


def map_span(runs: list[list[int]], cstart: int, cend: int) -> tuple[int, int] | None:
    """Интервал в clean -> интервал в exact (по карте запусков)."""
    if cstart >= cend:
        return None
    es = ee = None
    for cs, cl, xs, xl in runs:
        if cs + cl <= cstart or cs >= cend:
            continue
        lo = max(cs, cstart)
        hi = min(cs + cl, cend)
        off_lo = lo - cs
        off_hi = hi - cs
        if cl == xl:
            s = xs + off_lo
            e = xs + off_hi
        else:  # составной символ: тянем весь кластер
            s = xs if off_lo == 0 else xs + off_lo
            e = xs + xl
        es = s if es is None else min(es, s)
        ee = e if ee is None else max(ee, e)
    if es is None:
        return None
    return es, ee
