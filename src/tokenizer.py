"""Шаг 4. Токенизация и типизация. T0 (regex), T1 (Razdel), T2 (гибрид).

T2 защищает технические объекты (URL, e-mail, пути, смайлики) от разбиения,
остальной текст отдаёт Razdel. Контролируется покрытие непробельных символов:
нетипизированные символы не теряются, а помечаются как `other`.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from razdel import tokenize as razdel_tokenize

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.common import INTERIM, PROCESSED, ensure_dirs, read_jsonl, write_jsonl
else:
    from .common import INTERIM, PROCESSED, ensure_dirs, read_jsonl, write_jsonl

EMOJI_RANGES = (
    "\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F0FF"
    "\U00002190-\U000021FF\U00002B00-\U00002BFF\U0000FE0F\U0000200D"
    "\U0001F1E6-\U0001F1FF"
)

TOKEN_RE = re.compile(
    rf"(?P<URL>https?://[^\s<>\"«»]+|www\.[^\s<>\"«»]+)"
    rf"|(?P<EMAIL>[\w.+-]+@[\w-]+\.[\w.-]+)"
    rf"|(?P<PATH>(?:~|\./|\.\./)?(?:[A-Za-z0-9_.\-]+/)+[A-Za-z0-9_.\-]+(?:\.[A-Za-z0-9]+)?)"
    rf"|(?P<MENTION>[@#][A-Za-zА-Яа-яЁё0-9_]+)"
    rf"|(?P<NUM>\d+(?:[.,]\d+)*)"
    rf"|(?P<WORD>[A-Za-zА-Яа-яЁё]+(?:[-'\u2011][A-Za-zА-Яа-яЁё0-9]+)*)"
    rf"|(?P<LETTER>[^\W\d_]+)"
    rf"|(?P<EMOJI>[{EMOJI_RANGES}]+)"
    rf"|(?P<PUNCT>[^\w\s]|_)",
    re.UNICODE,
)

# объекты, которые T2 не отдаёт Razdel
PROTECT_RE = re.compile(
    rf"(?P<URL>https?://[^\s<>\"«»]+|www\.[^\s<>\"«»]+)"
    rf"|(?P<EMAIL>[\w.+-]+@[\w-]+\.[\w.-]+)"
    rf"|(?P<PATH>(?:~|\./|\.\./)?(?:[A-Za-z0-9_.\-]+/)+[A-Za-z0-9_.\-]+(?:\.[A-Za-z0-9]+)?)"
    rf"|(?P<SMILEY>(?<![\d:])(?::|;|=)-?[)(\]\[DPp3]+)",
    re.UNICODE,
)

CYR = re.compile(r"[А-Яа-яЁё]")
LAT = re.compile(r"[A-Za-z]")
REPEAT = re.compile(r"([А-Яа-яЁё])\1{2,}")


def classify(surface: str, kind_re: str | None) -> str:
    if kind_re == "LETTER":
        return "word_other"
    if kind_re == "WORD":
        cyr = bool(CYR.search(surface))
        lat = bool(LAT.search(surface))
        if cyr and lat:
            return "word_mixed"
        return "word_cyr" if cyr else "word_lat"
    if kind_re:
        return kind_re.lower()
    if surface.isdigit():
        return "num"
    if all(not ch.isalnum() for ch in surface):
        return "punct"
    return "other"


def normalize_form(surface: str) -> tuple[str, list[str]]:
    """Нормализация ТОЛЬКО для входа словаря (исследуется как абляция)."""
    flags: list[str] = []
    form = surface
    if REPEAT.search(form):
        form = REPEAT.sub(r"\1", form)
        flags.append("repeat_collapsed")
    return form, flags


def tokenize_re(text: str) -> list[dict]:
    out = []
    for m in TOKEN_RE.finditer(text):
        form, flags = normalize_form(m.group())
        out.append({"start": m.start(), "end": m.end(), "surface": m.group(),
                    "kind": classify(m.group(), m.lastgroup),
                    "form_norm": form, "norm_flags": flags})
    return out


def tokenize_razdel(text: str) -> list[dict]:
    out = []
    for tok in razdel_tokenize(text):
        surface = tok.text
        if not surface.strip():
            continue
        m = TOKEN_RE.fullmatch(surface)
        form, flags = normalize_form(surface)
        out.append({"start": tok.start, "end": tok.stop, "surface": surface,
                    "kind": classify(surface, m.lastgroup if m else None),
                    "form_norm": form, "norm_flags": flags})
    return out


def tokenize_hybrid(text: str) -> list[dict]:
    """T2: защищённые интервалы + Razdel на остальном тексте."""
    protected: list[tuple[int, int]] = []
    for m in PROTECT_RE.finditer(text):
        s, e = m.start(), m.end()
        if m.lastgroup == "URL":
            # не приклеиваем завершающую пунктуацию: «.../1/.» -> URL без точки
            while e > s and text[e - 1] in ".,;:!?»\"'":
                e -= 1
        if e <= s or (protected and s < protected[-1][1]):
            continue
        protected.append((s, e))

    out: list[dict] = []
    pos = 0
    for s, e in protected + [(len(text), len(text))]:
        if s > pos:
            for tok in tokenize_razdel(text[pos:s]):
                tok["start"] += pos
                tok["end"] += pos
                out.append(tok)
        if s < len(text) and e > s:
            surface = text[s:e]
            m = PROTECT_RE.fullmatch(surface)
            form, flags = normalize_form(surface)
            kind = "url" if (m and m.lastgroup == "URL") else \
                   "email" if (m and m.lastgroup == "EMAIL") else \
                   "path" if (m and m.lastgroup == "PATH") else "other"
            out.append({"start": s, "end": e, "surface": surface,
                        "kind": kind, "form_norm": form, "norm_flags": flags})
        pos = e
    out.sort(key=lambda t: t["start"])
    return out


def coverage_gaps(text: str, tokens: list[dict]) -> list[tuple[int, int]]:
    """Непробельные интервалы, не покрытые ни одним токеном."""
    gaps = []
    cursor = 0
    for t in tokens:
        if t["start"] > cursor and text[cursor:t["start"]].strip():
            gaps.append((cursor, t["start"]))
        cursor = max(cursor, t["end"])
    if cursor < len(text) and text[cursor:].strip():
        gaps.append((cursor, len(text)))
    return gaps


def fill_gaps(text: str, tokens: list[dict]) -> tuple[list[dict], int]:
    gaps = coverage_gaps(text, tokens)
    for s, e in gaps:
        tokens.append({"start": s, "end": e, "surface": text[s:e],
                       "kind": "other", "form_norm": text[s:e],
                       "norm_flags": ["uncovered"]})
    tokens.sort(key=lambda t: t["start"])
    return tokens, len(gaps)


def main() -> None:
    ensure_dirs()
    docs = read_jsonl(INTERIM / "comments_clean.jsonl")
    out = []
    stats = {"docs": len(docs), "t0": 0, "t1": 0, "t2": 0, "gaps_t0": 0,
             "gaps_t1": 0, "gaps_t2": 0, "t0_eq_t1": 0, "t2_diff_t1": 0}
    for d in docs:
        text = d["clean_text_v1"]
        t0, g0 = fill_gaps(text, tokenize_re(text))
        t1, g1 = fill_gaps(text, tokenize_razdel(text))
        t2, g2 = fill_gaps(text, tokenize_hybrid(text))
        stats["t0"] += len(t0); stats["t1"] += len(t1); stats["t2"] += len(t2)
        stats["gaps_t0"] += g0; stats["gaps_t1"] += g1; stats["gaps_t2"] += g2
        if [t["surface"] for t in t0] == [t["surface"] for t in t1]:
            stats["t0_eq_t1"] += 1
        if [(t["start"], t["end"]) for t in t1] != [(t["start"], t["end"]) for t in t2]:
            stats["t2_diff_t1"] += 1
        out.append({
            "comment_id": d["comment_id"], "doc_id": d["doc_id"],
            "article_id": d["article_id"], "is_synthetic": d["is_synthetic"],
            "subset": d["subset"], "text": text, "sentences": d["sentences"],
            "pos_map_runs": d["pos_map_runs"],
            "t0": t0, "t1": t1, "t2": t2,
        })
    write_jsonl(PROCESSED / "tokens.jsonl", out)
    (PROCESSED / "tokenize_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))

    # регрессионные примеры из ревью
    cases = ["см. https://habr.com/ru/articles/1/.", "src/main.py", "кто-нибудь",
             "JS-слопа", "CV-моделькой", "DoDы", "👩\u200d💻", "70-80", "3-амиго"]
    for c in cases:
        print(f'  {c!r:42s} T1={[t["surface"] for t in tokenize_razdel(c)]}')
        print(f'  {"":42s} T2={[t["surface"] for t in tokenize_hybrid(c)]}')


if __name__ == "__main__":
    main()
