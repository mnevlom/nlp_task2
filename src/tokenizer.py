"""Шаг 4. Токенизация и типизация токенов.

T0 — регулярное выражение (базовая линия).
T1 — Razdel (специализированный токенизатор русского языка).
Типизация нужна, чтобы отделить пунктуацию/URL/эмодзи от слов и не отправлять
в морфоанализатор то, что не является словоформой.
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

# порядок альтернатив важен: URL/почта/упоминания перехватываются до слов
TOKEN_RE = re.compile(
    rf"(?P<URL>https?://[^\s<>\"«»]+|www\.[^\s<>\"«»]+)"
    rf"|(?P<EMAIL>[\w.+-]+@[\w-]+\.[\w.-]+)"
    rf"|(?P<MENTION>[@#][A-Za-zА-Яа-яЁё0-9_]+)"
    rf"|(?P<NUM>\d+(?:[.,]\d+)*)"
    rf"|(?P<WORD>[A-Za-zА-Яа-яЁё]+(?:[-'\u2011][A-Za-zА-Яа-яЁё0-9]+)*)"
    rf"|(?P<EMOJI>[{EMOJI_RANGES}]+)"
    rf"|(?P<PUNCT>[^\w\s])",
    re.UNICODE,
)

CYR = re.compile(r"[А-Яа-яЁё]")
LAT = re.compile(r"[A-Za-z]")
REPEAT = re.compile(r"([А-Яа-яЁё])\1{2,}")


def classify(surface: str, kind_re: str) -> str:
    if kind_re == "WORD":
        cyr = bool(CYR.search(surface))
        lat = bool(LAT.search(surface))
        if cyr and lat:
            return "word_mixed"
        if cyr:
            return "word_cyr"
        return "word_lat"
    return kind_re.lower()


def normalize_form(surface: str) -> tuple[str, list[str]]:
    """Нормализация ТОЛЬКО для входа морфоанализатора (v2). Оригинал не меняется."""
    flags: list[str] = []
    form = surface
    if REPEAT.search(form):
        form = REPEAT.sub(r"\1", form)
        flags.append("repeat_collapsed")
    low = form.lower()
    if low in {"ща", "щас"}:
        pass
    return form, flags


def tokenize_re(text: str) -> list[dict]:
    out = []
    for m in TOKEN_RE.finditer(text):
        kind = classify(m.group(), m.lastgroup)
        form, flags = normalize_form(m.group())
        out.append({
            "start": m.start(), "end": m.end(), "surface": m.group(),
            "kind": kind, "form_norm": form, "norm_flags": flags,
        })
    return out


def tokenize_razdel(text: str) -> list[dict]:
    out = []
    for tok in razdel_tokenize(text):
        surface = tok.text
        if not surface.strip():
            continue
        m = TOKEN_RE.fullmatch(surface)
        if m:
            kind = classify(surface, m.lastgroup)
        elif surface.isdigit():
            kind = "num"
        elif all(not ch.isalnum() for ch in surface):
            kind = "punct"
        else:
            kind = "other"
        form, flags = normalize_form(surface)
        out.append({
            "start": tok.start, "end": tok.stop, "surface": surface,
            "kind": kind, "form_norm": form, "norm_flags": flags,
        })
    return out


def main() -> None:
    ensure_dirs()
    rows = read_jsonl(INTERIM / "comments_clean.jsonl")
    out = []
    diff_comments = 0
    diff_tokens = 0
    for row in rows:
        text = row["clean_text_v1"]
        t0 = tokenize_re(text)
        t1 = tokenize_razdel(text)
        s0 = [t["surface"] for t in t0]
        s1 = [t["surface"] for t in t1]
        if s0 != s1:
            diff_comments += 1
            diff_tokens += abs(len(s0) - len(s1))
        out.append({
            "comment_id": row["comment_id"],
            "article_id": row["article_id"],
            "thread_id": row["thread_id"],
            "text": text,
            "sentences": row["sentences"],
            "t0": t0,
            "t1": t1,
            "same_sequence": s0 == s1,
        })
    write_jsonl(PROCESSED / "tokens.jsonl", out)
    stats = {
        "comments": len(out),
        "t0_tokens": sum(len(o["t0"]) for o in out),
        "t1_tokens": sum(len(o["t1"]) for o in out),
        "comments_with_diff": diff_comments,
    }
    (PROCESSED / "tokenize_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(stats)
    # показательные расхождения T0/T1
    shown = 0
    for o in out:
        s0 = [t["surface"] for t in o["t0"]]
        s1 = [t["surface"] for t in o["t1"]]
        if s0 != s1 and shown < 3:
            import difflib
            print("\n---", o["comment_id"])
            for line in difflib.unified_diff(s0, s1, "T0", "T1", lineterm="", n=2):
                print(line)
            shown += 1


if __name__ == "__main__":
    main()
