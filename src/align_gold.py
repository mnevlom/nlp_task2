"""Шаг 5. Выравнивание ручного эталона по тексту и сборка gold_tokens.csv.

Эталон хранится в виде последовательности токенов (surface|lemma|UPOS|Feats),
а скрипт находит их границы в тексте последовательным поиском. Если между
токенами не только пробелы, выравнивание считается ошибочным и печатается
диагностика: эталон нельзя «подогнать» под ожидаемый результат.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.common import GOLD, INTERIM, ensure_dirs, read_jsonl
else:
    from .common import GOLD, INTERIM, ensure_dirs, read_jsonl

FIELDS = ["doc_id", "subset", "tok_id", "sent_id", "start", "end", "surface",
          "lemma", "upos", "feats", "alt", "note", "is_synthetic"]


def parse_tsv(path: Path) -> dict[str, dict]:
    docs: dict[str, dict] = {}
    cur = None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.rstrip("\n")
        if not line.strip():
            continue
        if line.startswith("#") and not line.startswith("###"):
            continue
        if line.startswith("###"):
            header = line[3:].strip()
            if "|" in header:
                doc_id, text = header.split("|", 1)
                if " (" in text:
                    text = text.split(" (")[0]
            else:
                doc_id, text = header, None
            cur = doc_id.strip()
            docs[cur] = {"text": text, "tokens": []}
            continue
        parts = line.split("|")
        if len(parts) < 4:
            raise ValueError(f"плохая строка эталона: {raw_line!r}")
        surface, lemma, upos, feats = parts[0], parts[1], parts[2], parts[3]
        alt = parts[4] if len(parts) > 4 else ""
        note = parts[5] if len(parts) > 5 else ""
        docs[cur]["tokens"].append({"surface": surface, "lemma": lemma,
                                    "upos": upos, "feats": feats,
                                    "alt": alt, "note": note})
    return docs


def align(text: str, tokens: list[dict], doc_id: str) -> tuple[list[dict], list[str]]:
    problems: list[str] = []
    out = []
    cursor = 0
    for i, tok in enumerate(tokens):
        s = tok["surface"]
        idx = text.find(s, cursor)
        if idx < 0:
            problems.append(f"{doc_id}[{i}] «{s}» не найдено после позиции {cursor}")
            continue
        gap = text[cursor:idx]
        if gap.strip():
            problems.append(f"{doc_id}[{i}] «{s}»: между токенами не пробел: {gap!r}")
        out.append({**tok, "start": idx, "end": idx + len(s), "tok_id": i})
        cursor = idx + len(s)
    tail = text[cursor:]
    if tail.strip():
        problems.append(f"{doc_id}: после последнего токена осталось {tail[:60]!r}")
    return out, problems


def main() -> None:
    ensure_dirs()
    comments = {r["comment_id"]: r for r in read_jsonl(INTERIM / "comments_clean.jsonl")}
    manifest = json.loads((GOLD / "split_manifest.json").read_text(encoding="utf-8"))
    split_of = {}
    for item in manifest["sample"]:
        split_of[item["comment_id"]] = item["split"]

    natural = parse_tsv(GOLD / "gold_annotations.tsv")
    synthetic = parse_tsv(GOLD / "gold_synthetic.tsv")

    rows: list[dict] = []
    problems: list[str] = []

    for doc_id, doc in natural.items():
        if doc_id not in comments:
            problems.append(f"{doc_id}: нет такого комментария в корпусе")
            continue
        text = comments[doc_id]["clean_text_v1"]
        aligned, probs = align(text, doc["tokens"], doc_id)
        problems.extend(probs)
        sents = comments[doc_id]["sentences"]

        def sent_of(pos: int) -> int:
            for s in sents:
                if s["start"] <= pos < s["end"]:
                    return s["sent_id"]
            return -1

        for tok in aligned:
            rows.append({
                "doc_id": doc_id, "subset": split_of.get(doc_id, "?"),
                "tok_id": tok["tok_id"], "sent_id": sent_of(tok["start"]),
                "start": tok["start"], "end": tok["end"],
                "surface": tok["surface"], "lemma": tok["lemma"],
                "upos": tok["upos"], "feats": tok["feats"],
                "alt": tok["alt"], "note": tok["note"], "is_synthetic": False,
            })

    for doc_id, doc in synthetic.items():
        text = doc["text"]
        aligned, probs = align(text, doc["tokens"], doc_id)
        problems.extend(probs)
        for tok in aligned:
            rows.append({
                "doc_id": doc_id, "subset": "synthetic",
                "tok_id": tok["tok_id"], "sent_id": 0,
                "start": tok["start"], "end": tok["end"],
                "surface": tok["surface"], "lemma": tok["lemma"],
                "upos": tok["upos"], "feats": tok["feats"],
                "alt": tok["alt"], "note": tok["note"], "is_synthetic": True,
            })

    with open(GOLD / "gold_tokens.csv", "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    texts = {"natural": {k: comments[k]["clean_text_v1"] for k in natural if k in comments},
             "synthetic": {k: v["text"] for k, v in synthetic.items()}}
    (GOLD / "doc_texts.json").write_text(json.dumps(texts, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    (GOLD / "gold_alignment_report.json").write_text(json.dumps({
        "tokens": len(rows),
        "docs": len({r["doc_id"] for r in rows}),
        "natural_tokens": sum(1 for r in rows if not r["is_synthetic"]),
        "synthetic_tokens": sum(1 for r in rows if r["is_synthetic"]),
        "problems": problems,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print("токенов в эталоне:", len(rows))
    print("документов:", len({r["doc_id"] for r in rows}))
    print("проблем выравнивания:", len(problems))
    for p in problems[:20]:
        print("  !", p)


if __name__ == "__main__":
    main()

