"""Шаг 5. Выравнивание ручного эталона по тексту и валидация.

Главное отличие от прежней версии: скрипт **падает** (exit code 1), если
выравнивание некорректно, а не печатает предупреждение и продолжает. Метрики
считаются только по проверенному эталону.

Тексты берутся из `data/interim/comments_clean.jsonl` (natural + synthetic),
а не из заголовков TSV: никаких эвристик вида «обрезать по " ("».
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.common import GOLD, INTERIM, ensure_dirs, read_jsonl
    from src.html_text import map_span
else:
    from .common import GOLD, INTERIM, ensure_dirs, read_jsonl
    from .html_text import map_span

FIELDS = ["doc_id", "subset", "tok_id", "sent_id", "start", "end", "surface",
          "lemma", "upos", "feats", "alt", "note", "is_synthetic",
          "start_exact", "end_exact", "annotation_status"]
KNOWN_SUBSETS = {"dev", "holdout", "synthetic"}


def parse_tsv(path: Path) -> dict[str, list[dict]]:
    docs: dict[str, list[dict]] = {}
    cur = None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.rstrip("\n")
        if not line.strip():
            continue
        if line.startswith("#") and not line.startswith("###"):
            continue
        if line.startswith("###"):
            cur = line[3:].strip().split("|")[0].strip()
            docs[cur] = []
            continue
        if cur is None:
            raise SystemExit(f"{path.name}: токен вне документа: {raw_line!r}")
        parts = line.split("|")
        if len(parts) < 4:
            raise SystemExit(f"{path.name}: плохая строка эталона: {raw_line!r}")
        docs[cur].append({
            "surface": parts[0], "lemma": parts[1], "upos": parts[2],
            "feats": parts[3],
            "alt": parts[4] if len(parts) > 4 else "",
            "note": parts[5] if len(parts) > 5 else "",
        })
    return docs


def align(text: str, tokens: list[dict], doc_id: str) -> tuple[list[dict], list[str]]:
    problems: list[str] = []
    out: list[dict] = []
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
        if text[idx:idx + len(s)] != s:
            problems.append(f"{doc_id}[{i}] «{s}»: срез текста не совпал")
        out.append({**tok, "start": idx, "end": idx + len(s), "tok_id": i})
        cursor = idx + len(s)
    tail = text[cursor:]
    if tail.strip():
        problems.append(f"{doc_id}: после последнего токена осталось {tail[:60]!r}")
    return out, problems


def load_human() -> dict[tuple[str, str], dict]:
    path = GOLD / "human_review.csv"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8-sig") as fh:
        return {(r["doc_id"], str(int(r["tok_id"]))): r for r in csv.DictReader(fh)}


def main() -> None:
    ensure_dirs()
    human = load_human()
    docs = {d["doc_id"]: d for d in read_jsonl(INTERIM / "comments_clean.jsonl")}
    manifest = json.loads((GOLD / "split_manifest.json").read_text(encoding="utf-8"))
    split_of = {str(x["comment_id"]): x["split"] for x in manifest["sample"]}

    natural = parse_tsv(GOLD / "gold_annotations.tsv")
    synthetic = parse_tsv(GOLD / "gold_synthetic.tsv")

    rows: list[dict] = []
    problems: list[str] = []
    seen_spans: set[tuple] = set()

    def emit(doc_id: str, subset: str, aligned: list[dict], is_syn: bool) -> None:
        doc = docs.get(doc_id)
        if doc is None:
            problems.append(f"{doc_id}: нет документа в comments_clean.jsonl")
            return
        text = doc["clean_text_v1"]
        sents = doc["sentences"]
        runs = doc["pos_map_runs"]

        def sent_of(pos: int) -> int:
            for s in sents:
                if s["start"] <= pos < s["end"]:
                    return s["sent_id"]
            return -1

        for tok in aligned:
            key = (doc_id, tok["start"], tok["end"])
            if key in seen_spans:
                problems.append(f"{doc_id}: дубликат span {tok['start']}:{tok['end']}")
                continue
            seen_spans.add(key)
            exact = map_span(runs, tok["start"], tok["end"])
            rows.append({
                "doc_id": doc_id, "subset": subset, "tok_id": tok["tok_id"],
                "sent_id": sent_of(tok["start"]),
                "start": tok["start"], "end": tok["end"],
                "surface": tok["surface"], "lemma": tok["lemma"],
                "upos": tok["upos"], "feats": tok["feats"],
                "alt": tok["alt"], "note": tok["note"], "is_synthetic": is_syn,
                "start_exact": exact[0] if exact else "",
                "end_exact": exact[1] if exact else "",
                "annotation_status": ("human_verified"
                                      if (doc_id, str(tok["tok_id"])) in human
                                      else "agent_reviewed"),
            })

    for doc_id, toks in natural.items():
        doc = docs.get(doc_id)
        if doc is None:
            problems.append(f"{doc_id}: нет документа")
            continue
        subset = split_of.get(doc_id)
        if subset not in KNOWN_SUBSETS:
            problems.append(f"{doc_id}: неизвестный subset {subset!r}")
            continue
        aligned, probs = align(doc["clean_text_v1"], toks, doc_id)
        problems.extend(probs)
        emit(doc_id, subset, aligned, False)

    for doc_id, toks in synthetic.items():
        doc = docs.get(doc_id)
        if doc is None:
            problems.append(f"{doc_id}: нет текста синтетического примера")
            continue
        aligned, probs = align(doc["clean_text_v1"], toks, doc_id)
        problems.extend(probs)
        emit(doc_id, "synthetic", aligned, True)

    report = {
        "tokens": len(rows),
        "docs": len({r["doc_id"] for r in rows}),
        "natural_tokens": sum(1 for r in rows if not r["is_synthetic"]),
        "synthetic_tokens": sum(1 for r in rows if r["is_synthetic"]),
        "problems": problems,
        "status": "ok" if not problems else "FAILED",
        "annotation_status": "agent_reviewed; pending_human_review",
    }
    (GOLD / "gold_alignment_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if problems:
        print("ВЫРАВНИВАНИЕ НЕ ПРОШЛО:", len(problems), "проблем")
        for p in problems[:25]:
            print("  !", p)
        raise SystemExit(1)

    rows.sort(key=lambda r: (r["doc_id"], r["tok_id"]))
    with open(GOLD / "gold_tokens.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    # тексты документов и таблица для человека
    doc_texts = {r["doc_id"]: docs[r["doc_id"]]["clean_text_v1"] for r in rows}
    (GOLD / "doc_texts.json").write_text(
        json.dumps({"natural": {k: v for k, v in doc_texts.items()
                                if docs[k]["is_synthetic"] is False},
                    "synthetic": {k: v for k, v in doc_texts.items()
                                  if docs[k]["is_synthetic"] is True}},
                   ensure_ascii=False, indent=2), encoding="utf-8")

    review = []
    for r in rows:
        text = docs[r["doc_id"]]["clean_text_v1"]
        s, e = r["start"], r["end"]
        review.append({
            "doc_id": r["doc_id"], "subset": r["subset"], "tok_id": r["tok_id"],
            "surface": r["surface"],
            "context": text[max(0, s - 45):e + 45].replace("\n", " "),
            "lemma": r["lemma"], "upos": r["upos"], "feats": r["feats"],
            "alt": r["alt"], "note": r["note"],
            "agent_status": r["annotation_status"],
            "human_decision": human.get((r["doc_id"], str(r["tok_id"])),
                                        {}).get("human_decision", ""),
            "human_comment": human.get((r["doc_id"], str(r["tok_id"])),
                                       {}).get("human_comment", ""),
        })
    with open(GOLD / "review_for_user.csv", "w", encoding="utf-8-sig",
              newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(review[0].keys()))
        w.writeheader()
        w.writerows(review)

    print(f"эталон: {len(rows)} токенов, {report['docs']} документов")
    print(f"natural: {report['natural_tokens']}, synthetic: {report['synthetic_tokens']}")
    print("проблем выравнивания: 0")


if __name__ == "__main__":
    main()
