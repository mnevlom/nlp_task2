"""Применение человеческого ревью к эталону (постоянный слой поверх агентского).

Два файла:
  * `data/gold/human_review.csv` — что вернул пользователь: по строке на токен,
    решение `+` / `fix`, поля разбора и пояснение;
  * `data/gold/human_overrides.csv` — зафиксированная разница «агентский эталон →
    принятое решение» (создаётся при импорте ревью и дальше не меняется).

Скрипт идемпотентен: повторный запуск даёт тот же результат, ручные правки не
затираются агентом, потому что выполняются ПОСЛЕ `gold_audit.py` и всегда
переписывают строку значениями из `human_overrides.csv`.

Провенанс в отчётах:
  * решение `fix` — ручное решение пользователя;
  * решение `+` с пометкой `[AI-правка]` — правка, предложенная на этапе ревью и
    подтверждённая пользователем (не выдаётся за ручную).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.common import GOLD, RESULTS, ensure_dirs
else:
    from .common import GOLD, RESULTS, ensure_dirs

FIELDS = ("lemma", "upos", "feats", "alt", "note")


def clean(value: str) -> str:
    """Поле TSV не может содержать разделитель и перевод строки."""
    return (value or "").replace("|", ";").replace("\n", " ").strip()
FILES = {"natural": "gold_annotations.tsv", "synthetic": "gold_synthetic.tsv"}


def read_blocks(path: Path) -> tuple[list[str], dict[str, list[int]]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    blocks: dict[str, list[int]] = {}
    cur = None
    for i, line in enumerate(lines):
        if line.startswith("###"):
            cur = line[3:].strip().split("|")[0].strip()
            blocks[cur] = []
        elif cur is not None and line.strip() and not line.startswith("#"):
            blocks[cur].append(i)
    return lines, blocks


def main() -> None:
    ensure_dirs()
    over_path = GOLD / "human_overrides.csv"
    if not over_path.exists():
        raise SystemExit("нет data/gold/human_overrides.csv: сначала импортируйте ревью")
    with open(over_path, encoding="utf-8-sig") as fh:
        overrides = list(csv.DictReader(fh))

    by_doc: dict[str, list[dict]] = {}
    for o in overrides:
        by_doc.setdefault(o["doc_id"], []).append(o)

    applied = []
    changed_files = 0
    for kind, name in FILES.items():
        path = GOLD / name
        lines, blocks = read_blocks(path)
        file_changed = False
        for doc_id, items in by_doc.items():
            idxs = blocks.get(doc_id)
            if idxs is None:
                continue
            for o in items:
                k = int(o["tok_id"])
                if k >= len(idxs):
                    raise SystemExit(f"{doc_id}: tok_id {k} вне документа")
                line_no = idxs[k]
                parts = lines[line_no].split("|")
                if parts[0] != o["surface"]:
                    raise SystemExit(
                        f"{doc_id}[{k}]: «{parts[0]}» != «{o['surface']}» — "
                        f"эталон и ревью разошлись, применять нельзя")
                new = [o["surface"]] + [clean(o[f"new_{f}"]) for f in FIELDS]
                if parts != new:
                    lines[line_no] = "|".join(new)
                    file_changed = True
                applied.append({
                    "doc_id": doc_id, "tok_id": k, "surface": o["surface"],
                    "decision": o["decision"],
                    "provenance": ("manual_user" if o["decision"] == "fix"
                                   else "ai_edit_accepted"),
                    "old": "|".join(parts[1:]),
                    "new": "|".join(new[1:]),
                    "comment": o["comment"],
                    "subset": "synthetic" if doc_id.startswith("syn") else "natural",
                })
        if file_changed:
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            changed_files += 1

    applied.sort(key=lambda r: (r["doc_id"], r["tok_id"]))
    with open(RESULTS / "human_review_applied.csv", "w", encoding="utf-8-sig",
              newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(applied[0].keys()))
        w.writeheader()
        w.writerows(applied)

    stats = {
        "review_rows": len({(o["doc_id"], o["tok_id"]) for o in overrides}),
        "overrides": len(overrides),
        "manual_decisions": sum(1 for o in overrides if o["decision"] == "fix"),
        "accepted_ai_edits": sum(1 for o in overrides if o["decision"] != "fix"),
        "files_changed": changed_files,
        "status": "human_verified",
    }
    (GOLD / "human_review_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
