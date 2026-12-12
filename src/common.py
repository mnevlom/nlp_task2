"""Общие утилиты: пути, конфиг, версии окружения."""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
GOLD = DATA / "gold"
RESULTS = ROOT / "results"
REPORT = ROOT / "report"
FIGURES = RESULTS / "figures"


def ensure_dirs() -> None:
    for p in (DATA, RAW, INTERIM, PROCESSED, GOLD, RESULTS, FIGURES, REPORT,
              RAW / "html"):
        p.mkdir(parents=True, exist_ok=True)


def load_config() -> dict:
    with open(ROOT / "config.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)



def comment_url(article_url: str, comment_id: str) -> str:
    """Канонический URL комментария: исходный путь статьи + якорь.

    Сохраняет /ru/companies/<company>/articles/<id>/, снимает суффикс
    /comments/ и добавляет #comment_<id>.
    """
    base = (article_url or "").strip()
    if base.endswith("/comments/"):
        base = base[: -len("/comments/")]
    elif base.endswith("/comments"):
        base = base[: -len("/comments")]
    if base.endswith("/"):
        base = base[:-1]
    return f"{base}/#comment_{comment_id}"


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def env_versions() -> dict:
    """Фактические версии инструментов на момент запуска."""
    import importlib.metadata as md

    packages = ["pymorphy3", "pymorphy3-dicts-ru", "pymorphy2", "pymorphy2-dicts-ru",
                "razdel", "natasha", "yargy", "navec", "slovnet", "requests",
                "beautifulsoup4", "lxml", "pandas", "numpy"]
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for name in packages:
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = None
    return out
