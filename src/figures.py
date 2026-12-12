"""Шаг 11. Графики из итоговых CSV (без ручных чисел)."""
from __future__ import annotations

import csv
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.common import FIGURES, PROCESSED, RESULTS, ensure_dirs, read_jsonl
else:
    from .common import FIGURES, PROCESSED, RESULTS, ensure_dirs, read_jsonl

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "figure.dpi": 140})
WORD = re.compile(r"[A-Za-zА-Яа-яЁё0-9]+(?:[-'][A-Za-zА-Яа-яЁё0-9]+)*")


def fig_lengths() -> None:
    rows = read_jsonl(PROCESSED / "corpus.jsonl")
    lens = [len(WORD.findall(r["raw_text"])) for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.hist(lens, bins=range(0, max(lens) + 25, 20), color="#4a7fb5",
            edgecolor="white")
    ax.set_xlabel("слов в комментарии (авторский текст)")
    ax.set_ylabel("число комментариев")
    ax.set_title(f"Длина комментариев (n={len(lens)}, "
                 f"медиана {sorted(lens)[len(lens) // 2]})")
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(FIGURES / "comment-lengths.png")
    plt.close(fig)


def fig_metrics() -> None:
    rows = list(csv.DictReader(open(RESULTS / "morphology_metrics.csv",
                                    encoding="utf-8-sig")))
    models = ["M0", "M1", "M2a", "M2c"]
    keys = [("lemma_no_yo_acc", "лемма\n(без ё)"), ("upos_acc", "часть речи"),
            ("full_acc", "полный разбор"), ("e2e_recall", "end-to-end recall")]
    data = {}
    for m in models:
        r = next(x for x in rows if x["model"] == m and x["scope"] == "natural_all")
        data[m] = [float(r[k]) for k, _ in keys]
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    width = 0.2
    colors = {"M0": "#9aa7b4", "M1": "#5b8db8", "M2a": "#2f5f8a", "M2c": "#7aa17a"}
    xs = range(len(keys))
    for i, m in enumerate(models):
        ax.bar([x + (i - 1.5) * width for x in xs], data[m], width,
               label=m, color=colors[m])
        for x, v in zip(xs, data[m]):
            ax.text(x + (i - 1.5) * width, v + 0.012, f"{v:.2f}", ha="center",
                    fontsize=7)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([n for _, n in keys])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("доля верных (natural_all, n=428)")
    ax.set_title("Морфоанализ: словарь, контекст и гибриды")
    ax.legend(frameon=False, ncols=4, loc="lower center")
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(FIGURES / "morphology-metrics.png")
    plt.close(fig)


def fig_yo() -> None:
    rows = list(csv.DictReader(open(RESULTS / "morphology_metrics.csv",
                                    encoding="utf-8-sig")))
    models = ["M0", "M1", "M2a"]
    strict, no_yo = [], []
    for m in models:
        r = next(x for x in rows if x["model"] == m and x["scope"] == "natural_all")
        strict.append(float(r["full_acc"]))
        no_yo.append(float(r["full_no_yo_acc"]))
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    xs = range(len(models))
    ax.bar([x - 0.18 for x in xs], strict, 0.36, label="строго (с ё)", color="#4a7fb5")
    ax.bar([x + 0.18 for x in xs], no_yo, 0.36, label="без различия е/ё", color="#c98b5f")
    for x, (a, b) in enumerate(zip(strict, no_yo)):
        ax.text(x - 0.18, a + 0.012, f"{a:.3f}", ha="center", fontsize=7.5)
        ax.text(x + 0.18, b + 0.012, f"{b:.3f}", ha="center", fontsize=7.5)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(models)
    ax.set_ylim(0, 1)
    ax.set_ylabel("полный разбор, natural_all")
    ax.set_title("Вклад орфографии: ё против е")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(FIGURES / "yo-effect.png")
    plt.close(fig)


def fig_errors() -> None:
    rows = list(csv.DictReader(open(RESULTS / "error_taxonomy.csv",
                                    encoding="utf-8-sig")))
    dev = [r for r in rows if r["subset"] in ("dev", "holdout")]
    kinds = Counter(r["type_M0"] for r in dev if r["type_M0"] not in ("ok",))
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    items = kinds.most_common(8)[::-1]
    ax.barh([k for k, _ in items], [v for _, v in items], color="#b5654a")
    for i, (_, v) in enumerate(items):
        ax.text(v + 0.5, i, str(v), va="center", fontsize=8)
    ax.set_xlabel("токенов (dev + holdout, n=531)")
    ax.set_title("M0: типы расхождений с эталоном")
    ax.grid(alpha=0.25, axis="x")
    fig.tight_layout()
    fig.savefig(FIGURES / "m0-error-types.png")
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    fig_lengths()
    fig_metrics()
    fig_yo()
    fig_errors()
    print("готово:", sorted(p.name for p in FIGURES.glob("*.png")))


if __name__ == "__main__":
    main()
