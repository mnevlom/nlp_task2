"""Шаг 11. Информативные графики (без диаграмм «на всякий случай»)."""
from __future__ import annotations

import csv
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


def fig_lengths() -> None:
    rows = read_jsonl(PROCESSED / "corpus.jsonl")
    import re
    tok = re.compile(r"[A-Za-zА-Яа-яЁё0-9]+(?:[-'][A-Za-zА-Яа-яЁё0-9]+)*")
    lens = [len(tok.findall(r["raw_text"])) for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.hist(lens, bins=range(0, max(lens) + 25, 20), color="#4a7fb5",
            edgecolor="white")
    ax.set_xlabel("слов в комментарии")
    ax.set_ylabel("число комментариев")
    ax.set_title(f"Распределение длины комментариев (n={len(lens)}, "
                 f"медиана {sorted(lens)[len(lens)//2]})")
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(FIGURES / "comment-lengths.png")
    plt.close(fig)


def fig_metrics() -> None:
    rows = list(csv.DictReader(open(RESULTS / "morphology_metrics.csv",
                                    encoding="utf-8-sig")))
    scope = "natural_all"
    models = ["M0", "M1", "M2a"]
    keys = [("lemma_acc", "лемма"), ("upos_acc", "часть речи"),
            ("full_acc", "полный разбор"), ("e2e_full_recall", "end-to-end recall")]
    data = {m: [float(next(r for r in rows if r["model"] == m
                           and r["scope"] == scope)[k]) for k, _ in keys]
            for m in models}
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    width = 0.26
    xs = range(len(keys))
    colors = {"M0": "#9aa7b4", "M1": "#5b8db8", "M2a": "#2f5f8a"}
    for i, m in enumerate(models):
        ax.bar([x + (i - 1) * width for x in xs], data[m], width,
               label=m, color=colors[m])
        for x, v in zip(xs, data[m]):
            ax.text(x + (i - 1) * width, v + 0.01, f"{v:.2f}", ha="center",
                    fontsize=7.5)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([name for _, name in keys])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("доля верных (natural_all, n=428)")
    ax.set_title("Морфоанализ: словарный baseline и контекстные варианты")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(FIGURES / "morphology-metrics.png")
    plt.close(fig)


def fig_errors() -> None:
    rows = list(csv.DictReader(open(RESULTS / "error_audit.csv",
                                    encoding="utf-8-sig")))
    dev = [r for r in rows if r["subset"] == "dev"]
    kinds = Counter()
    for r in dev:
        if r["ok_M0"] == "0":
            if r["lemma_ok_M0"] == "0":
                kinds["лемма"] += 1
            if r["upos_ok_M0"] == "0":
                kinds["часть речи"] += 1
            if r["lemma_ok_M0"] == "1" and r["upos_ok_M0"] == "1":
                kinds["только граммемы"] += 1
    fig, ax = plt.subplots(figsize=(5.8, 3.0))
    items = kinds.most_common()
    ax.barh([k for k, _ in items][::-1], [v for _, v in items][::-1],
            color="#b5654a")
    for i, (_, v) in enumerate(items[::-1]):
        ax.text(v + 1, i, str(v), va="center", fontsize=8)
    ax.set_xlabel("токенов с ошибкой (dev, n=202)")
    ax.set_title("M0: типы расхождений с эталоном")
    ax.grid(alpha=0.25, axis="x")
    fig.tight_layout()
    fig.savefig(FIGURES / "m0-error-types.png")
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    fig_lengths()
    fig_metrics()
    fig_errors()
    print("готово:", [p.name for p in FIGURES.glob("*.png")])


if __name__ == "__main__":
    main()
