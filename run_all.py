"""Единая точка воспроизведения.

    python run_all.py            # полный цикл; сеть только если нет кэша
    python run_all.py --offline  # пересборка из локального кэша HTML, без сети

Офлайн-режим не просто пропускает сбор: он заново разбирает сохранённые
HTML (`collect.py --from-cache`), иначе исправления парсера не применялись бы
к данным. Если кэша нет — падаем с сообщением, какие файлы нужны.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "data/raw/html"

STEPS = [
    ("src/collect.py", "Разбор HTML (кэш или сеть)", ["--from-cache"]),
    ("src/selection.py", "Отбор корпуса (замороженный состав)", []),
    ("src/gold_audit.py", "Агентский аудит эталона и журнал ревизий", []),
    ("src/apply_human_review.py", "Применение человеческого ревью (постоянный слой)", []),
    ("src/preprocess.py", "Предобработка, карта координат, предложения", []),
    ("src/tokenizer.py", "Токенизация T0 / T1 / T2", []),
    ("src/morphology.py", "M0, M0raw, M0_T2, M1, M2a, M2b, M2c", []),
    ("src/align_gold.py", "Выравнивание и валидация эталона", []),
    ("src/evaluate.py", "Метрики и сравнение моделей", []),
    ("src/error_taxonomy.py", "Аудит и классификация ошибок", []),
    ("src/phenomena.py", "Явления пункта 4 и WSD", []),
    ("src/corpus_stats.py", "Статистика корпуса", []),
    ("src/figures.py", "Графики", []),
]


def main() -> int:
    offline = "--offline" in sys.argv
    if offline and not CACHE.exists():
        print(f"нет кэша {CACHE}: офлайн-прогон невозможен.")
        print("Нужны data/raw/html/*.html и data/raw/robots.txt — "
              "либо запустите без --offline.")
        return 2

    env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONIOENCODING": "utf-8"}
    for i, (script, title, extra) in enumerate(STEPS, 1):
        args = [sys.executable, str(ROOT / script)]
        if script == "src/collect.py":
            if offline:
                args += extra
            else:
                print(f"\n[{i}/{len(STEPS)}] {title}: сеть разрешена")
        else:
            print(f"\n[{i}/{len(STEPS)}] {title}")
        t0 = time.time()
        res = subprocess.run(args, cwd=ROOT, env=env, capture_output=True,
                             text=True, encoding="utf-8", errors="replace")
        out = (res.stdout or "").strip()
        err = (res.stderr or "").strip()
        if out:
            print("\n".join(out.splitlines()[-10:]))
        if res.returncode != 0:
            print("ОШИБКА:\n" + err[-4000:])
            return res.returncode
        print(f"    ок, {time.time() - t0:.1f} c")
    print("\nГотово. Отчёт: report/ОТЧЁТ.md, обзор правок: results/review_after_fixes.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
