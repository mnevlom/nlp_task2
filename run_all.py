"""Единая точка воспроизведения исследования.

    python run_all.py            # полный прогон, сеть используется только если нет кэша
    python run_all.py --offline  # только по кэшированным данным (сети нет)

Порядок шагов соответствует research_log.md: сбор -> отбор -> предобработка ->
токенизация -> морфоанализ -> эталон -> оценка -> явления -> графики.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    ("src/collect.py", "Сбор комментариев (кэш data/raw/html)"),
    ("src/selection.py", "Отбор корпуса, dev/holdout, случайная выборка"),
    ("src/preprocess.py", "Предобработка, карта позиций, предложения"),
    ("src/tokenizer.py", "Токенизация T0/T1 и типизация"),
    ("src/morphology.py", "M0 / M1 / M2a / M2b"),
    ("src/align_gold.py", "Выравнивание ручного эталона"),
    ("src/evaluate.py", "Метрики и аудит ошибок"),
    ("src/error_taxonomy.py", "Классификация ошибок"),
    ("src/phenomena.py", "Явления пункта 4"),
    ("src/corpus_stats.py", "Статистика корпуса и конкордансы"),
    ("src/figures.py", "Графики"),
]


def main() -> int:
    offline = "--offline" in sys.argv
    if offline:
        missing = not (ROOT / "data/raw/html").exists()
        if missing:
            print("нет кэша data/raw/html — офлайн-прогон невозможен")
            return 2
        # офлайн: подменяем сетевой шаг проверкой кэша
    env = {"PYTHONPATH": str(ROOT), "PYTHONIOENCODING": "utf-8"}
    import os
    env_full = {**os.environ, **env}
    for i, (script, title) in enumerate(STEPS, 1):
        if offline and script == "src/collect.py":
            print(f"[{i}/{len(STEPS)}] {title}: пропуск (офлайн, используется кэш)")
            continue
        print(f"\n[{i}/{len(STEPS)}] {title}")
        t0 = time.time()
        res = subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT,
                             env=env_full, capture_output=True, text=True,
                             encoding="utf-8", errors="replace")
        out = (res.stdout or "").strip()
        err = (res.stderr or "").strip()
        if out:
            print("\n".join(out.splitlines()[-8:]))
        if res.returncode != 0:
            print("ОШИБКА:\n" + err[-3000:])
            return res.returncode
        print(f"    ок, {time.time() - t0:.1f} c")
    print("\nГотово. Результаты: results/, отчёт: report/ОТЧЁТ.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())


