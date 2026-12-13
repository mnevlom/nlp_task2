# ДЗ № 2. Морфоразбор и WSD на комментариях Хабра

Воспроизводимое исследование ошибок морфологического анализа на русскоязычных
комментариях Хабра о вайб-кодинге и агентной разработке (2026 г.).

**Технический черновик отчёта:** [`report/ОТЧЁТ.md`](report/ОТЧЁТ.md)
**Сводка правок после ревью:** [`results/review_after_fixes.md`](results/review_after_fixes.md)
**Проверка публикации данных:** [`results/data_publication_check.md`](results/data_publication_check.md)
**Журнал итераций:** [`research_log.md`](research_log.md)
**Источники:** [`sources.md`](sources.md) · **Права и удаление данных:** [`NOTICE.md`](NOTICE.md)

## Что здесь есть

| Артефакт | Что содержит |
|---|---|
| `run_all.py` | единая точка воспроизведения (13 шагов) |
| `src/html_text.py` | единый экстрактор: авторский текст, цитаты, код, медиа, карта координат |
| `src/tokenizer.py` | T0 (regex), T1 (Razdel), T2 (гибрид), контроль покрытия |
| `src/morphology.py` | M0, M0raw, M0_T2, M1, M2a, M2b, M2c |
| `src/scoring.py` | единое сравнение: strict / без ё / lenient / по признакам |
| `src/evaluate.py` | метрики по scope, coverage, oracle, последовательные сравнения |
| `src/error_taxonomy.py` | аудит ошибок по spans, независимые флаги |
| `src/phenomena.py` | пункт 4 и WSD-мини-эксперимент |
| `data/gold/annotation_guidelines.md` | соглашение о разметке и статусы |
| `data/gold/human_review.csv` | ревью пользователя: 622 решения (`+` / `fix`) |
| `data/gold/human_overrides.csv` | 99 принятых правок поверх агентского эталона |
| `data/gold/review_for_user.csv` | 622 токена с заполненными решениями |
| `data/gold/gold_tokens.csv` | эталон (координаты проверены валидатором) |
| `data/gold/synthetic_texts.csv` | 15 сконструированных текстов |
| `data/corpus_index.csv` | индекс корпуса: ID, URL, длины, dev/holdout |
| `results/` | метрики, аудит, таксономия, явления, WSD, дискурс, графики |
| `notebooks/01_research.ipynb` | компактный разбор результатов |
| `runs/baseline/` | исходные результаты до ревизии (локально) |

## Установка

Нужен Python 3.10+ (проверено на 3.14.7).

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Два ограничения окружения:
* `natasha 1.6` использует `pymorphy2`, а тот требует `pkg_resources` —
  держите `setuptools<81` (зафиксировано в `requirements.txt`);
* модуль называется `src/tokenizer.py`, а не `tokenize.py`, чтобы не
  перекрывать стандартный `tokenize` (иначе падает `yargy`).

## Запуск

```powershell
.venv\Scripts\python run_all.py            # полный цикл; сеть — только если нет кэша
.venv\Scripts\python run_all.py --offline  # пересборка из локального HTML без сети (~30 с)
```

Офлайн-режим **не пропускает сбор**, а вызывает `collect.py --from-cache`:
сохранённый HTML разбирается заново, поэтому исправления парсера
воспроизводятся. Если кэша нет — скрипт завершается с сообщением, каких файлов
не хватает.

Пошагово:

```powershell
.venv\Scripts\python src\collect.py --from-cache
.venv\Scripts\python src\selection.py
.venv\Scripts\python src\gold_audit.py
.venv\Scripts\python src\preprocess.py
.venv\Scripts\python src\tokenizer.py
.venv\Scripts\python src\morphology.py
.venv\Scripts\python src\align_gold.py
.venv\Scripts\python src\evaluate.py
.venv\Scripts\python src\error_taxonomy.py
.venv\Scripts\python src\phenomena.py
.venv\Scripts\python src\corpus_stats.py
.venv\Scripts\python src\figures.py
```

`src\align_gold.py` завершается с кодом 1 при любой проблеме выравнивания:
метрики не считаются по непроверенному эталону.

## Тесты

```powershell
.venv\Scripts\python -m unittest discover -s tests -v
```

33 теста на HTML-фикстурах внутри файла (приватный кэш не нужен): вложенность
и thread/parent/depth, company-URL, цитата вне авторского текста, отсутствие
склейки слов, NFC «е + U+0308 → ё» с картой координат, ZWJ, T0/T1/T2 и покрытие
непробельных символов, `compare()` на ошибке `Voice` и пропущенном признаке,
допустимые альтернативы, ключ по span вместо порядкового номера, целостность
эталона, наличие всех 15 synthetic во всех моделях, WSD (два значения,
конфликт, отказ, окно), совпадение эталона с человеческим ревью,
идемпотентность применения ревью и неизменность подтверждённых строк агентом.

## Правила сбора и публикации данных

* `robots.txt` читается первым запросом; при запрете пути сбор останавливается,
  при 403/429/капче — тоже, с записью причины.
* Пауза между запросами 11 с (`Crawl-delay: 10` + запас), каждая страница
  загружается один раз и кэшируется с sha256.
* Логины авторов в аналитике заменены псевдонимами `u1…uN`; профили не
  собираются.
* Полные тексты публикуются с указанием источника и порядком удаления по
  требованию (`NOTICE.md`). Решение о разделении на «локальный / публичный»
  набор остаётся за владельцем: см. `results/review_after_fixes.md`, п. 7.

## Ограничения

* Корпус мал (99 комментариев, 4 312 словоформ) и не репрезентативен.
* Эталон подтверждён одним аннотатором; 61 правка не является независимой
  ручной разметкой (помечена `[AI-правка]`).
* Эталон (622 токена) проверен пользователем: 584 строки подтверждены,
  38 исправлены вручную, 61 правка принята из ревью (`[AI-правка]`); статус
  `human_verified`, провенанс — `results/human_review_applied.csv`.
* Исторический holdout (226 токенов) не является слепым тестом после ревизии.
* Различия в 0,2–2 п.п. статистически не проверялись.
* Синтаксический парсер не запускался; схемы в п. 5 ручные.
* Taiga (пункт 7 ТЗ) не выполнялась; итоговый DOCX не создавался.
