"""Шаг 10. Пункт 4: неологизмы, омонимия и WSD — на новых данных (P1.3).

Что изменилось после ревью:
  * примеры привязаны к точному span `(doc_id, start, end)`, а не к одному
    смещению: слово может встречаться дважды;
  * ответы M0/M1/M2a/M2b/M2c подставляются из файлов предсказаний;
  * synthetic-примеры получают реальные ответы анализаторов, а не пустые поля;
  * WSD-правило работает по целевому токену и локальному окну в токенах,
    с границами слов, отказом (abstain) и обработкой конфликта маркеров;
  * отчёт WSD считает покрытие и точность только среди покрытых случаев.

Интерпретации — экспертные (LLM), не человеческий эталон.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.common import GOLD, PROCESSED, RESULTS, ensure_dirs, read_jsonl
else:
    from .common import GOLD, PROCESSED, RESULTS, ensure_dirs, read_jsonl

MODELS = ["M0", "M1", "M2a", "M2b", "M2c"]

# (id, явление, подтип, doc_id, форма, вхождение, интерпретация, механизм,
#  последствия, ограничение)
CASES = [
    ("N1", "неологизм", "дефисное заимствование", "30201628", "вайб-кодинг", 0,
     "Слово вне словаря: M0 разбирает его как «неизвестное + известный "
     "компонент» и получает лемму «вайба-кодинга»; M1/M2 держат форму как лемму.",
     "дефисная адаптация заимствования; дефис воспринимается как граница",
     "для неологизмов нужен слой OOV или глоссарий", "одно вхождение в корпусе"),
    ("N2", "неологизм", "сленговое заимствование", "30201360", "слоп", 0,
     "«Слоп» (AI slop). M0 угадывает существительное, M1 — глагол «слопать»: "
     "контекст «слоп виден» не помогает ни одному анализатору.",
     "омонимия с разговорным глаголом, OOV", "морфология не решает значение",
     "единственное вхождение"),
    ("N3", "неологизм", "усечение", "30562060", "репо", 0,
     "«Репо» — усечение от репозиторий. M0 даёт наречие, M1 — «репый».",
     "усечение + OOV", "сленг разработчиков систематически проваливается в OOV",
     "3 вхождения с учётом «репу/репозиторий»"),
    ("N4", "неологизм", "композит", "30114746", "нейрослопом", 0,
     "«Нейрослоп» — контаминация «нейро-» и «слоп»; M0 верно даёт твор. падеж, "
     "M1 ошибается в роде и падеже.",
     "префиксальное словообразование", "суффиксно-префиксная модель pymorphy "
     "даёт верную гипотезу чаще контекстной", "род выведен по аналогии"),
    ("N5", "неологизм", "окказионализм", "30561492", "вайбжизнь", 0,
     "Серия «вайбсекс, вайбспорт, вайбжизнь»: род наследуется от опорного "
     "компонента; словарной опоры нет ни у одной модели.",
     "словосложение с неизменяемой первой частью", "нужен анализ по опорному "
     "компоненту", "три примера из одной шутливой реплики"),
    ("N6", "неологизм", "жаргонизм", "30207056", "вайбкодерам", 0,
     "M0 верно даёт дат. падеж мн. числа, M1 — им. падеж женского рода: "
     "согласование с «есть где разгуляться» разрушено.",
     "суффиксальное словообразование; одушевлённость только из контекста",
     "одушевлённость неологизмов выводится синтаксически", "норма спорна"),
    ("G1", "грамматическая омонимия", "число/падеж", "30117254", "трактора", 0,
     "«Трактора» = им. мн. или род. ед.; разрешается согласованием с «паровые» "
     "и позицией подлежащего. Обе модели выбирают род. ед.",
     "кумуляция граммем во флексии; согласование как средство снятия омонимии",
     "без синтаксического слоя согласование не используется",
     "просторечная форма на -а"),
    ("G2", "грамматическая омонимия", "падеж аббревиатуры", "30562608", "ИИ", 0,
     "Одна форма — три падежа. M0 берёт словарный разбор «ия»; M1 даёт PROPN, "
     "но Gen вместо Ins.",
     "неизменяемая аббревиатура: падеж выражается окружением",
     "для аббревиатур лемма должна совпадать с формой",
     "норма рода у аббревиатур неустойчива"),
    ("G3", "грамматическая омонимия", "притяжательное/личное", "30117254", "его", 0,
     "«в его нелегкой работе»: притяжательное DET без согласовательных граммем. "
     "M0 выбирает личное местоимение, M1 — DET без падежа (это верно по UD).",
     "омонимия личного и притяжательного употребления",
     "притяжательность решается на уровне NP", "только порядок слов"),
    ("G4", "грамматическая омонимия", "существительное/причастие", "30207780",
     "данные", 0,
     "«выдавать данные»: существительное, омонимичное причастию «данный». "
     "M0 выбирает причастие и разрушает управление, M1 — существительное.",
     "субстантивация причастия", "нужна валентность глагола «выдавать»",
     "3 вхождения, все существительные"),
    ("G5", "грамматическая омонимия", "падеж после предлога", "30565282", "ветке", 0,
     "После «в» возможен предложный или винительный; M0 даёт дательный "
     "(формально невозможен), M1 — предложный.",
     "управление предлога", "падеж зависимого не контролируется без дерева",
     "проверка опирается на эталон"),
    ("W1", "лексическая омонимия", "язык: система/орган", "30562390", "язык", 0,
     "«новый язык программирования»: значение «знаковая система». Граммемы "
     "разбираются, значение не выводится; M1 к тому же ставит именительный.",
     "полисемия при одной лемме", "WSD — отдельный слой",
     "значение «орган» в корпусе отсутствует"),
    ("W2", "лексическая омонимия", "ветка: git/дерево", "30565282", "ветке", 0,
     "«код в ветке» — ветка системы контроля версий; маркеры PASS/commit/ревизия.",
     "метонимический перенос", "правило по маркерам решает такие случаи",
     "n=3"),
    ("W3", "лексическая омонимия", "репозиторий/репа", "30235128", "репозитории", 0,
     "Терминологическое значение; разговорное «репа» совпадает с овощем.",
     "омонимия усечения и бытового слова", "нужен глоссарий предметной области",
     "овощное значение только в синтетике"),
    # synthetic: реальные ответы моделей
    ("S5", "грамматическая омонимия", "род. ед./им. мн. (synthetic)", "syn05",
     "модели", 0, "«Настройки модели слетели»: «модели» — род. ед. при "
     "«настройки» (им. мн.). Проверка на сконструированной паре.",
     "та же форма в двух падежах", "контекст снимает омонимию", "пример синтетический"),
    ("S6", "грамматическая омонимия", "вин. мн. (synthetic)", "syn06", "модели", 0,
     "«Мы сравнили модели»: вин. мн. при переходном глаголе. Минимальная пара "
     "к S5 — меняется только контекст, форма та же.",
     "та же форма в другом падеже", "контекст снимает омонимию", "пример синтетический"),
    ("S9", "лексическая омонимия", "ключ-credential (synthetic)", "syn09", "ключ", 0,
     "«У агента другой ключ API»: значение credential; морфология одинакова "
     "с S10.", "полисемия", "WSD вне морфологии", "пример синтетический"),
    ("S10", "лексическая омонимия", "ключ-родник (synthetic)", "syn10", "ключ", 0,
     "«В лесу бьёт ключ»: значение «источник»; форма и разбор те же, что в S9.",
     "полисемия", "WSD вне морфологии", "пример синтетический"),
    ("S11", "лексическая омонимия", "репа-repo (synthetic)", "syn11", "репе", 0,
     "«Код лежит в репе»: сленговое «репозиторий», словарная лемма «репа».",
     "сленговое усечение", "значение не выводится", "пример синтетический"),
    ("S12", "лексическая омонимия", "репа-овощ (synthetic)", "syn12", "репе", 0,
     "«В репе много витаминов»: прямое значение; та же форма и лемма.",
     "омонимия значения при общей морфологии", "WSD вне морфологии",
     "пример синтетический"),
]

# --------------------------------------------------------------------------- #
# WSD: инвентарь значений и маркеры
# --------------------------------------------------------------------------- #
INVENTORY = {
    "ключ": {
        "credential": ["api", "токен", "доступ", "конфиг", "credential", "лимит",
                       "сервер", "секрет"],
        "spring": ["лес", "родник", "бьёт", "бьет", "вода", "источник", "ручей"],
    },
    "репа": {
        "repo": ["git", "гит", "коммит", "commit", "бранч", "branch", "репозитор",
                 "push", "pull", "merge", "мерж", "код"],
        "vegetable": ["витамин", "огород", "грядк", "суп", "борщ", "урожай",
                      "варёная", "вареная", "рецепт"],
    },
    "ветка": {
        "git": ["git", "гит", "коммит", "commit", "мерж", "merge", "push",
                "main", "master", "репозитор", "ревизи"],
        "tree": ["дерев", "листв", "весной", "птиц", "сад", "ствол"],
    },
}

WSD_CASES = [
    # (text, target, expected, origin)
    ("У агента другой ключ API.", "ключ", "credential", "synthetic"),
    ("В лесу бьёт ключ.", "ключ", "spring", "synthetic"),
    ("Код лежит в репе.", "репе", "repo", "synthetic"),
    ("В репе много витаминов.", "репе", "vegetable", "synthetic"),
    ("Сделайте мелкую репу в Гите, дате тестовое.", "репу", "repo", "natural"),
    ("его можно найти в моем репо в бранче publish", "репо", "repo", "natural"),
    # контрпримеры, не использованные при подборе маркеров
    ("Я сохранил код, а потом приготовил суп из репы.", "репы", "vegetable",
     "synthetic_control"),
    ("Ключ от квартиры лежит в кармане.", "ключ", None, "synthetic_control"),
    ("Ветка дерева за окном качается.", "ветка", "tree", "synthetic_control"),
    ("Нужно запушить в ветку main до вечера.", "ветку", "git", "synthetic_control"),
]

WINDOW_TOKENS = 6


def tokenize_words(text: str) -> list[tuple[int, int, str]]:
    return [(m.start(), m.end(), m.group().lower())
            for m in re.finditer(r"[A-Za-zА-Яа-яЁё0-9_]+(?:[-'][A-Za-zА-Яа-яЁё0-9_]+)*",
                                 text)]


def lemma_group(word: str) -> str | None:
    w = word.lower()
    for base in INVENTORY:
        if w.startswith(base[:3]) and base in ("репа", "ветка", "ключ"):
            if base == "репа" and w.startswith(("реп", "репо")):
                return base
            if base == "ветка" and w.startswith("ветк"):
                return base
            if base == "ключ" and w.startswith("ключ"):
                return base
    return None


def sense_of(text: str, target_span: tuple[int, int]) -> tuple[str | None, list[str], str]:
    """(значение | None, найденные маркеры, причина отказа)."""
    words = tokenize_words(text)
    idx = next((i for i, (s, e, _) in enumerate(words)
                if s == target_span[0] and e == target_span[1]), None)
    target_word = text[target_span[0]:target_span[1]].lower()
    base = lemma_group(target_word)
    if idx is None or base is None:
        return None, [], "target_not_found"
    lo = max(0, idx - WINDOW_TOKENS)
    hi = min(len(words), idx + WINDOW_TOKENS + 1)
    window = [w for (s, e, w) in words[lo:hi] if (s, e) != target_span]

    scores: Counter = Counter()
    found: list[str] = []
    for sense, markers in INVENTORY[base].items():
        for mark in markers:
            if any(w.startswith(mark) for w in window):
                scores[sense] += 1
                found.append(f"{sense}:{mark}")
    if not scores:
        return None, found, "no_markers"
    top = scores.most_common()
    if len(top) > 1 and top[0][1] == top[1][1]:
        return None, found, "conflict"
    return top[0][0], found, ""


def run_wsd() -> dict:
    rows = []
    for text, target, expected, origin in WSD_CASES:
        spans = [(s, e) for s, e, w in tokenize_words(text) if w == target.lower()]
        if not spans:
            rows.append({"text": text, "target": target, "expected": expected,
                         "predicted": None, "abstain_reason": "target_not_found",
                         "markers": [], "origin": origin,
                         "ok": expected is None})
            continue
        span = spans[0]
        pred, markers, reason = sense_of(text, span)
        rows.append({
            "text": text, "target": target, "target_start": span[0],
            "target_end": span[1], "expected": expected, "predicted": pred,
            "abstain_reason": reason, "markers": markers, "origin": origin,
            "ok": pred == expected,
        })
    covered = [r for r in rows if r["predicted"] is not None]
    correct = [r for r in covered if r["ok"]]
    abstain = [r for r in rows if r["predicted"] is None]
    explicit_abstain_ok = [r for r in abstain if r["expected"] is None]
    return {
        "cases": rows,
        "n": len(rows),
        "covered": len(covered),
        "coverage": round(len(covered) / len(rows), 4),
        "correct": len(correct),
        "precision_covered": round(len(correct) / len(covered), 4) if covered else 0.0,
        "abstain": len(abstain),
        "abstain_on_unknown": len(explicit_abstain_ok),
        "wrong": len(covered) - len(correct),
        "window_tokens": WINDOW_TOKENS,
        "note": "правило иллюстративное; маркеры подобраны на части примеров",
    }


def main() -> None:
    ensure_dirs()
    docs = {d["doc_id"]: d for d in read_jsonl(PROCESSED / "tokens.jsonl")}
    clean = {d["doc_id"]: d for d in
             read_jsonl(PROCESSED.parent / "interim" / "comments_clean.jsonl")}
    preds = {m: {(r["doc_id"], r["start"], r["end"]): r
                 for r in read_jsonl(PROCESSED / f"tokens_{m}.jsonl")}
             for m in MODELS}

    out = []
    problems = []
    for (pid, phen, sub, doc_id, form, occ, interp, mech, effect, limit) in CASES:
        doc = docs.get(doc_id)
        if doc is None:
            problems.append(f"{pid}: нет документа {doc_id}")
            continue
        text = doc["text"]
        # границы слова: «язык» не должно находиться внутри «языковых»
        pattern = (r"(?<![A-Za-zА-Яа-яЁё0-9_])" + re.escape(form)
                   + r"(?![A-Za-zА-Яа-яЁё0-9_])")
        hits = [(m.start(), m.end()) for m in re.finditer(pattern, text,
                                                          flags=re.IGNORECASE)]
        if len(hits) <= occ:
            problems.append(f"{pid}: «{form}» не найдено (вхождение {occ})")
            continue
        s, e = hits[occ]
        rec = {"id": pid, "phenomenon": phen, "subtype": sub,
               "subset": "synthetic" if doc["is_synthetic"] else doc["subset"],
               "doc_id": doc_id, "surface": text[s:e], "start": s, "end": e,
               "context": text[max(0, s - 90):e + 90].replace("\n", " "),
               "source_url": clean[doc_id].get("source_url", ""),
               "gold": "", "dict_status": "", "interpretation": interp,
               "mechanism": mech, "pipeline_effect": effect, "limitation": limit}
        g = gold_lookup(doc_id, s, e)
        if g:
            rec["gold"] = f'{g["lemma"]}|{g["upos"]}|{g["feats"]}'
        for m in MODELS:
            p = preds[m].get((doc_id, s, e))
            rec[m] = f'{p["lemma"]}|{p["upos"]}|{p["feats"]}' if p else "NOT_ALIGNED"
        p0 = preds["M0"].get((doc_id, s, e))
        if p0:
            rec["dict_status"] = ("в словаре" if p0.get("method") == "dictionary"
                                  else f'не в словаре ({p0.get("method")})')
        out.append(rec)

    if problems:
        print("ПРОБЛЕМЫ:", problems)
        raise SystemExit(1)

    with open(RESULTS / "linguistic_phenomena.csv", "w", encoding="utf-8-sig",
              newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader(); w.writerows(out)

    wsd = run_wsd()
    (RESULTS / "wsd_mini_experiment.json").write_text(
        json.dumps(wsd, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"контекстов: {len(out)}")
    for r in out:
        print(f'  {r["id"]:3s} {r["surface"]:14s} gold={r["gold"][:28]:28s} '
              f'M1={r["M1"][:34]}')
    print(f'\nWSD: покрыто {wsd["covered"]}/{wsd["n"]} '
          f'(coverage {wsd["coverage"]:.2f}), верно из покрытых '
          f'{wsd["correct"]}/{wsd["covered"]} ({wsd["precision_covered"]:.2f}), '
          f'отказов {wsd["abstain"]}, ошибок {wsd["wrong"]}')
    for r in wsd["cases"]:
        print(f'  {r["origin"]:18s} {r["target"]:7s} -> {r["predicted"]} '
              f'(ожидалось {r["expected"]}) {"OK" if r["ok"] else ""} '
              f'{r["abstain_reason"]}')


def gold_lookup(doc_id: str, s: int, e: int) -> dict | None:
    path = GOLD / "gold_tokens.csv"
    if not hasattr(gold_lookup, "_cache"):
        with open(path, encoding="utf-8-sig") as fh:
            gold_lookup._cache = {(r["doc_id"], int(r["start"]), int(r["end"])): r
                                  for r in csv.DictReader(fh)}
    return gold_lookup._cache.get((doc_id, s, e))


if __name__ == "__main__":
    main()
