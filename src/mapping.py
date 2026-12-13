"""Шаг 6. Сопоставление разметок OpenCorpora (pymorphy3) и UD (natasha).

Теги моделей не переписываются: исходный тег сохраняется целиком, а рядом
лежит приведённая к UD интерпретация. Несопоставимые категории отмечаются
явно, а не заполняются «наугад».
"""
from __future__ import annotations

POS_MAP = {
    "NOUN": ("NOUN", {}),
    "ADJF": ("ADJ", {}),
    "ADJS": ("ADJ", {"Variant": "Short"}),
    "COMP": ("ADJ", {"Degree": "Cmp"}),
    # VERB в OpenCorpora — личная форма глагола; UD требует VerbForm=Fin,
    # иначе личные формы несопоставимы с разметкой natasha.
    "VERB": ("VERB", {"VerbForm": "Fin"}),
    "INFN": ("VERB", {"VerbForm": "Inf"}),
    "PRTF": ("VERB", {"VerbForm": "Part"}),
    "PRTS": ("VERB", {"VerbForm": "Part", "Variant": "Short", "Voice": "Pass"}),
    "GRND": ("VERB", {"VerbForm": "Conv"}),
    "NUMR": ("NUM", {}),
    "ADVB": ("ADV", {}),
    "NPRO": ("PRON", {}),
    "PRED": ("ADV", {}),          # предикатив: в UD отдельного класса нет
    "PREP": ("ADP", {}),
    "CONJ": ("CCONJ", {}),
    "PRCL": ("PART", {}),
    "INTJ": ("INTJ", {}),
    "LATN": ("X", {}),
    "PNCT": ("PUNCT", {}),
    "NUMB": ("NUM", {}),
    "UNKN": ("X", {}),
}

CASE_MAP = {
    "nomn": "Nom", "gent": "Gen", "datv": "Dat", "accs": "Acc", "ablt": "Ins",
    "loct": "Loc", "voct": "Nom", "gen1": "Gen", "gen2": "Gen",
    "acc2": "Acc", "loc1": "Loc", "loc2": "Loc",
}
NUMBER_MAP = {"sing": "Sing", "plur": "Plur"}
GENDER_MAP = {"masc": "Masc", "femn": "Fem", "neut": "Neut", "ms-f": "Masc"}
TENSE_MAP = {"pres": "Pres", "past": "Past", "futr": "Fut"}
PERSON_MAP = {"1per": "1", "2per": "2", "3per": "3"}
MOOD_MAP = {"indc": "Ind", "impr": "Imp"}
VOICE_MAP = {"actv": "Act", "passv": "Pass"}
ASPECT_MAP = {"perf": "Perf", "impf": "Imp"}
ANIM_MAP = {"anim": "Anim", "inan": "Inan"}
DEGREE_MAP = {"comp": "Cmp", "supr": "Sup"}

# Категории, которых нет в UD или которые UD не требует:
NOT_IN_UD = {"tran", "intr", "Ms-f", "Fixd", "Dist", "Slng", "Arch", "Litr",
             "Ques", "Dmns", "Prnt", "V-be", "Abbr", "Init", "Phys", "Math",
             "Geox", "Orgn", "Tmbr", "Name", "Surn", "Patr", "Geox", "Infr",
             "Anum", "Poss", "Refl", "Pedag", "Scien", "Erro", "Dz", "Appr"}


def opencorpora_to_ud(tag) -> tuple[str, dict, list[str]]:
    """OpenCorpora-тег pymorphy -> (UPOS, feats, список несопоставленных граммем)."""
    pos = str(tag.POS) if tag.POS is not None else None
    feats: dict[str, str] = {}
    unmapped: list[str] = []

    if pos is None:
        # pymorphy3 отдаёт POS=None для «специальных» тегов (PNCT, NUMB, LATN):
        # часть речи приходится брать из граммем. Найдено на пилоте, до оценки.
        for g in sorted(map(str, tag.grammemes)):
            if g in POS_MAP:
                pos = g
                break
    if pos is None:
        return "X", feats, ["POS=None"]
    upos, base = POS_MAP.get(pos, ("X", {}))
    feats.update(base)

    grams = sorted(str(g) for g in tag.grammemes)
    for g in grams:
        if g == pos:
            continue
        if g in CASE_MAP:
            feats["Case"] = CASE_MAP[g]
        elif g in NUMBER_MAP:
            feats["Number"] = NUMBER_MAP[g]
        elif g in GENDER_MAP:
            feats["Gender"] = GENDER_MAP[g]
        elif g in TENSE_MAP:
            feats["Tense"] = TENSE_MAP[g]
        elif g in PERSON_MAP:
            feats["Person"] = PERSON_MAP[g]
        elif g in MOOD_MAP:
            feats["Mood"] = MOOD_MAP[g]
        elif g in VOICE_MAP:
            feats["Voice"] = VOICE_MAP[g]
        elif g in ASPECT_MAP:
            feats["Aspect"] = ASPECT_MAP[g]
        elif g in ANIM_MAP:
            feats["Animacy"] = ANIM_MAP[g]
        elif g in DEGREE_MAP:
            feats["Degree"] = DEGREE_MAP[g]
        elif g in NOT_IN_UD:
            unmapped.append(g)
        elif g == "Apro":
            # местоименное прилагательное/числительное в UD — DET
            if pos in ("ADJF", "ADJS", "NUMR"):
                upos = "DET"
        elif g in ("inan", "anim"):
            continue
        else:
            unmapped.append(g)

    # краткие формы и причастия: у pymorphy признак «краткость» приходит через POS
    if pos == "PRTS":
        feats.setdefault("Voice", "Pass")
    if pos == "INFN":
        feats.pop("Tense", None)

    return upos, feats, unmapped


def feats_to_str(feats: dict[str, str]) -> str:
    return ",".join(f"{k}={v}" for k, v in sorted(feats.items()))


def parse_feats(s: str) -> dict[str, str]:
    out = {}
    for part in (s or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "=" in part:
            k, v = part.split("=", 1)
            out[k] = v
    return out


def test_mapping() -> list[tuple[str, bool, str]]:
    """Тесты сопоставления на типичных формах (требование ТЗ)."""
    import pymorphy3

    morph = pymorphy3.MorphAnalyzer()
    cases = [
        ("модели", "NOUN", {"Case"}, "существительное с падежной омонимией"),
        ("красивый", "ADJ", {"Case", "Gender"}, "полное прилагательное"),
        ("быстрее", "ADJ", {"Degree"}, "компаратив -> ADJ + Degree=Cmp"),
        ("закрыт", "VERB", {"VerbForm", "Variant"}, "краткое причастие"),
        ("бежать", "VERB", {"VerbForm"}, "инфинитив"),
        ("бегущий", "VERB", {"VerbForm"}, "полное причастие"),
        ("бегая", "VERB", {"VerbForm"}, "деепричастие"),
        ("и", "CCONJ", set(), "сочинительный союз"),
        ("в", "ADP", set(), "предлог: падеж не входит в тег предлога"),
        ("холодно", "ADV", set(), "предикатив -> ADV"),
        ("который", "DET", {"Case"}, "местоименное прилагательное -> DET"),
        ("он", "PRON", {"Case"}, "местоимение-существительное"),
    ]
    results = []
    for word, want_pos, want_feats, note in cases:
        parses = morph.parse(word)
        got_pos, got_feats, _ = opencorpora_to_ud(parses[0].tag)
        ok = got_pos == want_pos and want_feats.issubset(got_feats)
        if not ok:
            # допускаем любой из разборов, если он даёт ожидаемое
            for p in parses[1:]:
                gp, gf, _ = opencorpora_to_ud(p.tag)
                if gp == want_pos and want_feats.issubset(gf):
                    ok = True
                    got_pos, got_feats = gp, gf
                    break
        results.append((word, ok,
                        f"{got_pos} {feats_to_str(got_feats)} ({note})"))
    return results


if __name__ == "__main__":
    for word, ok, info in test_mapping():
        print(("OK  " if ok else "FAIL"), word, "->", info)



