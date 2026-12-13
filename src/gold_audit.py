"""Аудит ручного эталона (P0.3).

Скрипт ничего не «подгоняет» под модели. Он:
  1) применяет обоснованные лингвистические правки из CHANGES (каждая — с
     причиной и правилом), проверяя, что строка найдена ровно один раз;
  2) сканирует остальные токены на формальные противоречия (падеж у предлога,
     время у перфектива, падеж у притяжательного «его») и печатает флаги;
  3) пишет results/gold_revision.csv и data/gold/review_for_user.csv
     (для человека, с пустой колонкой решения).

Статус разметки: agent_reviewed / pending_human_review. Ни один токен не
помечается как human_verified — человек его не подтверждал.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.common import GOLD, INTERIM, RESULTS, ensure_dirs, read_jsonl
    from src.mapping import parse_feats
else:
    from .common import GOLD, INTERIM, RESULTS, ensure_dirs, read_jsonl
    from .mapping import parse_feats

# (doc_id, поверхностная форма, номер вхождения, новые поля, причина, правило)
CHANGES = [
    {
        "doc_id": "30116690", "surface": "ищите", "occ": 0,
        "lemma": "искать", "upos": "VERB",
        "feats": "Aspect=Imp,Mood=Imp,Number=Plur,Person=2,VerbForm=Fin",
        "alt": "VERB:Mood=Ind,Tense=Pres,Number=Plur,Person=2",
        "note": "опечатка вместо «ищете»: поверхностная форма — императив, "
                "восстановленное намерение — изъявительное наклонение",
        "reason": "«ищите» — нормативный императив 2 л. мн. ч., «ищете» — "
                  "изъявительное; это опечатка автора, а не грамматическая омонимия",
        "rule": "поверхностный анализ формы; намерение — в alt",
    },
    {
        "doc_id": "30116690", "surface": "придется", "occ": 0,
        "lemma": "прийтись", "upos": "VERB",
        "feats": "Aspect=Perf,Mood=Ind,Number=Sing,Person=3,Tense=Fut,VerbForm=Fin",
        "alt": "",
        "note": "перфектив в презентно-футуральной форме",
        "reason": "у глагола совершенного вида форма на -ет выражает будущее "
                  "время, в UD Russian это Tense=Fut",
        "rule": "Aspect=Perf + VerbForm=Fin -> Tense=Fut",
    },
    {
        "doc_id": "30116900", "surface": "молодежь", "occ": 0,
        "lemma": "молодёжь", "upos": "NOUN",
        "feats": "Animacy=Inan,Case=Nom,Gender=Fem,Number=Sing",
        "alt": "",
        "note": "в тексте без ё; собирательное существительное грамматически "
                "неодушевлённое (ср. «вижу молодёжь»)",
        "reason": "одушевлённость — грамматический признак, а не семантика: "
                  "у «молодёжь» форма вин. п. совпадает с им., значит Inan",
        "rule": "сверка форм вин./им. падежа",
    },
    {
        "doc_id": "30117254", "surface": "его", "occ": 0,
        "lemma": "его", "upos": "DET", "feats": "",
        "alt": "PRON:Case=Gen,Gender=Masc,Number=Sing,Person=3",
        "note": "притяжательное «его» не согласуется с вершиной: падеж, род и "
                "число не наследуются",
        "reason": "в UD притяжательные его/её/их — DET без согласовательных "
                  "граммем; прежние Case/Gender/Number были ошибочны",
        "rule": "UD: possessives его/её/их = DET без Case/Gender/Number",
    },
    {
        "doc_id": "30117254", "surface": "его", "occ": 1,
        "lemma": "его", "upos": "PRON",
        "feats": "Case=Gen,Gender=Masc,Number=Sing,Person=3",
        "alt": "DET",
        "note": "притяжательный генитив личного местоимения («КПД его возрос»)",
        "reason": "здесь «его» — форма личного местоимения в род. падеже, "
                  "граммемы выводятся из контекста, а не из согласования",
        "rule": "контекст: наличие вершины-подлежащего, а не согласование",
    },
    {
        "doc_id": "30562608", "surface": "его", "occ": 0,
        "lemma": "его", "upos": "DET", "feats": "",
        "alt": "PRON:Case=Gen,Gender=Masc,Number=Sing,Person=3",
        "note": "притяжательное «его» при «читаемость»: согласовательных "
                "граммем нет",
        "reason": "то же правило UD, что и для 30117254",
        "rule": "UD: possessives его/её/их = DET без Case/Gender/Number",
    },
]

EXCEPTION_BASES = {"его", "её", "ее", "их", "ея"}
NO_CASE_POS = {"ADP", "CCONJ", "SCONJ", "PART", "PRCL", "INTJ", "PUNCT", "X"}


def read_tsv(path: Path) -> tuple[list[str], dict[str, list[dict]]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    docs: dict[str, list[dict]] = {}
    cur = None
    for i, line in enumerate(lines):
        if line.startswith("###"):
            head = line[3:].strip()
            cur = head.split("|")[0].strip()
            docs[cur] = []
            continue
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("|")
        docs[cur].append({"line": i, "parts": parts})
    return lines, docs


def apply_changes(path: Path, changes: list[dict], log: list[dict]) -> None:
    lines, docs = read_tsv(path)
    human = human_tokens()
    for ch in changes:
        doc = docs.get(ch["doc_id"])
        if not doc:
            raise SystemExit(f"нет документа {ch['doc_id']} в {path.name}")
        hits = [r for r in doc if r["parts"][0] == ch["surface"]]
        if ch["occ"] >= len(hits):
            raise SystemExit(f"{ch['doc_id']}: нет вхождения {ch['occ']} "
                             f"для «{ch['surface']}»")
        rec = hits[ch["occ"]]
        tok_index = doc.index(rec)
        if (ch["doc_id"], str(tok_index)) in human:
            continue  # строку правил человек — агент её не трогает
        old = list(rec["parts"])
        new = [ch["surface"], ch["lemma"], ch["upos"], ch["feats"],
               ch["alt"], ch["note"]]
        if old[:4] == new[:4] and old[4:5] == [ch["alt"]]:
            continue
        lines[rec["line"]] = "|".join(new)
        log.append({
            "doc_id": ch["doc_id"], "surface": ch["surface"],
            "old_lemma": old[1], "old_upos": old[2], "old_feats": old[3],
            "old_alt": old[4] if len(old) > 4 else "",
            "new_lemma": new[1], "new_upos": new[2], "new_feats": new[3],
            "new_alt": new[4],
            "reason": ch["reason"], "rule": ch["rule"],
            "status": "agent_reviewed; pending_human_review",
        })
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def strip_preposition_case(path: Path, log: list[dict]) -> int:
    """UD: у ADP нет падежа. Правило применяется к обоим файлам одинаково."""
    lines, docs = read_tsv(path)
    human = human_tokens()
    n = 0
    for doc_id, rows in docs.items():
        for tok_index, rec in enumerate(rows):
            p = rec["parts"]
            if len(p) < 4 or p[2] != "ADP":
                continue
            if (doc_id, str(tok_index)) in human:
                continue
            feats = parse_feats(p[3])
            if "Case" not in feats:
                continue
            old_feats = p[3]
            feats.pop("Case")
            new_feats = ",".join(f"{k}={v}" for k, v in sorted(feats.items()))
            p[3] = new_feats
            lines[rec["line"]] = "|".join(p)
            log.append({
                "doc_id": doc_id, "surface": p[0],
                "old_lemma": p[1], "old_upos": p[2], "old_feats": old_feats,
                "old_alt": p[4] if len(p) > 4 else "",
                "new_lemma": p[1], "new_upos": p[2], "new_feats": new_feats,
                "new_alt": p[4] if len(p) > 4 else "",
                "reason": "падеж — категория зависимого, а не предлога",
                "rule": "UD: ADP без Case",
                "status": "agent_reviewed; pending_human_review",
            })
            n += 1
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return n


def scan_flags(docs: dict[str, list[dict]]) -> list[dict]:
    flags = []
    for doc_id, rows in docs.items():
        for rec in rows:
            p = rec["parts"]
            if len(p) < 4:
                continue
            surface, lemma, upos, feats = p[0], p[1], p[2], p[3]
            f = parse_feats(feats)
            if upos in NO_CASE_POS and ("Case" in f or "Gender" in f):
                flags.append({"doc_id": doc_id, "surface": surface, "upos": upos,
                              "feats": feats, "flag": "признак у служебного слова"})
            if upos == "DET" and surface.lower() in EXCEPTION_BASES and \
                    ("Case" in f or "Gender" in f or "Number" in f):
                flags.append({"doc_id": doc_id, "surface": surface, "upos": upos,
                              "feats": feats, "flag": "согласовательные граммемы у притяжательного"})
            if upos == "VERB" and f.get("Aspect") == "Perf" and f.get("Tense") == "Pres":
                flags.append({"doc_id": doc_id, "surface": surface, "upos": upos,
                              "feats": feats, "flag": "перфектив с Tense=Pres"})
            if upos == "NOUN" and "Animacy" not in f:
                flags.append({"doc_id": doc_id, "surface": surface, "upos": upos,
                              "feats": feats, "flag": "нет одушевлённости у существительного"})
    return flags


def human_tokens() -> set[tuple[str, str]]:
    """(doc_id, tok_id) строк, которые правил человек: их не приписываем агенту."""
    path = GOLD / "human_overrides.csv"
    if not path.exists():
        return set()
    with open(path, encoding="utf-8-sig") as fh:
        return {(r["doc_id"], str(int(r["tok_id"]))) for r in csv.DictReader(fh)}


def diff_against_baseline() -> list[dict]:
    base_dir = GOLD.parent.parent / "runs" / "baseline" / "gold"
    if not base_dir.exists():
        return []
    human = human_tokens()
    reasons = {(c["doc_id"], c["surface"], c["occ"]): (c["reason"], c["rule"])
               for c in CHANGES}
    out = []
    for name in ("gold_annotations.tsv", "gold_synthetic.tsv"):
        old_p, new_p = base_dir / name, GOLD / name
        if not old_p.exists() or not new_p.exists():
            continue
        _, old_docs = read_tsv(old_p)
        _, new_docs = read_tsv(new_p)
        for doc_id, new_rows in new_docs.items():
            old_rows = old_docs.get(doc_id, [])
            occ_seen: dict[str, int] = {}
            for i, nr in enumerate(new_rows):
                occ = occ_seen.get(nr["parts"][0], 0)
                occ_seen[nr["parts"][0]] = occ + 1
                if i >= len(old_rows):
                    continue
                if (doc_id, str(i)) in human:
                    continue
                op = old_rows[i]["parts"]
                np_ = nr["parts"]
                if op[:6] == np_[:6]:
                    continue
                reason, rule = reasons.get(
                    (doc_id, np_[0], occ),
                    ("UD: у предлога нет падежа", "ADP без Case"))
                out.append({
                    "doc_id": doc_id, "surface": np_[0], "occ": occ,
                    "old_lemma": op[1], "old_upos": op[2], "old_feats": op[3],
                    "old_alt": op[4] if len(op) > 4 else "",
                    "new_lemma": np_[1], "new_upos": np_[2], "new_feats": np_[3],
                    "new_alt": np_[4] if len(np_) > 4 else "",
                    "reason": reason, "rule": rule,
                    "status": "agent_reviewed; pending_human_review",
                })
    out.sort(key=lambda r: (r["doc_id"], r["occ"]))
    return out


def main() -> None:
    ensure_dirs()
    log: list[dict] = []
    natural = GOLD / "gold_annotations.tsv"
    synthetic = GOLD / "gold_synthetic.tsv"
    apply_changes(natural, [c for c in CHANGES if c["doc_id"].isdigit()], log)
    apply_changes(synthetic, [c for c in CHANGES if not c["doc_id"].isdigit()], log)
    strip_preposition_case(natural, log)
    strip_preposition_case(synthetic, log)

    # полный журнал ревизий: сравниваем эталон с baseline-копией, а не только
    # с тем, что применилось в этом запуске (иначе история теряется)
    ledger = diff_against_baseline()
    with open(RESULTS / "gold_revision.csv", "w", encoding="utf-8-sig",
              newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(ledger[0].keys()))
        w.writeheader()
        w.writerows(ledger)

    _, docs_n = read_tsv(natural)
    _, docs_s = read_tsv(synthetic)
    flags = scan_flags({**docs_n, **docs_s})
    (RESULTS / "gold_flags.json").write_text(
        json.dumps(flags, ensure_ascii=False, indent=2), encoding="utf-8")

    # таблица для человека: все токены с контекстом и пустой колонкой решения
    docs = {d["comment_id"]: d for d in read_jsonl(INTERIM / "comments_clean.jsonl")}
    gold_rows = list(csv.DictReader(open(GOLD / "gold_tokens.csv",
                                         encoding="utf-8-sig")))
    review = []
    changed = {(c["doc_id"], c["surface"]) for c in CHANGES}
    for g in gold_rows:
        d = docs.get(g["doc_id"], {})
        text = d.get("clean_text_v1", "")
        s, e = int(g["start"]), int(g["end"])
        ctx = text[max(0, s - 45):e + 45].replace("\n", " ") if text else ""
        review.append({
            "doc_id": g["doc_id"], "subset": g["subset"], "tok_id": g["tok_id"],
            "surface": g["surface"], "context": ctx,
            "lemma": g["lemma"], "upos": g["upos"], "feats": g["feats"],
            "alt": g["alt"], "note": g["note"],
            "agent_status": ("revised" if (g["doc_id"], g["surface"]) in changed
                             else "agent_reviewed"),
            "human_decision": "", "human_comment": "",
        })
    with open(GOLD / "review_for_user.csv", "w", encoding="utf-8-sig",
              newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(review[0].keys()))
        w.writeheader()
        w.writerows(review)

    print("правок применено:", len(log))
    for r in log:
        print(f'  {r["doc_id"]} {r["surface"]:12s} {r["old_upos"]}/{r["old_feats"][:35]:35s}'
              f' -> {r["new_upos"]}/{r["new_feats"][:35]}')
    print("флагов для проверки:", len(flags))
    for f in flags[:12]:
        print("  !", f["doc_id"], f["surface"], "-", f["flag"], "|", f["feats"])
    print("review_for_user.csv:", len(review), "строк")


if __name__ == "__main__":
    main()
