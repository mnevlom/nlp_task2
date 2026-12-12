"""Шаг 2. Отбор корпуса, случайная выборка и разбиение dev/holdout.

Все решения детерминированы (seed=42) и фиксируются ДО анализа качества
моделей: правила не подбираются под ошибки анализатора.
"""
from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.common import (GOLD, PROCESSED, RAW, ensure_dirs, load_config,
                            read_jsonl, write_jsonl)
else:
    from .common import (GOLD, PROCESSED, RAW, ensure_dirs, load_config,
                         read_jsonl, write_jsonl)

CYR = re.compile(r"[а-яёА-ЯЁ]")
LAT = re.compile(r"[A-Za-z]")

# 4 из 6 проверенных публикаций: одна про агентную разработку (единственная
# тематическая в выборке кандидатов) и три с наибольшим объёмом обсуждения
# вайб-кодинга. Остальные две исключены из основного корпуса, но сохранены
# в кэше как проверенные кандидаты.
SELECTED = ["avito_1060190", "vibe_1047830", "vibe_1098676", "vibe_1057200"]

EVIDENCE_TYPE = {
    "avito_1060190": "отраслевая статья компании + обсуждение процесса",
    "vibe_1047830": "дискуссионный пост-провокация, много длинных веток",
    "vibe_1098676": "прогностическая статья, обсуждение практики",
    "vibe_1057200": "личный опыт, ветки короче",
}


def is_deleted(text: str) -> bool:
    t = text.strip().lower()
    return t in {"комментарий удалён", "комментарий недоступен", ""} or \
        t.startswith("комментарий удалён") or t.startswith("комментарий недоступен")


def main() -> None:
    ensure_dirs()
    cfg = load_config()
    sel_cfg = cfg["selection"]
    seed = cfg["seed"]
    rows = read_jsonl(RAW / "corpus_raw.jsonl")

    log: list[dict] = []
    kept: list[dict] = []

    seen_texts: dict[str, str] = {}
    for row in rows:
        cid = row["comment_id"]
        if row["article_id"] not in SELECTED:
            log.append({"comment_id": cid, "reason": "article_not_selected"})
            continue
        text = row["raw_text"].strip()
        if not text:
            log.append({"comment_id": cid, "reason": "empty_or_deleted_body"})
            continue
        if is_deleted(text):
            log.append({"comment_id": cid, "reason": "deleted_marker"})
            continue
        n_cyr = len(CYR.findall(text))
        n_lat = len(LAT.findall(text))
        if n_cyr == 0:
            log.append({"comment_id": cid,
                        "reason": f"no_cyrillic (latin_letters={n_lat})"})
            continue
        if n_cyr < 0.4 * (n_cyr + n_lat):
            log.append({"comment_id": cid,
                        "reason": f"mostly_latin (cyr={n_cyr}, lat={n_lat})"})
            continue
        key = re.sub(r"\s+", " ", text.lower())
        if len(key) > 30 and key in seen_texts:
            log.append({"comment_id": cid,
                        "reason": f"exact_duplicate_of_{seen_texts[key]}"})
            continue
        seen_texts[key] = cid
        kept.append(row)

    by_article: dict[str, list[dict]] = defaultdict(list)
    for row in kept:
        by_article[row["article_id"]].append(row)

    # целые ветки размером 2..12 сообщений (небольшие, как требует задание)
    threads: dict[str, dict[str, list[dict]]] = {}
    for aid, rs in by_article.items():
        th: dict[str, list[dict]] = defaultdict(list)
        for r in rs:
            th[r["thread_id"]].append(r)
        threads[aid] = dict(th)

    excluded_threads = []
    for aid, th in threads.items():
        for tid, msgs in list(th.items()):
            ids = {m["comment_id"] for m in msgs}
            complete = all(m["parent_id"] is None or m["parent_id"] in ids
                           for m in msgs)
            if len(msgs) < sel_cfg["min_thread_messages"]:
                excluded_threads.append({"thread_id": tid, "article_id": aid,
                                         "reason": "single_message_thread"})
                del th[tid]
            elif len(msgs) > 12:
                excluded_threads.append({"thread_id": tid, "article_id": aid,
                                         "reason": f"too_large_thread({len(msgs)})"})
                del th[tid]
            elif not complete:
                excluded_threads.append({"thread_id": tid, "article_id": aid,
                                         "reason": "incomplete_thread"})
                del th[tid]

    # ---- замороженный состав корпуса -----------------------------------
    # Состав 99 комментариев зафиксирован до исправлений (selection_frozen.json).
    # Пересборка текста не должна менять выборку, поэтому при наличии файла
    # берём те же ветки, а не пересчитываем круговой обход заново.
    frozen_path = PROCESSED / "selection_frozen.json"
    if frozen_path.exists():
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        chosen = {aid: list(tids) for aid, tids in frozen["chosen_threads"].items()}
        threads_all: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
        for r in rows:
            threads_all[r["article_id"]][r["thread_id"]].append(r)
        counts = Counter()
        selected_ids = set()
        dropped = []
        for aid, tids in chosen.items():
            pool = threads_all.get(aid, {})
            for tid in tids:
                if tid not in pool:
                    dropped.append({"article_id": aid, "thread_id": tid,
                                    "reason": "thread_missing_after_reparse"})
                    continue
                for m in pool[tid]:
                    selected_ids.add(m["comment_id"])
                counts[aid] += len(pool[tid])
        # membership в замороженном составе приоритетнее фильтров: комментарий,
        # состоявший только из чужой цитаты, остаётся в корпусе с пустым
        # авторским текстом и явной пометкой (иначе меняется состав выборки).
        all_by_id = {r["comment_id"]: r for r in rows}
        corpus = []
        for cid in selected_ids:
            rec = all_by_id[cid]
            if not rec["raw_text"].strip():
                rec["text_status"] = "empty_author_text_after_quote_strip"
            corpus.append(rec)
        corpus.sort(key=lambda r: (r["article_id"], int(r["thread_id"]),
                                   int(r["comment_id"])))
        for r in corpus:
            r["subset"] = "main"
            r["selection_reason"] = (f"frozen thread {r['thread_id']} "
                                     f"(seed={seed}, состав зафиксирован до ревизии)")
            r["author_login"] = None
        write_jsonl(PROCESSED / "corpus.jsonl", corpus)
        expected = frozen["total"]
        status = "ok" if len(corpus) == expected else "COUNT_CHANGED"
        (PROCESSED / "selection_log.json").write_text(json.dumps({
            "mode": "frozen",
            "seed": seed,
            "frozen_source": "data/processed/selection_frozen.json",
            "selected_articles": SELECTED,
            "article_evidence": EVIDENCE_TYPE,
            "excluded_comments": log,
            "excluded_threads": excluded_threads,
            "chosen_threads": chosen,
            "counts_per_article": dict(counts),
            "total": len(corpus),
            "expected_total": expected,
            "status": status,
            "dropped_threads": dropped,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"корпус (frozen): {len(corpus)} из {expected} [{status}]")
        print(dict(counts))
        if dropped:
            print("потеряно веток:", dropped)
        if len(corpus) != expected:
            raise SystemExit("Состав корпуса изменился после пересборки текста — "
                             "нужно разобраться до расчёта метрик")
        return

    rng = random.Random(seed)
    order: dict[str, list[str]] = {}
    for aid in SELECTED:
        tids = sorted(threads.get(aid, {}))
        rng.shuffle(tids)
        order[aid] = tids

    target = sel_cfg["target_comments"]
    max_total = sel_cfg["max_comments"]
    cap = int(target * sel_cfg["max_share_one_article"])
    chosen: dict[str, list[str]] = {aid: [] for aid in SELECTED}
    counts = Counter()
    cursor = {aid: 0 for aid in SELECTED}

    progress = True
    while progress and sum(counts.values()) < target:
        progress = False
        for aid in SELECTED:
            if sum(counts.values()) >= target:
                break
            pool = order[aid]
            while cursor[aid] < len(pool):
                tid = pool[cursor[aid]]
                cursor[aid] += 1
                size = len(threads[aid][tid])
                if counts[aid] + size > cap:
                    continue
                if sum(counts.values()) + size > target:
                    continue
                chosen[aid].append(tid)
                counts[aid] += size
                progress = True
                break

    selected_ids = set()
    for aid, tids in chosen.items():
        for tid in tids:
            for m in threads[aid][tid]:
                selected_ids.add(m["comment_id"])

    corpus = [r for r in kept if r["comment_id"] in selected_ids]
    for r in corpus:
        r["subset"] = "main"
        r["selection_reason"] = (f"thread {r['thread_id']} chosen by shuffled "
                                 f"article round-robin, seed={seed}")
        r["author_login"] = None  # публикуем только псевдонимы
    corpus.sort(key=lambda r: (r["article_id"], int(r["thread_id"]), int(r["comment_id"])))

    write_jsonl(PROCESSED / "corpus.jsonl", corpus)
    (PROCESSED / "selection_log.json").write_text(json.dumps({
        "seed": seed,
        "selected_articles": SELECTED,
        "article_evidence": EVIDENCE_TYPE,
        "excluded_comments": log,
        "excluded_threads": excluded_threads,
        "chosen_threads": {a: t for a, t in chosen.items()},
        "counts_per_article": dict(counts),
        "total": len(corpus),
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    # ----- случайная ручная выборка 12 комментариев -------------------------
    ids_sorted = sorted((r["comment_id"] for r in corpus), key=int)
    sample = random.Random(seed).sample(ids_sorted, sel_cfg["sample_size"])
    sample_rows = [next(r for r in corpus if r["comment_id"] == cid) for cid in sample]

    # dev/holdout: группируем по веткам, чтобы не разрывать ветку между частями
    by_thread: dict[str, list[dict]] = defaultdict(list)
    for r in sample_rows:
        by_thread[r["thread_id"]].append(r)
    thread_order = sorted(by_thread, key=lambda t: (len(by_thread[t]), int(t)))
    dev, holdout = [], []
    for tid in thread_order:
        group = sorted(by_thread[tid], key=lambda r: int(r["comment_id"]))
        if len(dev) + len(group) <= sel_cfg["dev_size"] or not holdout:
            dev.extend(group)
        else:
            holdout.extend(group)
    if len(dev) > sel_cfg["dev_size"]:  # перебор из-за целой ветки
        overflow = dev[sel_cfg["dev_size"]:]
        dev = dev[:sel_cfg["dev_size"]]
        holdout = overflow + holdout

    manifest = {
        "seed": seed,
        "algorithm": "sorted(comment_id, key=int) -> random.Random(42).sample(ids, 12); "
                     "split dev/holdout by whole threads, smallest threads first",
        "sample": [{"comment_id": r["comment_id"], "thread_id": r["thread_id"],
                    "article_id": r["article_id"], "split":
                    "dev" if any(d["comment_id"] == r["comment_id"] for d in dev)
                    else "holdout"} for r in sorted(sample_rows, key=lambda r: int(r["comment_id"]))],
        "dev": sorted(int(r["comment_id"]) for r in dev),
        "holdout": sorted(int(r["comment_id"]) for r in holdout),
    }
    (GOLD / "split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("корпус:", len(corpus), dict(counts))
    print("исключено комментариев:", len(log), "| веток:", len(excluded_threads))
    print("sample:", len(sample_rows), "| dev:", len(dev), "| holdout:", len(holdout))
    print("dev ids:", manifest["dev"])
    print("holdout ids:", manifest["holdout"])
    reasons = Counter(x["reason"].split("(")[0] for x in log)
    print(reasons.most_common())


if __name__ == "__main__":
    main()
