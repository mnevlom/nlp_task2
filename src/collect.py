"""Шаг 1. Сбор комментариев Хабра (пилот + основной корпус).

Правила, зафиксированные до запуска:
  * robots.txt читается первым запросом, автоматический сбор останавливается,
    если путь запрещён для нашего User-Agent;
  * одна страница загружается один раз, содержимое кладётся в локальный кэш
    с sha256, повторный запуск работает без сети;
  * между запросами пауза crawl_delay_sec (robots.txt требует 10 c);
  * при 403/429/капче сбор останавливается и причина пишется в журнал.
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.robotparser
from datetime import datetime, timezone
from pathlib import Path

import requests
from bs4 import BeautifulSoup, Tag

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.common import (RAW, ROOT, comment_url, ensure_dirs, load_config,
                            sha256_text, write_jsonl)
    from src.html_text import extract
else:
    from .common import (RAW, ROOT, comment_url, ensure_dirs, load_config,
                         sha256_text, write_jsonl)
    from .html_text import extract

WS = re.compile(r"[ \t\u00a0]+")
NL = re.compile(r"\n{3,}")


# --------------------------------------------------------------------------- #
# сеть
# --------------------------------------------------------------------------- #
class Collector:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.net = cfg["net"]
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": self.net["user_agent"],
            "Accept-Language": "ru-RU,ru;q=0.9,en;q=0.5",
        })
        self.log: list[dict] = []
        self._last_request = 0.0

    def _sleep(self) -> None:
        delta = time.time() - self._last_request
        wait = self.net["crawl_delay_sec"] - delta
        if self._last_request and wait > 0:
            time.sleep(wait)

    def robots(self) -> dict:
        cache = RAW / "robots.txt"
        url = "https://habr.com/robots.txt"
        if cache.exists():
            text = cache.read_text(encoding="utf-8", errors="replace")
            status = "cached"
        elif getattr(self, "offline", False):
            raise RuntimeError(
                f"офлайн-режим: нет {cache}; правила доступа неизвестны, "
                f"сбор остановлен")
        else:
            self._sleep()
            resp = self.session.get(url, timeout=self.net["timeout_sec"])
            self._last_request = time.time()
            status = str(resp.status_code)
            text = resp.text
            cache.write_text(text, encoding="utf-8")
        rp = urllib.robotparser.RobotFileParser()
        rp.parse(text.splitlines())
        ua = self.net["user_agent"]
        allowed = {s["url"]: rp.can_fetch(ua, s["url"]) for s in self.cfg["sources"]}
        entry = {
            "kind": "robots",
            "url": url,
            "status": status,
            "bytes": len(text),
            "sha256": sha256_text(text),
            "crawl_delay": rp.crawl_delay(ua),
            "allowed": allowed,
        }
        self.log.append(entry)
        return entry

    def fetch(self, url: str, article_id: str) -> str:
        cache = RAW / "html" / f"{article_id}.html"
        if getattr(self, "offline", False) and not cache.exists():
            raise RuntimeError(
                f"офлайн-режим: нет кэша {cache}. Нужны файлы data/raw/html/*.html "
                f"или запуск с сетью.")
        if cache.exists():
            self.log.append({"kind": "page", "url": url, "status": "cached",
                             "bytes": cache.stat().st_size,
                             "sha256": sha256_text(cache.read_text(encoding="utf-8"))})
            return cache.read_text(encoding="utf-8")
        self._sleep()
        resp = self.session.get(url, timeout=self.net["timeout_sec"],
                                allow_redirects=True)
        self._last_request = time.time()
        if resp.status_code in (403, 429):
            raise RuntimeError(f"Автоматический сбор остановлен: HTTP {resp.status_code} на {url}")
        if "captcha" in resp.text.lower()[:4000]:
            raise RuntimeError(f"Автоматический сбор остановлен: капча на {url}")
        resp.raise_for_status()
        html = resp.text
        cache.write_text(html, encoding="utf-8")
        self.log.append({"kind": "page", "url": url, "status": str(resp.status_code),
                         "final_url": resp.url, "bytes": len(resp.content),
                         "encoding": resp.encoding, "sha256": sha256_text(html)})
        return html


# --------------------------------------------------------------------------- #
# разбор HTML
# --------------------------------------------------------------------------- #
def _norm(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = WS.sub(" ", text)
    text = NL.sub("\n\n", text)
    return text.strip()


def parse_article(html: str, article_id: str, url: str) -> tuple[dict, list[dict]]:
    soup = BeautifulSoup(html, "lxml")

    title_tag = soup.select_one("h1.tm-title")
    title = title_tag.get_text(strip=True) if title_tag else None
    published = soup.select_one("span.tm-article-datetime-published time[datetime]")
    published_at = published["datetime"] if published else None
    hubs = [a.get_text(strip=True) for a in soup.select("a[href^='/ru/hubs/']")]
    hubs = [h for h in hubs if h != "Хабы"]

    article_base = url.replace("/comments/", "/")
    article = {
        "article_id": article_id,
        "article_title": title,
        "article_url": article_base,
        "published_at": published_at,
        "hubs": sorted(set(hubs)),
        "comments_on_page": 0,
        "missing_text": 0,
        "deleted": 0,
    }

    articles = soup.find_all("article", class_="tm-comment-thread__comment")
    rows: list[dict] = []
    seen: set[str] = set()

    for art in articles:
        cid = (art.get("id") or "").strip()
        if not cid or cid in seen:
            continue
        seen.add(cid)

        # Вложенность на Хабре выражена не вложенными <article>, а вложенными
        # <section class="tm-comment-thread">: ответ лежит в соседнем с родителем
        # <div class="tm-comment-thread__children"> внутри секции родителя.
        # Поэтому родитель = комментарий ближайшей внешней секции.
        own_section = art.find_parent("section", class_="tm-comment-thread")
        parent_sections = (own_section.find_parents("section", class_="tm-comment-thread")
                           if own_section is not None else [])
        parent_id = None
        thread_id = cid
        depth = 0
        if parent_sections:
            parent_art = parent_sections[0].find(
                "article", class_="tm-comment-thread__comment", recursive=False)
            parent_id = parent_art.get("id") if parent_art is not None else None
            root_art = parent_sections[-1].find(
                "article", class_="tm-comment-thread__comment", recursive=False)
            thread_id = root_art.get("id") if root_art is not None else cid
            depth = len(parent_sections)

        user = art.select_one("a.tm-user-info__username")
        body = art.select_one("div.tm-comment__body-content")
        time_tag = art.select_one("time[datetime]")
        score_tag = art.select_one(".tm-votes-lever__score-fallback, .tm-votes-lever__score")
        score_text = score_tag.get_text(" ", strip=True) if score_tag else ""

        if body is None:
            ext = extract("")
            article["missing_text"] += 1
        else:
            ext = extract(str(body))
        own, full, segments = (ext["author_text_exact"],
                               ext["full_text_exact"], ext["segments"])

        if own and own in ("Комментарий удалён", "Комментарий недоступен"):
            article["deleted"] += 1

        rows.append({
            "article_id": article_id,
            "article_title": title,
            "article_url": article["article_url"],
            "comment_id": cid,
            "parent_id": parent_id,
            "thread_id": thread_id,
            "depth": depth,
            "published_at": time_tag["datetime"] if time_tag else None,
            "source_url": comment_url(article_base, cid),
            "author_alias": None,          # псевдоним присваивается отдельно, без профиля
            "author_login": user.get_text(strip=True) if user else None,
            "raw_html": str(body) if body is not None else "",
            "raw_text": own,
            "raw_text_full": full,
            "author_text_exact": own,
            "segment_counts": ext["counts"],
            "has_code_block": ext["has_code_block"],
            "has_inline_code": ext["has_inline_code"],
            "has_media": ext["has_media"],
            "segments": segments,
            "has_quote": any(s["kind"] == "quote" for s in segments),
            "has_code": any(s["kind"] == "code" for s in segments),
            "has_link": any(s["kind"] == "link" for s in segments),
            "score_raw": score_text,
            "is_synthetic": False,
            "subset": "natural",
            "selection_reason": "",
        })

    article["comments_on_page"] = len(rows)
    return article, rows


# --------------------------------------------------------------------------- #
def main() -> None:
    ensure_dirs()
    cfg = load_config()
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    offline = "--from-cache" in sys.argv
    only = args
    col = Collector(cfg)
    col.offline = offline
    robots = col.robots()

    articles: list[dict] = []
    corpus: list[dict] = []
    for src in cfg["sources"]:
        if only and src["id"] not in only:
            continue
        if not robots["allowed"].get(src["url"], False):
            col.log.append({"kind": "skip", "url": src["url"], "reason": "robots.txt"})
            continue
        html = col.fetch(src["url"], src["id"])
        art, rows = parse_article(html, src["id"], src["url"])
        art["topic"] = src["topic"]
        art["source_id"] = src["id"]
        articles.append(art)
        corpus.extend(rows)

    # псевдонимы участников: u1..uN внутри статьи, реальные логины не храним публично
    alias: dict[tuple[str, str], str] = {}
    for row in corpus:
        key = (row["article_id"], row["author_login"] or "")
        if key not in alias:
            alias[key] = f"u{len(alias) + 1}"
        row["author_alias"] = alias[key]

    write_jsonl(RAW / "corpus_raw.jsonl", corpus)
    (RAW / "articles.json").write_text(
        json.dumps(articles, ensure_ascii=False, indent=2), encoding="utf-8")

    log = {
        "mode": "from-cache" if offline else "network",
        "collected_at": (json.loads((RAW / "collection_log.json").read_text(encoding="utf-8"))["collected_at"]
                         if offline and (RAW / "collection_log.json").exists()
                         else datetime.now(timezone.utc).isoformat(timespec="seconds")),
        # дата первой пересборки из кэша: повторные прогоны её не меняют,
        # иначе файл журнала «шумит» в git при каждом запуске
        "reparsed_at": (json.loads((RAW / "collection_log.json").read_text(encoding="utf-8")).get("reparsed_at")
                        if offline and (RAW / "collection_log.json").exists()
                        and json.loads((RAW / "collection_log.json").read_text(encoding="utf-8")).get("reparsed_at")
                        else datetime.now(timezone.utc).isoformat(timespec="seconds")),
        "user_agent": cfg["net"]["user_agent"],
        "crawl_delay_sec": cfg["net"]["crawl_delay_sec"],
        "requests": col.log,
        "articles": len(articles),
        "comments": len(corpus),
    }
    (RAW / "collection_log.json").write_text(
        json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"статей: {len(articles)}, комментариев: {len(corpus)}")
    for art in articles:
        print(f"  {art['source_id']}: {art['comments_on_page']} комм. | "
              f"{art['published_at']} | {art['article_title']}")
    for row in col.log[:2]:
        print(row)


if __name__ == "__main__":
    main()
