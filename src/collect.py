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
from bs4 import BeautifulSoup, NavigableString, Tag

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.common import (RAW, ROOT, ensure_dirs, load_config, sha256_text,
                            write_jsonl)
else:
    from .common import RAW, ROOT, ensure_dirs, load_config, sha256_text, write_jsonl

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


def extract_segments(body: Tag) -> tuple[str, str, list[dict]]:
    """Возвращает (текст автора, полный текст, типизированные сегменты).

    Цитата родительского комментария (blockquote) принадлежит не автору ответа,
    а интерфейсу Хабра, поэтому она выносится в отдельный сегмент и не входит
    в авторский текст: иначе слова одного человека считались бы дважды.
    """
    segments: list[dict] = []

    def walk(node) -> str:
        out: list[str] = []
        for child in node.children:
            if isinstance(child, NavigableString):
                out.append(str(child))
                continue
            if not isinstance(child, Tag):
                continue
            name = child.name
            if name == "blockquote":
                text = _norm(child.get_text(" "))
                segments.append({"kind": "quote", "text": text})
                out.append("\n\n")
            elif name in ("details",):
                text = _norm(child.get_text("\n"))
                segments.append({"kind": "spoiler", "text": text})
                out.append("\n\n" + text + "\n\n")
            elif name in ("pre", "code"):
                text = child.get_text()
                segments.append({"kind": "code", "text": text})
                out.append("\n" + text + "\n")
            elif name == "img":
                alt = child.get("alt") or ""
                segments.append({"kind": "image", "text": f"[изображение {alt}]".strip()})
                out.append(" [изображение] ")
            elif name == "iframe":
                segments.append({"kind": "embed", "text": "[встроенное видео]"})
                out.append(" [встроенное видео] ")
            elif name == "a":
                text = _norm(child.get_text(" "))
                href = child.get("href", "")
                segments.append({"kind": "link", "text": text, "href": href})
                out.append(text)
            elif name == "br":
                out.append("\n")
            elif name == "p":
                out.append("\n\n" + walk(child) + "\n\n")
            else:
                out.append(walk(child))
        return "".join(out)

    own = _norm(walk(body))
    full = _norm(body.get_text(" "))
    return own, full, segments


def parse_article(html: str, article_id: str, url: str) -> tuple[dict, list[dict]]:
    soup = BeautifulSoup(html, "lxml")

    title_tag = soup.select_one("h1.tm-title")
    title = title_tag.get_text(strip=True) if title_tag else None
    published = soup.select_one("span.tm-article-datetime-published time[datetime]")
    published_at = published["datetime"] if published else None
    hubs = [a.get_text(strip=True) for a in soup.select("a[href^='/ru/hubs/']")]
    hubs = [h for h in hubs if h != "Хабы"]

    article = {
        "article_id": article_id,
        "article_title": title,
        "article_url": url.replace("/comments/", "/"),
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
            own, full, segments = "", "", []
            article["missing_text"] += 1
        else:
            own, full, segments = extract_segments(body)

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
            "source_url": f"https://habr.com/ru/articles/{article_id}/#comment_{cid}",
            "author_alias": None,          # псевдоним присваивается отдельно, без профиля
            "author_login": user.get_text(strip=True) if user else None,
            "raw_html": str(body) if body is not None else "",
            "raw_text": own,
            "raw_text_full": full,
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
    only = sys.argv[1:]
    col = Collector(cfg)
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
        "collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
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
