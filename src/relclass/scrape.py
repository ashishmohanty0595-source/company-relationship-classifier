"""Collect candidate relationship sentences from public news / press-release RSS feeds.

Polite by default: respects robots.txt, identifies itself, rate-limits per host,
and only fetches pages listed in the feeds you configure.

Output: one JSON line per (corporate, startup, sentence window) candidate, where both
companies come from a watchlist. These candidates are what the classifier labels.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib import robotparser
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

USER_AGENT = "relclass-research-bot/0.1 (+https://github.com/ashishmohanty0595-source/company-relationship-classifier)"
DELAY_SECONDS = 2.0


class PoliteFetcher:
    def __init__(self, delay: float = DELAY_SECONDS) -> None:
        self.delay = delay
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self._robots: dict[str, robotparser.RobotFileParser] = {}
        self._last_hit: dict[str, float] = {}

    def _allowed(self, url: str) -> bool:
        host = urlparse(url)
        base = f"{host.scheme}://{host.netloc}"
        if base not in self._robots:
            rp = robotparser.RobotFileParser(base + "/robots.txt")
            try:
                rp.read()
            except Exception:
                rp = None  # robots.txt unreachable: be conservative below
            self._robots[base] = rp
        rp = self._robots[base]
        return bool(rp and rp.can_fetch(USER_AGENT, url))

    def get(self, url: str) -> str | None:
        if not self._allowed(url):
            return None
        host = urlparse(url).netloc
        wait = self.delay - (time.time() - self._last_hit.get(host, 0))
        if wait > 0:
            time.sleep(wait)
        self._last_hit[host] = time.time()
        resp = self.session.get(url, timeout=20)
        return resp.text if resp.ok else None


def parse_feed(xml_text: str) -> list[dict]:
    """Minimal RSS 2.0 / Atom parser: returns [{title, link, published}]."""
    root = ET.fromstring(xml_text)
    items = []
    for it in root.iter():
        tag = it.tag.split("}")[-1]
        if tag not in ("item", "entry"):
            continue
        get = lambda name: next((c for c in it if c.tag.split("}")[-1] == name), None)
        link_el = get("link")
        link = (link_el.text or link_el.attrib.get("href", "")) if link_el is not None else ""
        date_el = next((e for e in (get("pubDate"), get("published"), get("updated"))
                        if e is not None), None)
        title_el = get("title")
        items.append({
            "title": (title_el.text or "").strip() if title_el is not None else "",
            "link": link.strip(),
            "published": (date_el.text or "").strip() if date_el is not None else "",
        })
    return items


def article_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()
    paras = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
    return " ".join(p for p in paras if len(p) > 40)


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text) if s.strip()]


def find_candidates(text: str, corporates: list[str], startups: list[str],
                    window: int = 1) -> list[tuple[str, str, str]]:
    """Return (corporate, startup, snippet) where both names appear within
    `window` sentences of each other."""
    sents = sentences(text)
    out = []
    for i in range(len(sents)):
        snippet = " ".join(sents[max(0, i - window): i + window + 1])
        low = snippet.lower()
        for c in corporates:
            if c.lower() not in low:
                continue
            for s in startups:
                if s.lower() in low:
                    out.append((c, s, snippet))
    return list(dict.fromkeys(out))  # de-duplicate, keep order


def run(feeds: list[str], corporates: list[str], startups: list[str], out_path: Path) -> int:
    fetcher = PoliteFetcher()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out_path.open("a") as fh:
        for feed in feeds:
            xml_text = fetcher.get(feed)
            if not xml_text:
                continue
            for item in parse_feed(xml_text):
                html = fetcher.get(item["link"]) if item["link"] else None
                if not html:
                    continue
                for corp, start, snippet in find_candidates(article_text(html), corporates, startups):
                    rid = hashlib.sha1(f"{item['link']}|{corp}|{start}|{snippet}".encode()).hexdigest()[:12]
                    fh.write(json.dumps({
                        "id": rid, "corporate": corp, "startup": start, "text": snippet,
                        "source_url": item["link"], "published": item["published"],
                    }) + "\n")
                    n += 1
    return n
