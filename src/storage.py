"""SQLite persistence for URL/fuzzy-headline deduplication and mover cooldowns."""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Iterable, List, Optional, Set, Tuple
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "its", "of", "on", "or", "says", "say", "that", "the", "to",
    "was", "were", "will", "with", "after", "amid", "into", "over", "under", "new",
    "report", "reports", "update", "breaking", "news", "stock", "stocks", "shares",
    "market", "markets", "us", "u", "s", "heres", "what", "why", "how",
}

TRACKING_PARAMS_PREFIXES = ("utm_", "fbclid", "gclid", "guccounter", "guce_", "ncid", "yptr", "ref", "mod")


def canonicalize_url(url: str) -> str:
    """Normalize a URL by stripping tracking query parameters and fragments."""
    if not url:
        return ""
    try:
        parsed = urlparse(url.strip())
        clean_query = [
            (k, v)
            for k, v in parse_qsl(parsed.query, keep_blank_values=False)
            if not any(k.lower().startswith(p) for p in TRACKING_PARAMS_PREFIXES)
        ]
        clean_query.sort()
        normalized = parsed._replace(
            scheme=parsed.scheme.lower() or "https",
            netloc=parsed.netloc.lower(),
            path=parsed.path.rstrip("/"),
            query=urlencode(clean_query),
            fragment="",
        )
        return urlunparse(normalized)
    except Exception:
        return url.strip().lower()


def url_hash(url: str) -> str:
    return hashlib.sha256(canonicalize_url(url).encode("utf-8")).hexdigest()[:24]


def tokenize_headline(title: str) -> Set[str]:
    """Extract normalized meaningful tokens from a headline for fuzzy dedup."""
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", title.lower())
    tokens = {tok for tok in cleaned.split() if len(tok) >= 2 and tok not in STOPWORDS}
    return tokens


def jaccard_similarity(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


class StateStore:
    """Lightweight SQLite store for seen articles and intraday mover cooldowns."""

    def __init__(self, db_path: str = "data/state.db") -> None:
        self.db_path = db_path
        parent = os.path.dirname(db_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self._init_schema()
        self._recent_token_cache: Optional[List[Set[str]]] = None

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS seen_news (
                item_hash TEXT PRIMARY KEY,
                url TEXT NOT NULL,
                title TEXT NOT NULL,
                tokens TEXT NOT NULL,
                source TEXT,
                alerted INTEGER DEFAULT 0,
                seen_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_seen_news_seen_at
            ON seen_news (seen_at)
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS mover_cooldowns (
                symbol TEXT PRIMARY KEY,
                last_pct REAL NOT NULL,
                direction TEXT NOT NULL,
                alerted_at TEXT NOT NULL
            )
            """
        )
        self.conn.commit()

    def _load_recent_tokens(self, hours: int = 24) -> List[Set[str]]:
        if self._recent_token_cache is not None:
            return self._recent_token_cache
        cutoff = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
        cur = self.conn.cursor()
        cur.execute("SELECT tokens FROM seen_news WHERE seen_at >= ?", (cutoff,))
        self._recent_token_cache = [
            set(row[0].split(",")) if row[0] else set() for row in cur.fetchall()
        ]
        return self._recent_token_cache

    def is_duplicate(self, url: str, title: str, similarity_threshold: float = 0.60) -> bool:
        """Return True if URL was already seen or headline strongly matches a recent story."""
        h = url_hash(url)
        cur = self.conn.cursor()
        cur.execute("SELECT 1 FROM seen_news WHERE item_hash = ? LIMIT 1", (h,))
        if cur.fetchone():
            return True

        tokens = tokenize_headline(title)
        if len(tokens) >= 3:
            for existing in self._load_recent_tokens(hours=24):
                if jaccard_similarity(tokens, existing) >= similarity_threshold:
                    return True
        return False

    def mark_seen(self, url: str, title: str, source: str, alerted: bool = False) -> None:
        h = url_hash(url)
        tokens = tokenize_headline(title)
        now = datetime.now(timezone.utc).isoformat()
        cur = self.conn.cursor()
        cur.execute(
            """
            INSERT OR REPLACE INTO seen_news (item_hash, url, title, tokens, source, alerted, seen_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (h, canonicalize_url(url), title, ",".join(sorted(tokens)), source, int(alerted), now),
        )
        self.conn.commit()
        if self._recent_token_cache is not None and tokens:
            self._recent_token_cache.append(tokens)

    def should_alert_mover(
        self,
        symbol: str,
        pct_change: float,
        cooldown_minutes: int = 180,
        step_pct: float = 3.0,
    ) -> bool:
        """Allow mover alert if unseen, cooldown expired, flipped direction, or extended >= step_pct."""
        direction = "UP" if pct_change >= 0 else "DOWN"
        cur = self.conn.cursor()
        cur.execute(
            "SELECT last_pct, direction, alerted_at FROM mover_cooldowns WHERE symbol = ?",
            (symbol.upper(),),
        )
        row = cur.fetchone()
        if not row:
            return True

        last_pct, last_dir, alerted_at_str = row
        try:
            alerted_at = datetime.fromisoformat(alerted_at_str)
            if alerted_at.tzinfo is None:
                alerted_at = alerted_at.replace(tzinfo=timezone.utc)
        except ValueError:
            return True

        now = datetime.now(timezone.utc)
        if (now - alerted_at) >= timedelta(minutes=cooldown_minutes):
            return True
        if direction != last_dir:
            return True
        if abs(pct_change) >= abs(last_pct) + step_pct:
            return True
        return False

    def record_mover_alert(self, symbol: str, pct_change: float) -> None:
        direction = "UP" if pct_change >= 0 else "DOWN"
        now = datetime.now(timezone.utc).isoformat()
        cur = self.conn.cursor()
        cur.execute(
            """
            INSERT OR REPLACE INTO mover_cooldowns (symbol, last_pct, direction, alerted_at)
            VALUES (?, ?, ?, ?)
            """,
            (symbol.upper(), round(pct_change, 2), direction, now),
        )
        self.conn.commit()

    def prune_old(self, keep_days: int = 7) -> int:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=keep_days)).isoformat()
        cur = self.conn.cursor()
        cur.execute("DELETE FROM seen_news WHERE seen_at < ?", (cutoff,))
        deleted = cur.rowcount
        self.conn.commit()
        self._recent_token_cache = None
        return deleted

    def close(self) -> None:
        self.conn.close()
