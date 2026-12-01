"""Core data models for Market Wire."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Optional


@dataclass
class NewsItem:
    """A normalized news story or market mover event ingested from any source."""

    item_id: str
    title: str
    url: str
    source: str
    published_at: datetime
    summary: str = ""
    feed_category: str = "MARKETS"
    tickers: List[str] = field(default_factory=list)
    rule_score: int = 0
    matched_signals: List[str] = field(default_factory=list)
    is_watchlist_hit: bool = False
    is_mover_event: bool = False

    def published_unix(self) -> int:
        dt = self.published_at
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp())


@dataclass
class TriagedAlert:
    """A high-signal alert ready to be pushed to Discord."""

    news_item: NewsItem
    importance_score: int  # 1-10
    category: str  # MACRO, EARNINGS, WATCHLIST, M&A, REGULATORY, MOVER, BREAKING, MARKETS
    sentiment: str  # BULLISH, BEARISH, NEUTRAL
    tickers: List[str]
    headline_short: str
    bullet_summary: str
    market_impact: str
    scored_by: str  # "gemini", "groq", "rules", or "mover"
    channel_route: str = "default"  # "default", "macro", "watchlist", "movers"

    @property
    def is_urgent(self) -> bool:
        return self.importance_score >= 9
