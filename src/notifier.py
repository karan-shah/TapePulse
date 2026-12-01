"""Color-coded Discord Webhook notifier with rate-limit handling & channel routing."""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import requests

from .models import NewsItem, TriagedAlert

logger = logging.getLogger("market_wire.notifier")

COLOR_BULLISH = 0x22C55E   # Green
COLOR_BEARISH = 0xEF4444   # Red
COLOR_MACRO = 0xF59E0B     # Amber
COLOR_WATCHLIST = 0xA855F7 # Purple
COLOR_NEUTRAL = 0x3B82F6   # Blue

SENTIMENT_EMOJI = {
    "BULLISH": "🟢",
    "BEARISH": "🔴",
    "NEUTRAL": "🟡",
}

CATEGORY_EMOJI = {
    "MACRO": "🏛️",
    "EARNINGS": "📊",
    "WATCHLIST": "⭐",
    "M&A": "🤝",
    "REGULATORY": "⚖️",
    "MOVER": "📈",
    "BREAKING": "⚡",
    "MARKETS": "🗞️",
}


def pick_embed_color(alert: TriagedAlert) -> int:
    if alert.sentiment == "BULLISH":
        return COLOR_BULLISH
    if alert.sentiment == "BEARISH":
        return COLOR_BEARISH
    if alert.category == "MACRO":
        return COLOR_MACRO
    if alert.category in ("WATCHLIST", "EARNINGS"):
        return COLOR_WATCHLIST
    return COLOR_NEUTRAL


def build_discord_payload(alert: TriagedAlert) -> Dict[str, Any]:
    """Build a crisp, terminal-style Discord webhook JSON payload."""
    sent_icon = SENTIMENT_EMOJI.get(alert.sentiment, "🟡")
    cat_icon = CATEGORY_EMOJI.get(alert.category, "🗞️")
    urgent_prefix = "🚨 BREAKING: " if alert.is_urgent else ""

    title = f"{urgent_prefix}{alert.headline_short}"[:250]
    author_line = (
        f"{sent_icon} {alert.sentiment}  •  {cat_icon} {alert.category}  •  "
        f"Signal {alert.importance_score}/10"
    )

    description = f"{alert.bullet_summary}\n\n⚡ **Why it matters:** {alert.market_impact}"
    tickers_display = (
        " ".join(f"`${t}`" for t in alert.tickers[:5])
        if alert.tickers
        else "`Broad Market`"
    )

    unix_ts = alert.news_item.published_unix()
    embed: Dict[str, Any] = {
        "author": {"name": author_line},
        "title": title,
        "url": alert.news_item.url,
        "description": description[:4000],
        "color": pick_embed_color(alert),
        "fields": [
            {"name": "Tickers", "value": tickers_display, "inline": True},
            {"name": "Source", "value": alert.news_item.source[:60], "inline": True},
            {"name": "Published", "value": f"<t:{unix_ts}:R>", "inline": True},
        ],
        "footer": {
            "text": f"Market Wire • Triage: {alert.scored_by.upper()}",
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    payload: Dict[str, Any] = {
        "username": "Market Wire",
        "embeds": [embed],
    }
    return payload


def resolve_webhook_url(route: str) -> Optional[str]:
    """Resolve optional route-specific webhook URL, falling back to DISCORD_WEBHOOK_URL."""
    route_env_map = {
        "macro": "DISCORD_WEBHOOK_MACRO",
        "watchlist": "DISCORD_WEBHOOK_WATCHLIST",
        "movers": "DISCORD_WEBHOOK_MOVERS",
    }
    env_name = route_env_map.get(route)
    if env_name:
        specific = os.environ.get(env_name, "").strip()
        if specific:
            return specific
    default_url = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
    return default_url or None


def send_discord_alert(alert: TriagedAlert, max_retries: int = 2) -> bool:
    """Send a single TriagedAlert to Discord with automatic 429 retry handling."""
    webhook_url = resolve_webhook_url(alert.channel_route)
    if not webhook_url or "YOUR_WEBHOOK_ID" in webhook_url:
        logger.error("DISCORD_WEBHOOK_URL is not configured in your environment/.env file.")
        return False

    payload = build_discord_payload(alert)
    for attempt in range(max_retries + 1):
        try:
            resp = requests.post(webhook_url, json=payload, timeout=12)
            if resp.status_code in (200, 204):
                return True
            if resp.status_code == 429:
                retry_after = float(resp.json().get("retry_after", 1.5))
                logger.warning("Discord rate limited; waiting %.2fs...", retry_after)
                time.sleep(min(retry_after, 10.0))
                continue
            logger.error("Discord webhook HTTP %d: %s", resp.status_code, resp.text[:200])
            return False
        except Exception as exc:
            logger.error("Discord webhook request failed (attempt %d): %s", attempt + 1, exc)
            time.sleep(1.0)
    return False


def send_discord_alerts(alerts: List[TriagedAlert]) -> int:
    """Send a batch of alerts with polite pacing. Returns count successfully delivered."""
    sent = 0
    for idx, alert in enumerate(alerts):
        if send_discord_alert(alert):
            sent += 1
        if idx < len(alerts) - 1:
            time.sleep(0.6)
    return sent


def format_terminal_preview(alert: TriagedAlert) -> str:
    """Readable terminal rendering for --dry-run mode."""
    sent_icon = SENTIMENT_EMOJI.get(alert.sentiment, "🟡")
    cat_icon = CATEGORY_EMOJI.get(alert.category, "🗞️")
    tickers = " ".join(f"${t}" for t in alert.tickers) if alert.tickers else "Broad Market"
    urgent = "🚨 BREAKING: " if alert.is_urgent else ""
    lines = [
        "─" * 74,
        f"{sent_icon} {alert.sentiment} | {cat_icon} {alert.category} | Score: {alert.importance_score}/10 | Route: #{alert.channel_route} | via {alert.scored_by}",
        f"{urgent}{alert.headline_short}",
        f"Summary : {alert.bullet_summary}",
        f"Impact  : {alert.market_impact}",
        f"Tickers : {tickers}  |  Source: {alert.news_item.source}",
        f"Link    : {alert.news_item.url}",
    ]
    return "\n".join(lines)


def send_test_alert() -> bool:
    """Send a realistic sample card so the user can verify Discord setup immediately."""
    sample_item = NewsItem(
        item_id="test-alert",
        title="Market Wire Connected — Live US Stock & Macro Alerts Ready",
        url="https://finance.yahoo.com",
        source="Market Wire Setup",
        published_at=datetime.now(timezone.utc),
        summary="Your free personal breaking-news wire is live and delivering color-coded Discord alerts.",
        feed_category="BREAKING",
        tickers=["SPY", "QQQ", "NVDA"],
        rule_score=9,
    )
    sample_alert = TriagedAlert(
        news_item=sample_item,
        importance_score=9,
        category="BREAKING",
        sentiment="BULLISH",
        tickers=["SPY", "QQQ", "NVDA"],
        headline_short="Market Wire Connected — Live US Stock & Macro Alerts Ready",
        bullet_summary=(
            "Your 100% free personal market wire is active. High-signal US macro, earnings, "
            "watchlist catalysts, and unusual intraday movers will land right here."
        ),
        market_impact="Noise filtered out; only 7/10+ catalysts delivered in real time.",
        scored_by="setup-test",
        channel_route="default",
    )
    return send_discord_alert(sample_alert)
