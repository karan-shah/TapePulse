"""Color-coded Discord Webhook notifier with rate-limit handling & channel routing."""

from __future__ import annotations

import logging
import os
import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import requests

from .models import NewsItem, TriagedAlert
from .rules import format_ticker_tag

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


def _summary_repeats_headline(headline: str, summary: str) -> bool:
    """Avoid showing a summary quote if it just repeats the headline."""
    if not summary or not summary.strip():
        return True
    h_norm = re.sub(r"[^a-z0-9]+", "", headline.lower())
    s_norm = re.sub(r"[^a-z0-9]+", "", summary.lower())
    if not s_norm or s_norm == h_norm:
        return True
    return h_norm in s_norm and len(s_norm) <= len(h_norm) + 25


def build_discord_payload(alert: TriagedAlert) -> Dict[str, Any]:
    """Build a crisp, glanceable terminal-style Discord embed card."""
    sent_icon = SENTIMENT_EMOJI.get(alert.sentiment, "🟡")
    cat_icon = CATEGORY_EMOJI.get(alert.category, "🗞️")

    # 1. Top status bar: urgency (if 9-10), sentiment, category, signal score
    header_parts = []
    if alert.is_urgent:
        header_parts.append("🚨 BREAKING")
    header_parts.extend([
        f"{sent_icon} {alert.sentiment}",
        f"{cat_icon} {alert.category}",
        f"★ {alert.importance_score}/10",
    ])
    author_line = "  │  ".join(header_parts)

    # 2. Clean bold clickable headline
    title_prefix = "🚨 " if alert.is_urgent else ""
    title = f"{title_prefix}{alert.headline_short}"[:250]

    # 3. Scannable body: Tickers -> Key takeaway (if distinct) -> Impact -> Compact metadata
    if alert.tickers:
        tickers_line = "🎯 " + "  ".join(f"`{format_ticker_tag(t)}`" for t in alert.tickers[:6])
    else:
        tickers_line = "🌐 `Broad Market`"

    body_blocks = [tickers_line]

    if not _summary_repeats_headline(alert.headline_short, alert.bullet_summary):
        body_blocks.append(f"> {alert.bullet_summary.strip()}")

    if alert.market_impact and alert.market_impact.strip():
        body_blocks.append(f"⚡ **Impact:** {alert.market_impact.strip()}")

    unix_ts = alert.news_item.published_unix()
    source_label = alert.news_item.source[:50]
    link_label = "Quote ↗" if alert.news_item.is_mover_event else "Read ↗"
    meta_line = f"📰 {source_label}  •  🕒 <t:{unix_ts}:R>  •  [{link_label}]({alert.news_item.url})"
    body_blocks.append(meta_line)

    description = "\n\n".join(body_blocks)

    embed: Dict[str, Any] = {
        "author": {"name": author_line},
        "title": title,
        "url": alert.news_item.url,
        "description": description[:4000],
        "color": pick_embed_color(alert),
        "footer": {
            "text": f"Market Wire  •  {alert.scored_by.upper()}",
        },
    }

    return {
        "username": "Market Wire",
        "embeds": [embed],
    }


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
    tickers = " ".join(format_ticker_tag(t) for t in alert.tickers[:6]) if alert.tickers else "Broad Market"
    urgent = "🚨 BREAKING │ " if alert.is_urgent else ""
    lines = [
        "─" * 74,
        f"{urgent}{sent_icon} {alert.sentiment} │ {cat_icon} {alert.category} │ ★ {alert.importance_score}/10 │ #{alert.channel_route}",
        f"{alert.headline_short}",
        f"🎯 {tickers}",
    ]
    if not _summary_repeats_headline(alert.headline_short, alert.bullet_summary):
        lines.append(f"   {alert.bullet_summary}")
    lines.extend([
        f"⚡ Impact: {alert.market_impact}",
        f"📰 {alert.news_item.source} ({alert.scored_by.upper()}) • {alert.news_item.url}",
    ])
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
