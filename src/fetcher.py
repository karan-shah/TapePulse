"""Multi-source free market news & intraday mover fetcher."""

from __future__ import annotations

import email.utils
import html
import logging
import os
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional
from urllib.parse import quote_plus

import requests

from .models import NewsItem
from .storage import StateStore, url_hash

logger = logging.getLogger("market_wire.fetcher")

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml, */*",
}

HTML_TAG_RE = re.compile(r"<[^>]+>")
WHITESPACE_RE = re.compile(r"\s+")


def clean_html(text: Optional[str], max_len: int = 450) -> str:
    if not text:
        return ""
    stripped = HTML_TAG_RE.sub(" ", text)
    unescaped = html.unescape(stripped)
    collapsed = WHITESPACE_RE.sub(" ", unescaped).strip()
    if len(collapsed) > max_len:
        return collapsed[: max_len - 3].rstrip() + "..."
    return collapsed


def parse_datetime(raw: Optional[str]) -> datetime:
    """Parse RFC-2822, ISO-8601, or fallback to current UTC time."""
    now = datetime.now(timezone.utc)
    if not raw:
        return now
    raw = raw.strip()
    # Try RFC 2822 (standard RSS pubDate)
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        if dt is not None:
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
    except Exception:
        pass

    # Try ISO-8601 (Atom updated/published)
    try:
        iso = raw.replace("Z", "+00:00")
        dt = datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return now


def _local_name(tag: str) -> str:
    return tag.split("}", 1)[-1].lower() if "}" in tag else tag.lower()


def _strip_source_suffix(title: str, source: str) -> str:
    """Remove trailing ' - Publisher' or ' | Publisher' suffix added by aggregators like Google News."""
    if not title or not source:
        return title
    for sep in (" - ", " | ", " — "):
        suffix = f"{sep}{source}"
        if title.lower().endswith(suffix.lower()):
            cleaned = title[: -len(suffix)].strip()
            if cleaned:
                return cleaned
    return title


def _is_redundant_summary(title: str, summary: str, source: str) -> bool:
    """Return True if summary merely repeats the headline (common in Google News RSS)."""
    if not summary:
        return True
    norm_title = re.sub(r"[^a-z0-9]+", "", title.lower())
    # Strip trailing source name from summary before comparing
    trimmed = summary
    if source and trimmed.lower().endswith(source.lower()):
        trimmed = trimmed[: -len(source)].strip(" -|—\u00a0")
    norm_summary = re.sub(r"[^a-z0-9]+", "", trimmed.lower())
    if not norm_summary or norm_summary == norm_title:
        return True
    return norm_title in norm_summary and len(norm_summary) <= len(norm_title) + 25


def parse_feed_xml(
    xml_bytes: bytes,
    source_name: str,
    feed_category: str,
    default_tickers: Optional[List[str]] = None,
) -> List[NewsItem]:
    """Parse RSS 2.0 or Atom XML bytes into normalized NewsItem objects."""
    items: List[NewsItem] = []
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        logger.warning("XML parse failed for %s: %s", source_name, exc)
        return items

    root_tag = _local_name(root.tag)

    # Atom feed
    if root_tag == "feed":
        for entry in root:
            if _local_name(entry.tag) != "entry":
                continue
            title = ""
            url = ""
            summary = ""
            pub_raw = ""
            for child in entry:
                cname = _local_name(child.tag)
                if cname == "title" and child.text:
                    title = clean_html(child.text, max_len=240)
                elif cname == "link":
                    href = child.attrib.get("href", "")
                    rel = child.attrib.get("rel", "alternate")
                    if href and (not url or rel == "alternate"):
                        url = href.strip()
                elif cname in ("summary", "content") and child.text and not summary:
                    summary = clean_html(child.text)
                elif cname in ("published", "updated") and child.text and not pub_raw:
                    pub_raw = child.text.strip()
            if title and url:
                items.append(
                    NewsItem(
                        item_id=url_hash(url),
                        title=title,
                        url=url,
                        source=source_name,
                        published_at=parse_datetime(pub_raw),
                        summary=summary,
                        feed_category=feed_category,
                        tickers=list(default_tickers or []),
                    )
                )
        return items

    # RSS 2.0 / RDF feed
    for elem in root.iter():
        if _local_name(elem.tag) != "item":
            continue
        title = ""
        url = ""
        summary = ""
        pub_raw = ""
        actual_source = source_name
        for child in elem:
            cname = _local_name(child.tag)
            if cname == "title" and child.text:
                title = clean_html(child.text, max_len=240)
            elif cname == "link" and child.text:
                url = child.text.strip()
            elif cname in ("description", "encoded") and child.text and not summary:
                summary = clean_html(child.text)
            elif cname in ("pubdate", "date", "published") and child.text and not pub_raw:
                pub_raw = child.text.strip()
            elif cname == "source" and child.text:
                # Google News RSS embeds original publisher inside <source>
                actual_source = child.text.strip()
        if title and url:
            if actual_source != source_name:
                title = _strip_source_suffix(title, actual_source)
            if _is_redundant_summary(title, summary, actual_source):
                summary = ""
            items.append(
                NewsItem(
                    item_id=url_hash(url),
                    title=title,
                    url=url,
                    source=actual_source,
                    published_at=parse_datetime(pub_raw),
                    summary=summary,
                    feed_category=feed_category,
                    tickers=list(default_tickers or []),
                )
            )
    return items


def fetch_single_rss(
    name: str,
    url: str,
    category: str,
    default_tickers: Optional[List[str]] = None,
    timeout: int = 12,
) -> List[NewsItem]:
    try:
        resp = requests.get(url, headers=HTTP_HEADERS, timeout=timeout)
        resp.raise_for_status()
        return parse_feed_xml(resp.content, name, category, default_tickers=default_tickers)
    except Exception as exc:
        logger.warning("Feed fetch error [%s]: %s", name, exc)
        return []


def fetch_finnhub_news(
    api_key: str,
    watchlist: List[str],
    include_general: bool = True,
    include_watchlist: bool = True,
    max_age_hours: int = 4,
) -> List[NewsItem]:
    """Optional free-tier Finnhub news fetcher (60 req/min free)."""
    items: List[NewsItem] = []
    if not api_key:
        return items

    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(hours=max_age_hours)

    if include_general:
        try:
            resp = requests.get(
                "https://finnhub.io/api/v1/news",
                params={"category": "general", "token": api_key},
                timeout=10,
            )
            resp.raise_for_status()
            for row in resp.json()[:30]:
                ts = row.get("datetime", 0)
                dt = datetime.fromtimestamp(ts, tz=timezone.utc) if ts else now
                if dt < cutoff:
                    continue
                headline = clean_html(row.get("headline", ""), max_len=240)
                url = row.get("url", "").strip()
                if headline and url:
                    items.append(
                        NewsItem(
                            item_id=url_hash(url),
                            title=headline,
                            url=url,
                            source=row.get("source") or "Finnhub",
                            published_at=dt,
                            summary=clean_html(row.get("summary", "")),
                            feed_category="BREAKING",
                        )
                    )
        except Exception as exc:
            logger.warning("Finnhub general news error: %s", exc)

    if include_watchlist and watchlist:
        from_date = (now - timedelta(days=1)).strftime("%Y-%m-%d")
        to_date = now.strftime("%Y-%m-%d")
        # Limit to first 12 tickers to stay well inside free-tier rate limits
        for ticker in [t for t in watchlist if not t.startswith("^")][:12]:
            try:
                resp = requests.get(
                    "https://finnhub.io/api/v1/company-news",
                    params={
                        "symbol": ticker,
                        "from": from_date,
                        "to": to_date,
                        "token": api_key,
                    },
                    timeout=10,
                )
                resp.raise_for_status()
                for row in resp.json()[:8]:
                    ts = row.get("datetime", 0)
                    dt = datetime.fromtimestamp(ts, tz=timezone.utc) if ts else now
                    if dt < cutoff:
                        continue
                    headline = clean_html(row.get("headline", ""), max_len=240)
                    url = row.get("url", "").strip()
                    if headline and url:
                        items.append(
                            NewsItem(
                                item_id=url_hash(url),
                                title=headline,
                                url=url,
                                source=row.get("source") or "Finnhub",
                                published_at=dt,
                                summary=clean_html(row.get("summary", "")),
                                feed_category="WATCHLIST",
                                tickers=[ticker.upper()],
                            )
                        )
            except Exception as exc:
                logger.warning("Finnhub company news error [%s]: %s", ticker, exc)

    return items


def fetch_all_news(config: Dict[str, Any]) -> List[NewsItem]:
    """Concurrently fetch all enabled RSS feeds, Yahoo watchlist feeds, and optional Finnhub."""
    tasks = []
    for feed in config.get("feeds", []):
        if feed.get("enabled", True):
            tasks.append((feed["name"], feed["url"], feed.get("category", "MARKETS"), None))

    watchlist: List[str] = [t.upper() for t in config.get("watchlist", [])]
    watchlist_rss_enabled = config.get("watchlist_rss", config.get("yahoo_watchlist_rss", True))
    max_age_hours = int(config.get("max_article_age_hours", 4))
    if watchlist_rss_enabled and watchlist:
        # Group into chunks of 5 tickers via Google News RSS (reliable & avoids Yahoo 429 limits)
        clean_tickers = [t for t in watchlist if not t.startswith("^")]
        for i in range(0, len(clean_tickers), 5):
            chunk = clean_tickers[i : i + 5]
            joined = ",".join(chunk)
            expr = f"({' OR '.join(chunk)}) (stock OR shares OR earnings OR ETF) when:{max_age_hours}h"
            url = f"https://news.google.com/rss/search?q={quote_plus(expr)}&hl=en-US&gl=US&ceid=US:en"
            tasks.append((f"Watchlist News ({joined})", url, "WATCHLIST", None))

    all_items: List[NewsItem] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        future_map = {
            pool.submit(fetch_single_rss, name, url, cat, tickers): name
            for name, url, cat, tickers in tasks
        }
        for future in as_completed(future_map):
            try:
                all_items.extend(future.result())
            except Exception as exc:
                logger.warning("Worker failed for %s: %s", future_map[future], exc)

    # Optional Finnhub
    finnhub_cfg = config.get("finnhub", {})
    finnhub_key = os.environ.get("FINNHUB_API_KEY", "").strip()
    if finnhub_cfg.get("enabled", True) and finnhub_key:
        all_items.extend(
            fetch_finnhub_news(
                api_key=finnhub_key,
                watchlist=watchlist,
                include_general=finnhub_cfg.get("general_news", True),
                include_watchlist=finnhub_cfg.get("watchlist_news", True),
                max_age_hours=config.get("max_article_age_hours", 4),
            )
        )

    # Filter out stale articles
    max_age_hours = config.get("max_article_age_hours", 4)
    cutoff = datetime.now(timezone.utc) - timedelta(hours=max_age_hours)
    fresh_items = [item for item in all_items if item.published_at >= cutoff]

    # Sort newest first
    fresh_items.sort(key=lambda x: x.published_at, reverse=True)
    logger.info("Fetched %d total items (%d fresh within %dh)", len(all_items), len(fresh_items), max_age_hours)
    return fresh_items


def fetch_intraday_movers(
    config: Dict[str, Any],
    store: StateStore,
    dry_run: bool = False,
) -> List[NewsItem]:
    """Detect significant intraday % moves across watchlist & major US indices via yfinance."""
    movers_cfg = config.get("movers", {})
    if not movers_cfg.get("enabled", True):
        return []

    try:
        import yfinance as yf
    except ImportError:
        logger.warning("yfinance not installed; skipping intraday mover scan.")
        return []

    watchlist = [t.upper() for t in config.get("watchlist", [])]
    indices = [t.upper() for t in movers_cfg.get("indices", ["SPY", "QQQ", "DIA", "IWM", "^VIX"])]
    symbols = list(dict.fromkeys(indices + watchlist))

    stock_thresh = float(movers_cfg.get("stock_move_pct_threshold", 4.0))
    index_thresh = float(movers_cfg.get("index_move_pct_threshold", 1.5))
    vix_thresh = float(movers_cfg.get("vix_move_pct_threshold", 8.0))
    cooldown_min = int(movers_cfg.get("cooldown_minutes", 180))

    mover_items: List[NewsItem] = []
    now = datetime.now(timezone.utc)

    for sym in symbols:
        try:
            ticker_obj = yf.Ticker(sym)
            info = ticker_obj.fast_info
            last_price = getattr(info, "last_price", None)
            prev_close = getattr(info, "previous_close", None)
            if not last_price or not prev_close or prev_close <= 0:
                continue

            pct = ((last_price - prev_close) / prev_close) * 100.0
            if sym == "^VIX":
                threshold = vix_thresh
                display_sym = "VIX"
            elif sym in indices:
                threshold = index_thresh
                display_sym = sym
            else:
                threshold = stock_thresh
                display_sym = sym

            if abs(pct) < threshold:
                continue

            if not store.should_alert_mover(display_sym, pct, cooldown_minutes=cooldown_min):
                continue

            sign = "+" if pct > 0 else ""
            if sym == "^VIX":
                arrow = "spiking" if pct > 0 else "dropping"
                title = f"{display_sym} {arrow} {sign}{pct:.2f}% intraday ({last_price:.2f} vs {prev_close:.2f} prev close)"
                summary = (
                    f"Unusual intraday move detected on VIX (fear index): currently at "
                    f"{last_price:.2f} ({sign}{pct:.2f}% from prior close {prev_close:.2f}), "
                    f"crossing your {threshold:.1f}% alert threshold."
                )
            else:
                arrow = "surging" if pct > 0 else "sliding"
                title = f"{display_sym} {arrow} {sign}{pct:.2f}% intraday (${last_price:.2f} vs ${prev_close:.2f} prev close)"
                summary = (
                    f"Unusual intraday move detected on {display_sym}: currently trading at "
                    f"${last_price:.2f} ({sign}{pct:.2f}% from prior close ${prev_close:.2f}), "
                    f"crossing your {threshold:.1f}% alert threshold."
                )
            url = f"https://finance.yahoo.com/quote/{sym}"

            mover_items.append(
                NewsItem(
                    item_id=f"mover-{display_sym}-{int(now.timestamp())}",
                    title=title,
                    url=url,
                    source="Market Wire Movers",
                    published_at=now,
                    summary=summary,
                    feed_category="MOVER",
                    tickers=[display_sym],
                    rule_score=9 if abs(pct) >= threshold * 1.5 else 8,
                    matched_signals=[f"intraday_move:{sign}{pct:.1f}%"],
                    is_watchlist_hit=display_sym in watchlist,
                    is_mover_event=True,
                )
            )
            if not dry_run:
                store.record_mover_alert(display_sym, pct)
        except Exception as exc:
            logger.debug("Mover check failed for %s: %s", sym, exc)

    return mover_items
