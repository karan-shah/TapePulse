#!/usr/bin/env python3
"""Market Wire — Free Personal US Stock Market & Macro News Wire for Discord."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
from zoneinfo import ZoneInfo

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*_args: Any, **_kwargs: Any) -> bool:
        return False

from src.ai_triage import triage_candidates
from src.fetcher import fetch_all_news, fetch_intraday_movers
from src.models import NewsItem, TriagedAlert
from src.notifier import format_terminal_preview, send_discord_alerts, send_test_alert
from src.rules import build_rule_alert, is_noise, score_news_item
from src.storage import StateStore, headlines_match, tokenize_headline

BASE_DIR = Path(__file__).resolve().parent
ET_TZ = ZoneInfo("America/New_York")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("market_wire")


def load_config(config_path: Path) -> Dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def is_us_market_window(now_utc: datetime | None = None) -> bool:
    """True Mon-Fri 04:00-20:00 US/Eastern (pre-market through after-hours)."""
    now = (now_utc or datetime.now(timezone.utc)).astimezone(ET_TZ)
    if now.weekday() >= 5:  # Saturday / Sunday
        return False
    return 4 <= now.hour < 20


def run_cycle(
    config: Dict[str, Any],
    db_path: Path,
    dry_run: bool = False,
    no_ai: bool = False,
    skip_movers: bool = False,
) -> int:
    """Execute one fetch -> dedupe -> filter -> triage -> notify cycle. Returns alerts sent."""
    store = StateStore(str(db_path))
    try:
        min_score = int(config.get("min_importance_score", 7))
        max_alerts = int(config.get("max_alerts_per_run", 8))
        max_ai_candidates = int(config.get("max_ai_candidates_per_run", 18))

        # 1. Fetch fresh RSS / Finnhub news
        raw_items = fetch_all_news(config)

        # 2. Deduplicate (against DB AND within this same poll cycle) & rule pre-score
        unseen_candidates: List[NewsItem] = []
        cycle_seen_tokens = []
        skipped_dupes = 0
        skipped_noise = 0

        for item in raw_items:
            item_tokens = tokenize_headline(item.title)
            if store.is_duplicate(item.url, item.title) or any(
                headlines_match(item_tokens, prev) for prev in cycle_seen_tokens
            ):
                skipped_dupes += 1
                if not dry_run:
                    store.mark_seen(item.url, item.title, item.source, alerted=False)
                continue

            if is_noise(item):
                skipped_noise += 1
                if not dry_run:
                    store.mark_seen(item.url, item.title, item.source, alerted=False)
                continue

            scored = score_news_item(item, config)
            # Only send reasonably relevant items (score >= 5 or watchlist hit) to AI triage
            if scored.rule_score >= 5 or scored.is_watchlist_hit:
                unseen_candidates.append(scored)
                if item_tokens:
                    cycle_seen_tokens.append(item_tokens)
            else:
                if not dry_run:
                    store.mark_seen(item.url, item.title, item.source, alerted=False)

        logger.info(
            "Pipeline: %d fresh -> %d dupes skipped, %d noise dropped, %d candidates for triage",
            len(raw_items),
            skipped_dupes,
            skipped_noise,
            len(unseen_candidates),
        )

        # Prioritize highest rule-score & newest stories for AI batching
        unseen_candidates.sort(
            key=lambda x: (x.is_watchlist_hit, x.rule_score, x.published_at),
            reverse=True,
        )
        batch_for_triage = unseen_candidates[:max_ai_candidates]

        # 3. AI Triage (or rule fallback)
        triaged_news = triage_candidates(batch_for_triage, config, force_no_ai=no_ai)

        # 4. Intraday Movers (watchlist + SPY/QQQ/VIX)
        mover_alerts: List[TriagedAlert] = []
        if not skip_movers:
            mover_items = fetch_intraday_movers(config, store, dry_run=dry_run)
            mover_alerts = [build_rule_alert(m) for m in mover_items]

        # 5. Keep only alerts meeting min_importance_score & deduplicate post-triage
        passing_news = [a for a in triaged_news if a.importance_score >= min_score]
        all_alerts = mover_alerts + passing_news
        all_alerts.sort(
            key=lambda a: (a.importance_score, a.news_item.published_at),
            reverse=True,
        )

        deduped_alerts: List[TriagedAlert] = []
        alert_seen_tokens = []
        for alert in all_alerts:
            if alert.news_item.is_mover_event:
                deduped_alerts.append(alert)
                continue
            combined_tokens = tokenize_headline(alert.headline_short) | tokenize_headline(alert.news_item.title)
            if any(headlines_match(combined_tokens, prev) for prev in alert_seen_tokens):
                continue
            deduped_alerts.append(alert)
            if combined_tokens:
                alert_seen_tokens.append(combined_tokens)

        final_alerts = deduped_alerts[:max_alerts]

        # Mark all triaged news items as seen (including rewritten headlines) so future cycles skip them
        alert_by_item_id = {a.news_item.item_id: a for a in final_alerts}
        if not dry_run:
            for item in batch_for_triage:
                matched_alert = alert_by_item_id.get(item.item_id)
                store.mark_seen(
                    item.url,
                    item.title,
                    item.source,
                    alerted=(matched_alert is not None),
                    extra_title=matched_alert.headline_short if matched_alert else "",
                )

        if not final_alerts:
            logger.info("No alerts crossed importance >= %d this cycle.", min_score)
            return 0

        # 6. Deliver or preview
        if dry_run:
            print(f"\n=== DRY RUN: {len(final_alerts)} High-Signal Alerts (min score {min_score}/10) ===")
            for alert in final_alerts:
                print(format_terminal_preview(alert))
            print("─" * 74)
            return len(final_alerts)

        sent_count = send_discord_alerts(final_alerts)
        logger.info("Delivered %d/%d alerts to Discord.", sent_count, len(final_alerts))

        # Periodic pruning keeps SQLite tiny for GitHub Actions caching
        store.prune_old(keep_days=7)
        return sent_count
    finally:
        store.close()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Market Wire — Free Personal US Stock Market & Macro News Wire for Discord"
    )
    parser.add_argument("--config", default=str(BASE_DIR / "config.json"), help="Path to config.json")
    parser.add_argument("--db", default=str(BASE_DIR / "data" / "state.db"), help="Path to SQLite state DB")
    parser.add_argument("--daemon", action="store_true", help="Run continuously on a smart market-hours schedule")
    parser.add_argument("--once", action="store_true", help="Run a single poll cycle and exit (default)")
    parser.add_argument("--dry-run", action="store_true", help="Preview scored alerts in terminal without sending")
    parser.add_argument("--no-ai", action="store_true", help="Skip Gemini/Groq and use pure rule-based scoring")
    parser.add_argument("--skip-movers", action="store_true", help="Skip yfinance intraday mover check")
    parser.add_argument("--test-discord", action="store_true", help="Send a sample alert card to verify Discord webhook")
    args = parser.parse_args()

    load_dotenv(BASE_DIR / ".env")

    if args.test_discord:
        ok = send_test_alert()
        if ok:
            print("Success! Check your Discord channel for the Market Wire test card.")
            return 0
        print("Failed to send test alert. Verify DISCORD_WEBHOOK_URL in .env.")
        return 1

    config_path = Path(args.config)
    db_path = Path(args.db)
    if not config_path.exists():
        logger.error("Config file not found: %s", config_path)
        return 1

    config = load_config(config_path)

    if args.daemon:
        market_interval = int(config.get("poll_interval_market_seconds", 120))
        offhours_interval = int(config.get("poll_interval_offhours_seconds", 600))
        logger.info(
            "Starting Market Wire daemon (market=%ds, off-hours=%ds). Press Ctrl+C to stop.",
            market_interval,
            offhours_interval,
        )
        try:
            while True:
                try:
                    run_cycle(
                        config=load_config(config_path),  # reload config dynamically if user edits watchlist
                        db_path=db_path,
                        dry_run=args.dry_run,
                        no_ai=args.no_ai,
                        skip_movers=args.skip_movers,
                    )
                except Exception as exc:
                    logger.exception("Poll cycle failed (daemon will retry next interval): %s", exc)
                sleep_sec = market_interval if is_us_market_window() else offhours_interval
                logger.info("Sleeping %ds until next poll...", sleep_sec)
                time.sleep(sleep_sec)
        except KeyboardInterrupt:
            logger.info("Market Wire stopped by user.")
            return 0

    run_cycle(
        config=config,
        db_path=db_path,
        dry_run=args.dry_run,
        no_ai=args.no_ai,
        skip_movers=args.skip_movers,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
