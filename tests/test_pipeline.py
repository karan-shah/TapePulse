"""Unit tests for Market Wire ingestion, dedup, rule scoring, AI parsing, and Discord formatting."""

from __future__ import annotations

import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from src.ai_triage import _extract_json_object, _parse_ai_results, triage_candidates
from src.fetcher import parse_feed_xml
from src.models import NewsItem
from src.notifier import COLOR_BEARISH, COLOR_BULLISH, build_discord_payload
from src.rules import build_rule_alert, extract_tickers, is_noise, score_news_item
from src.storage import StateStore, canonicalize_url

SAMPLE_RSS = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>CNBC Top News</title>
    <item>
      <title>Nvidia beats earnings estimates and raises guidance on booming AI chip demand</title>
      <link>https://www.cnbc.com/2026/11/30/nvidia-earnings-beat.html?utm_source=rss&amp;utm_medium=feed</link>
      <description>&lt;p&gt;Nvidia ($NVDA) posted strong quarterly EPS and revenue growth.&lt;/p&gt;</description>
      <pubDate>Mon, 30 Nov 2026 21:15:00 GMT</pubDate>
    </item>
  </channel>
</rss>
"""

SAMPLE_ATOM = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>Federal Reserve Press Releases</title>
  <entry>
    <title>Federal Reserve issues FOMC statement cutting interest rates by 25 bps</title>
    <link rel="alternate" href="https://www.federalreserve.gov/newsevents/pressreleases/monetary20261130a.htm"/>
    <summary>The Committee decided to lower the target range for the federal funds rate.</summary>
    <updated>2026-11-30T19:00:00Z</updated>
  </entry>
</feed>
"""


class TestMarketWirePipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.config = {
            "watchlist": ["NVDA", "AAPL", "SPY"],
            "min_importance_score": 7,
            "watchlist_score_boost": 2,
        }

    def test_parse_rss_and_atom(self) -> None:
        rss_items = parse_feed_xml(SAMPLE_RSS, "CNBC", "BREAKING")
        self.assertEqual(len(rss_items), 1)
        self.assertIn("Nvidia beats earnings", rss_items[0].title)
        self.assertNotIn("<p>", rss_items[0].summary)

        atom_items = parse_feed_xml(SAMPLE_ATOM, "Federal Reserve", "MACRO")
        self.assertEqual(len(atom_items), 1)
        self.assertIn("FOMC statement", atom_items[0].title)
        self.assertEqual(atom_items[0].published_at.year, 2026)

    def test_google_news_rss_cleanup(self) -> None:
        gnews_rss = b"""<?xml version="1.0" encoding="UTF-8"?>
        <rss version="2.0">
          <channel>
            <item>
              <title>Nvidia surges after blowout AI chip guidance - Reuters</title>
              <link>https://news.google.com/rss/articles/abc123</link>
              <description>&lt;a href="https://news.google.com/rss/articles/abc123"&gt;Nvidia surges after blowout AI chip guidance&lt;/a&gt;&amp;nbsp;&amp;nbsp;&lt;font color="#6f6f6f"&gt;Reuters&lt;/font&gt;</description>
              <pubDate>Mon, 30 Nov 2026 21:15:00 GMT</pubDate>
              <source url="https://www.reuters.com">Reuters</source>
            </item>
          </channel>
        </rss>
        """
        items = parse_feed_xml(gnews_rss, "Watchlist News (NVDA)", "WATCHLIST")
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].source, "Reuters")
        self.assertEqual(items[0].title, "Nvidia surges after blowout AI chip guidance")
        self.assertEqual(items[0].summary, "")

    def test_url_canonicalization_and_fuzzy_dedup(self) -> None:
        u1 = "https://www.cnbc.com/story?utm_source=twitter&id=42"
        u2 = "https://www.cnbc.com/story?id=42&utm_campaign=breaking"
        self.assertEqual(canonicalize_url(u1), canonicalize_url(u2))

        with tempfile.TemporaryDirectory() as tmp:
            store = StateStore(os.path.join(tmp, "test.db"))
            try:
                store.mark_seen(
                    u1,
                    "Federal Reserve cuts interest rates by 25 basis points in FOMC decision",
                    "CNBC",
                    alerted=True,
                )
                # Exact URL duplicate (different UTM)
                self.assertTrue(store.is_duplicate(u2, "Completely different title"))
                # Cross-outlet fuzzy headline duplicate
                self.assertTrue(
                    store.is_duplicate(
                        "https://www.marketwatch.com/story/fed-rate-cut",
                        "Federal Reserve cuts interest rates by 25 basis points in FOMC move",
                    )
                )
                # Cross-outlet rephrased headline (synonyms + different length)
                store.mark_seen(
                    "https://www.cnbc.com/nvda-q3",
                    "Nvidia beats Q3 earnings estimates and raises Q4 guidance on AI chip demand",
                    "CNBC",
                    alerted=True,
                )
                self.assertTrue(
                    store.is_duplicate(
                        "https://www.reuters.com/nvda-earnings",
                        "Nvidia Q3 earnings beat expectations, lifts Q4 guidance",
                    )
                )
                # Unrelated story should NOT be flagged as duplicate
                self.assertFalse(
                    store.is_duplicate(
                        "https://finance.yahoo.com/news/apple-iphone",
                        "Apple announces new M5 MacBook lineup in Cupertino",
                    )
                )
            finally:
                store.close()

    def test_mover_cooldowns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = StateStore(os.path.join(tmp, "test.db"))
            try:
                self.assertTrue(store.should_alert_mover("NVDA", 4.5))
                store.record_mover_alert("NVDA", 4.5)
                # Same level within cooldown -> suppressed
                self.assertFalse(store.should_alert_mover("NVDA", 5.2, cooldown_minutes=180, step_pct=3.0))
                # Extended move (+3% further) -> allowed
                self.assertTrue(store.should_alert_mover("NVDA", 7.8, cooldown_minutes=180, step_pct=3.0))
                # Reversal direction -> allowed
                self.assertTrue(store.should_alert_mover("NVDA", -4.2, cooldown_minutes=180, step_pct=3.0))
            finally:
                store.close()

    def test_noise_filter_and_scoring(self) -> None:
        fluff = NewsItem(
            item_id="1",
            title="3 AI Stocks to Buy Before You Retire Early — Motley Fool",
            url="https://example.com/fluff",
            source="Motley Fool",
            published_at=datetime.now(timezone.utc),
        )
        self.assertTrue(is_noise(fluff))

        earnings = NewsItem(
            item_id="2",
            title="Nvidia beats estimates and raises guidance on strong AI data center revenue",
            url="https://example.com/nvda",
            source="CNBC",
            published_at=datetime.now(timezone.utc),
            summary="Quarterly EPS topped Wall Street forecasts.",
        )
        self.assertFalse(is_noise(earnings))
        scored = score_news_item(earnings, self.config)
        self.assertIn("NVDA", scored.tickers)
        self.assertTrue(scored.is_watchlist_hit)
        self.assertGreaterEqual(scored.rule_score, 8)

    def test_ai_json_parsing_and_discord_payload(self) -> None:
        raw_llm = """```json
        {
          "results": [
            {
              "idx": 0,
              "importance": 9,
              "category": "EARNINGS",
              "sentiment": "BULLISH",
              "tickers": ["NVDA", "AMD"],
              "headline": "NVDA crushes Q3 earnings & lifts guidance",
              "summary": "Nvidia topped EPS and revenue estimates while raising Q4 outlook.",
              "market_impact": "Bullish catalyst for AI semiconductors and QQQ."
            }
          ]
        }
        ```"""
        parsed = _extract_json_object(raw_llm)
        self.assertIsNotNone(parsed)

        item = NewsItem(
            item_id="nvda-1",
            title="Nvidia beats Q3 earnings",
            url="https://www.cnbc.com/nvda",
            source="CNBC",
            published_at=datetime.now(timezone.utc),
        )
        alerts = _parse_ai_results(parsed, [item], "gemini", ["NVDA"])
        self.assertEqual(len(alerts), 1)
        alert = alerts[0]
        self.assertTrue(alert.is_urgent)
        self.assertEqual(alert.channel_route, "watchlist")

        payload = build_discord_payload(alert)
        embed = payload["embeds"][0]
        self.assertEqual(embed["color"], COLOR_BULLISH)
        self.assertIn("🚨 BREAKING", embed["author"]["name"])
        self.assertTrue(embed["title"].startswith("🚨 "))
        self.assertIn("`$NVDA`", embed["description"])
        self.assertIn("> Nvidia topped EPS", embed["description"])
        self.assertIn("⚡ **Impact:**", embed["description"])
        self.assertIn("📰 CNBC", embed["description"])
        self.assertNotIn("fields", embed)

        # Redundant summary should be omitted from description
        dup_alert = build_rule_alert(
            NewsItem(
                item_id="dup-sum",
                title="Apple unveils M5 chip",
                url="https://example.com/aapl",
                source="CNBC",
                published_at=datetime.now(timezone.utc),
                summary="Apple unveils M5 chip",
                tickers=["AAPL"],
                rule_score=8,
            )
        )
        dup_embed = build_discord_payload(dup_alert)["embeds"][0]
        self.assertNotIn("\n> ", dup_embed["description"])

    def test_fallback_to_rules_without_keys(self) -> None:
        item = NewsItem(
            item_id="bear-1",
            title="Tesla plunges after guidance cut and DOJ investigation",
            url="https://example.com/tsla",
            source="MarketWatch",
            published_at=datetime.now(timezone.utc),
        )
        scored = score_news_item(item, self.config)
        with patch.dict(os.environ, {"GEMINI_API_KEY": "", "GROQ_API_KEY": ""}, clear=False):
            alerts = triage_candidates([scored], self.config)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0].scored_by, "rules")
        self.assertEqual(alerts[0].sentiment, "BEARISH")
        payload = build_discord_payload(alerts[0])
        self.assertEqual(payload["embeds"][0]["color"], COLOR_BEARISH)

    def test_end_to_end_run_cycle_dry_run(self) -> None:
        from main import run_cycle

        mock_items = [
            NewsItem(
                item_id="e2e-1",
                title="Federal Reserve cuts interest rates by 25 bps as CPI inflation cools",
                url="https://www.federalreserve.gov/release-1",
                source="Federal Reserve",
                published_at=datetime.now(timezone.utc),
                summary="FOMC lowers benchmark rate by 25 basis points.",
                feed_category="MACRO",
            ),
            NewsItem(
                item_id="e2e-2",
                title="5 Dividend Stocks to Buy Before You Retire Early",
                url="https://example.com/clickbait",
                source="Motley Fool",
                published_at=datetime.now(timezone.utc),
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "state.db"
            with patch("main.fetch_all_news", return_value=mock_items), patch.dict(
                os.environ, {"GEMINI_API_KEY": "", "GROQ_API_KEY": ""}, clear=False
            ):
                count = run_cycle(
                    config=self.config,
                    db_path=db_path,
                    dry_run=True,
                    no_ai=True,
                    skip_movers=True,
                )
            self.assertEqual(count, 1)

    def test_vix_inverse_sentiment_for_movers_and_news(self) -> None:
        vix_drop = NewsItem(
            item_id="mover-VIX-1",
            title="VIX dropping -12.18% intraday (19.26 vs 21.93 prev close)",
            url="https://finance.yahoo.com/quote/%5EVIX",
            source="Market Wire Movers",
            published_at=datetime.now(timezone.utc),
            summary="Unusual intraday move detected on VIX.",
            feed_category="MOVER",
            tickers=["VIX"],
            rule_score=9,
            is_mover_event=True,
        )
        drop_alert = build_rule_alert(vix_drop)
        self.assertEqual(drop_alert.sentiment, "BULLISH")
        self.assertIn("bullish", drop_alert.market_impact.lower())
        self.assertEqual(build_discord_payload(drop_alert)["embeds"][0]["color"], COLOR_BULLISH)

        vix_spike = NewsItem(
            item_id="mover-VIX-2",
            title="VIX spiking +15.40% intraday (25.30 vs 21.93 prev close)",
            url="https://finance.yahoo.com/quote/%5EVIX",
            source="Market Wire Movers",
            published_at=datetime.now(timezone.utc),
            summary="Unusual intraday move detected on VIX.",
            feed_category="MOVER",
            tickers=["VIX"],
            rule_score=9,
            is_mover_event=True,
        )
        spike_alert = build_rule_alert(vix_spike)
        self.assertEqual(spike_alert.sentiment, "BEARISH")
        self.assertEqual(build_discord_payload(spike_alert)["embeds"][0]["color"], COLOR_BEARISH)

        vix_headline = NewsItem(
            item_id="news-vix-1",
            title="VIX plunges 12% as CPI inflation cools and stocks rally",
            url="https://example.com/vix-drop",
            source="CNBC",
            published_at=datetime.now(timezone.utc),
        )
        self.assertEqual(build_rule_alert(score_news_item(vix_headline, self.config)).sentiment, "BULLISH")

    def test_multi_ticker_and_private_entity_extraction(self) -> None:
        merger_item = NewsItem(
            item_id="tsla-spacex",
            title="Key facts: Tesla–SpaceX Merger Vote Hurdle; $626M Megapack Sales, $2B Stake",
            url="https://example.com/tsla-spacex",
            source="TradingView",
            published_at=datetime.now(timezone.utc),
        )
        scored = score_news_item(merger_item, self.config)
        self.assertIn("TSLA", scored.tickers)
        self.assertIn("SpaceX", scored.tickers)

        payload = build_discord_payload(build_rule_alert(scored))
        desc = payload["embeds"][0]["description"]
        self.assertIn("`$TSLA`", desc)
        self.assertIn("`SpaceX`", desc)
        self.assertNotIn("`$SpaceX`", desc)

        # Multi-public-ticker extraction without false positives on 'target', 'ups', 'strategy'
        chip_item = NewsItem(
            item_id="chips-1",
            title="Nvidia, AMD, and Broadcom (AVGO) surge as Goldman raises price target and ups AI strategy outlook",
            url="https://example.com/chips",
            source="CNBC",
            published_at=datetime.now(timezone.utc),
        )
        chip_tickers = extract_tickers(chip_item, self.config["watchlist"])
        self.assertIn("NVDA", chip_tickers)
        self.assertIn("AMD", chip_tickers)
        self.assertIn("AVGO", chip_tickers)
        self.assertNotIn("TGT", chip_tickers)
        self.assertNotIn("UPS", chip_tickers)
        self.assertNotIn("MSTR", chip_tickers)

    def test_same_cycle_cross_outlet_dedup(self) -> None:
        from main import run_cycle

        now = datetime.now(timezone.utc)
        mock_items = [
            NewsItem(
                item_id="cnbc-nvda",
                title="Nvidia beats Q3 earnings estimates and raises Q4 guidance on AI chip demand",
                url="https://www.cnbc.com/nvda-q3",
                source="CNBC",
                published_at=now,
            ),
            NewsItem(
                item_id="reuters-nvda",
                title="Nvidia Q3 earnings beat expectations and lifts Q4 guidance",
                url="https://www.reuters.com/nvda-q3",
                source="Reuters",
                published_at=now,
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "state.db"
            with patch("main.fetch_all_news", return_value=mock_items), patch.dict(
                os.environ, {"GEMINI_API_KEY": "", "GROQ_API_KEY": ""}, clear=False
            ):
                count = run_cycle(
                    config=self.config,
                    db_path=db_path,
                    dry_run=True,
                    no_ai=True,
                    skip_movers=True,
                )
            self.assertEqual(count, 1)


if __name__ == "__main__":
    unittest.main()
