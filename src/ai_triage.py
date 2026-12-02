"""Free-tier AI triage using Google Gemini or Groq with automatic failover to rules."""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional

import requests

from .models import NewsItem, TriagedAlert
from .rules import PRIVATE_ENTITIES, build_rule_alert, determine_channel_route, is_public_ticker

logger = logging.getLogger("market_wire.ai_triage")

SYSTEM_PROMPT = """You are a senior Wall Street breaking-news wire editor (like FinancialJuice / Bloomberg First Word).
Your job is to triage candidate US stock market & macro news stories so the trader ONLY receives genuinely important, market-moving alerts — zero clickbait, zero fluff.

For EACH input item (matched by "idx"), evaluate:
1. importance (integer 1-10):
   - 9-10: Urgent breaking macro/Fed shock, major surprise CPI/jobs data, mega-cap earnings beat/miss, major M&A, trading halt, geopolitical/tariff shock, big watchlist catalyst.
   - 7-8: Solid market-moving earnings/guidance, notable analyst upgrade/downgrade on major names, meaningful regulatory/FDA/DOJ news, important watchlist development.
   - 1-6: Routine market recap, opinion/commentary, minor PR, clickbait, recycled news, personal finance advice. (Be strict! Most generic articles belong in 3-6.)
2. category: one of ["MACRO", "EARNINGS", "WATCHLIST", "M&A", "REGULATORY", "MOVER", "BREAKING", "MARKETS"]
3. sentiment: one of ["BULLISH", "BEARISH", "NEUTRAL"] (for US equities / affected ticker). Remember inverse indicators: VIX dropping or Treasury yields falling is BULLISH for equities; VIX spiking or yields surging is BEARISH.
4. tickers: array of ALL relevant US ticker symbols mentioned or directly impacted (up to 6, uppercase, no $ sign, e.g. ["NVDA", "AMD", "AVGO"]). Map every mentioned public company to its ticker. For major private companies central to a headline (e.g. SpaceX, OpenAI, Anthropic), include their proper name too (e.g. ["TSLA", "SpaceX"]). Empty array only for broad macro with no specific company.
5. headline: crisp, punchy terminal-style headline (max 95 chars, no clickbait, no publisher name).
6. summary: 1 tight, factual sentence (max 160 chars) adding key numbers/context NOT already in the headline. Leave empty "" if the input adds nothing beyond the headline.
7. market_impact: 1 short directional takeaway (max 85 chars) explaining why it matters or which sector/tickers react.

DEDUPLICATION RULE: If two or more input items cover the exact same underlying news event from different outlets, include ONLY the single best/most informative idx in "results" and OMIT the duplicate items.

Return ONLY valid JSON with this exact schema:
{
  "results": [
    {
      "idx": 0,
      "importance": 8,
      "category": "EARNINGS",
      "sentiment": "BULLISH",
      "tickers": ["NVDA"],
      "headline": "...",
      "summary": "...",
      "market_impact": "..."
    }
  ]
}"""


def _extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    """Robustly parse JSON from an LLM response, stripping markdown fences if present."""
    if not raw_text:
        return None
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                return None
    return None


def _build_user_payload(items: List[NewsItem], watchlist: List[str]) -> str:
    compact_items = []
    for idx, item in enumerate(items):
        compact_items.append(
            {
                "idx": idx,
                "source": item.source,
                "title": item.title,
                "summary": item.summary[:320],
                "detected_tickers": item.tickers,
                "watchlist_hit": item.is_watchlist_hit,
                "rule_hint_score": item.rule_score,
            }
        )
    return json.dumps(
        {
            "user_watchlist": watchlist,
            "instruction": "Boost importance by +1 to +2 when a story is a direct catalyst for a ticker in user_watchlist.",
            "items": compact_items,
        },
        ensure_ascii=False,
    )


def _call_gemini(user_payload: str, api_key: str, model: str) -> Optional[Dict[str, Any]]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": user_payload}]}],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }
    resp = requests.post(url, params={"key": api_key}, json=body, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    candidates = data.get("candidates", [])
    if not candidates:
        return None
    parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts)
    return _extract_json_object(text)


def _call_groq(user_payload: str, api_key: str, model: str) -> Optional[Dict[str, Any]]:
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    body = {
        "model": model,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_payload},
        ],
    }
    resp = requests.post(url, headers=headers, json=body, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    choices = data.get("choices", [])
    if not choices:
        return None
    text = choices[0].get("message", {}).get("content", "")
    return _extract_json_object(text)


def _parse_ai_results(
    parsed: Dict[str, Any],
    items: List[NewsItem],
    provider_name: str,
    watchlist: List[str],
) -> List[TriagedAlert]:
    watchlist_set = {w.upper().lstrip("^") for w in watchlist}
    alerts: List[TriagedAlert] = []
    valid_categories = {"MACRO", "EARNINGS", "WATCHLIST", "M&A", "REGULATORY", "MOVER", "BREAKING", "MARKETS"}
    valid_sentiments = {"BULLISH", "BEARISH", "NEUTRAL"}

    results = parsed.get("results", [])
    if not isinstance(results, list):
        return alerts

    for entry in results:
        if not isinstance(entry, dict):
            continue
        idx = entry.get("idx")
        if not isinstance(idx, int) or idx < 0 or idx >= len(items):
            continue

        item = items[idx]
        try:
            score = max(1, min(10, int(entry.get("importance", item.rule_score))))
        except (TypeError, ValueError):
            score = item.rule_score

        category = str(entry.get("category", item.feed_category)).upper().strip()
        if category not in valid_categories:
            category = item.feed_category

        sentiment = str(entry.get("sentiment", "NEUTRAL")).upper().strip()
        if sentiment not in valid_sentiments:
            sentiment = "NEUTRAL"

        raw_tickers = entry.get("tickers", [])
        merged_tickers: List[str] = []
        seen_tickers: set[str] = set()

        def _append_ticker(raw_val: Any) -> None:
            s = str(raw_val).lstrip("$").strip()
            if not s or len(s) > 15:
                return
            lower = s.lower()
            if lower in PRIVATE_ENTITIES:
                normalized = PRIVATE_ENTITIES[lower]
            elif is_public_ticker(s.upper()):
                normalized = s.upper()
            else:
                # Preserve clean proper name for private entities, skip long phrases
                if " " in s or len(s) > 12:
                    return
                normalized = s
            key = normalized.lower()
            if key not in seen_tickers:
                seen_tickers.add(key)
                merged_tickers.append(normalized)

        if isinstance(raw_tickers, list):
            for t in raw_tickers:
                _append_ticker(t)
        # Always merge rule-extracted tickers so multi-company headlines never lose detected entities
        for t in item.tickers:
            _append_ticker(t)

        merged_tickers.sort(
            key=lambda s: 0 if s.upper() in watchlist_set else (1 if is_public_ticker(s) else 2)
        )
        tickers = merged_tickers[:6]

        is_wl = item.is_watchlist_hit or any(t.upper() in watchlist_set for t in tickers)
        headline = str(entry.get("headline") or item.title).strip()[:140]
        raw_summary = entry.get("summary")
        summary = (str(raw_summary).strip() if raw_summary is not None else item.summary.strip())[:320]
        impact = str(entry.get("market_impact") or "Market-moving catalyst.").strip()[:140]
        route = determine_channel_route(category, is_wl, item.is_mover_event)

        alerts.append(
            TriagedAlert(
                news_item=item,
                importance_score=score,
                category=category,
                sentiment=sentiment,
                tickers=tickers,
                headline_short=headline,
                bullet_summary=summary,
                market_impact=impact,
                scored_by=provider_name,
                channel_route=route,
            )
        )
    return alerts


def triage_candidates(
    items: List[NewsItem],
    config: Dict[str, Any],
    force_no_ai: bool = False,
) -> List[TriagedAlert]:
    """Triage candidate NewsItems using Gemini -> Groq -> Rule Engine failover."""
    if not items:
        return []

    watchlist = [t.upper() for t in config.get("watchlist", [])]
    provider_pref = os.environ.get("AI_PROVIDER", "auto").strip().lower()
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    gemini_model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip()
    groq_model = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile").strip()

    if force_no_ai or provider_pref == "none" or (not gemini_key and not groq_key):
        logger.info("Using built-in rule engine for %d candidates.", len(items))
        return [build_rule_alert(item) for item in items]

    payload = _build_user_payload(items, watchlist)
    providers_to_try: List[str] = []
    if provider_pref == "gemini":
        providers_to_try = ["gemini", "groq"]
    elif provider_pref == "groq":
        providers_to_try = ["groq", "gemini"]
    else:
        providers_to_try = ["gemini", "groq"]

    for prov in providers_to_try:
        if prov == "gemini" and gemini_key:
            try:
                logger.info("Triaging %d candidates with Gemini (%s)...", len(items), gemini_model)
                parsed = _call_gemini(payload, gemini_key, gemini_model)
                if parsed:
                    alerts = _parse_ai_results(parsed, items, "gemini", watchlist)
                    if alerts:
                        return alerts
            except Exception as exc:
                logger.warning("Gemini triage failed (%s); falling back.", exc)

        if prov == "groq" and groq_key:
            try:
                logger.info("Triaging %d candidates with Groq (%s)...", len(items), groq_model)
                parsed = _call_groq(payload, groq_key, groq_model)
                if parsed:
                    alerts = _parse_ai_results(parsed, items, "groq", watchlist)
                    if alerts:
                        return alerts
            except Exception as exc:
                logger.warning("Groq triage failed (%s); falling back.", exc)

    logger.info("AI providers unavailable; falling back to rule engine.")
    return [build_rule_alert(item) for item in items]
