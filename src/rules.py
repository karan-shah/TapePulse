"""Fast zero-cost noise filter, ticker extractor, and rule-based market scorer."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Set, Tuple

from .models import NewsItem, TriagedAlert

# Common company-name aliases -> US ticker symbols
COMPANY_ALIASES: Dict[str, str] = {
    "nvidia": "NVDA",
    "apple": "AAPL",
    "microsoft": "MSFT",
    "alphabet": "GOOGL",
    "google": "GOOGL",
    "amazon": "AMZN",
    "meta platforms": "META",
    "facebook": "META",
    "tesla": "TSLA",
    "advanced micro devices": "AMD",
    "broadcom": "AVGO",
    "netflix": "NFLX",
    "palantir": "PLTR",
    "jpmorgan": "JPM",
    "jp morgan": "JPM",
    "goldman sachs": "GS",
    "morgan stanley": "MS",
    "bank of america": "BAC",
    "berkshire hathaway": "BRK.B",
    "eli lilly": "LLY",
    "novo nordisk": "NVO",
    "unitedhealth": "UNH",
    "exxon": "XOM",
    "chevron": "CVX",
    "walmart": "WMT",
    "costco": "COST",
    "boeing": "BA",
    "intel": "INTC",
    "qualcomm": "QCOM",
    "salesforce": "CRM",
    "oracle": "ORCL",
    "coinbase": "COIN",
    "micron": "MU",
    "super micro": "SMCI",
    "taiwan semiconductor": "TSM",
    "tsmc": "TSM",
    "s&p 500": "SPY",
    "nasdaq 100": "QQQ",
}

# Patterns that strongly indicate low-signal retail clickbait / personal finance fluff
NOISE_PATTERNS: List[re.Pattern[str]] = [
    re.compile(r"\b\d+\s+(stocks|etfs|dividend stocks|ai stocks)\s+to\s+(buy|watch|avoid|hold|own)\b", re.I),
    re.compile(r"\b(better buy|millionaire[- ]maker|retire early|passive income|retirees?)\b", re.I),
    re.compile(r"\bif you (had )?invested \$?\d+", re.I),
    re.compile(r"\b(best|top)\s+(high[- ]yield|savings account|credit card|mortgage rate|cd rates)\b", re.I),
    re.compile(r"\b(jim cramer|motley fool|zacks|seeking alpha picks|cathie wood buys)\b", re.I),
    re.compile(r"\b(how much you need to retire|social security|401\(k\)|roth ira)\b", re.I),
    re.compile(r"\b(should you buy|is it too late to buy|where will .+ be in \d+ years)\b", re.I),
    re.compile(r"\b(podcast|newsletter|watch live|livestream|replay|quiz)\b", re.I),
    re.compile(r"\b(sponsored|partner content|advertorial)\b", re.I),
]

# Weighted market-moving catalyst patterns: (regex, weight, label, category_hint)
SIGNAL_RULES: List[Tuple[re.Pattern[str], int, str, str]] = [
    # Tier 1: High-impact Macro / Central Bank / Economic Releases
    (re.compile(r"\b(fomc|federal reserve|jerome powell|fed chair|rate cut|rate hike|interest rates?)\b", re.I), 4, "fed_policy", "MACRO"),
    (re.compile(r"\b(cpi|core cpi|pce|ppi|inflation|nonfarm payrolls?|jobs report|unemployment rate|gdp)\b", re.I), 4, "macro_data", "MACRO"),
    (re.compile(r"\b(tariffs?|trade war|sanctions?|export controls?|debt ceiling|government shutdown|recession)\b", re.I), 3, "geopolitical_macro", "MACRO"),
    (re.compile(r"\b(treasury yields?|10-year yield|bond yields?|opec|crude oil surges?|oil plunges?)\b", re.I), 3, "rates_commodities", "MACRO"),

    # Tier 2: Earnings, Guidance & Major Corporate Catalysts
    (re.compile(r"\b(beats? estimates|misses? estimates|tops? estimates|earnings beat|earnings miss|eps|quarterly results|revenue rises|revenue falls)\b", re.I), 4, "earnings", "EARNINGS"),
    (re.compile(r"\b(raises? guidance|cuts? guidance|lowers? guidance|slashes? outlook|boosts? forecast|warns? on)\b", re.I), 4, "guidance", "EARNINGS"),
    (re.compile(r"\b(acquires?|acquisition|buyout|merger|takeover|agrees to buy|spin[- ]?off|ipo)\b", re.I), 4, "m_and_a", "M&A"),
    (re.compile(r"\b(fda approv|fda reject|clinical trial|phase 3|antitrust|doj|ftc|sec charges?|sec probe|investigation|subpoena)\b", re.I), 4, "regulatory", "REGULATORY"),
    (re.compile(r"\b(bankruptcy|chapter 11|default|trading halt|halted|ceo steps down|ceo resigns|ousted|layoffs?|job cuts)\b", re.I), 4, "corporate_shock", "BREAKING"),
    (re.compile(r"\b(stock split|buyback|repurchase|dividend hike|special dividend|partnership|ai chip|data center deal)\b", re.I), 3, "corporate_catalyst", "MARKETS"),

    # Tier 3: Analyst Calls & Sharp Price Action
    (re.compile(r"\b(upgrades? to|downgrades? to|price target raised|price target cut|initiates? with|short seller)\b", re.I), 3, "analyst_call", "MARKETS"),
    (re.compile(r"\b(surges?|soars?|skyrockets?|jumps?|plunges?|tumbles?|crashes?|sinks?|slumps?|rallies?|sell[- ]?off|record high|all[- ]time high)\b", re.I), 2, "price_action", "MOVER"),
]

BULLISH_RE = re.compile(
    r"\b(beats?|tops?|raises? guidance|boosts?|upgrades?|surges?|soars?|jumps?|rallies?|approv\w+|"
    r"record high|all[- ]time high|rate cut|cooling inflation|stronger than expected|buyback|accelerates?)\b",
    re.I,
)
BEARISH_RE = re.compile(
    r"\b(misses?|cuts? guidance|lowers? guidance|slashes?|downgrades?|plunges?|tumbles?|crashes?|sinks?|"
    r"slumps?|sell[- ]?off|reject\w+|antitrust|lawsuit|probe|subpoena|bankruptcy|layoffs?|recession|"
    r"hotter than expected|rate hike|tariffs?|warns?|halted)\b",
    re.I,
)

EXPLICIT_TICKER_RE = re.compile(
    r"(?:\$([A-Z]{1,5})\b|\((?:NASDAQ|NYSE|AMEX|NYSE Arca):\s*([A-Z]{1,5})\))"
)


def is_noise(item: NewsItem) -> bool:
    """Return True if the headline looks like retail clickbait or non-market fluff."""
    if item.is_mover_event:
        return False
    combined = f"{item.title} {item.source}"
    for pat in NOISE_PATTERNS:
        if pat.search(combined):
            return True
    return False


def extract_tickers(item: NewsItem, watchlist: List[str]) -> List[str]:
    """Extract tickers from explicit tags, company aliases, and watchlist word matches."""
    found: Set[str] = {t.upper() for t in item.tickers if t}
    text = f"{item.title} {item.summary}"
    text_lower = text.lower()

    # 1. Explicit $NVDA or (NASDAQ: NVDA)
    for m in EXPLICIT_TICKER_RE.finditer(text):
        sym = m.group(1) or m.group(2)
        if sym and sym not in {"USD", "CEO", "CFO", "IPO", "SEC", "FDA", "FED", "CPI", "GDP", "ETF", "AI"}:
            found.add(sym.upper())

    # 2. Company name aliases
    for name, sym in COMPANY_ALIASES.items():
        if re.search(rf"\b{re.escape(name)}\b", text_lower):
            found.add(sym)

    # 3. Exact uppercase ticker mentions from user's watchlist
    for wt in watchlist:
        clean = wt.upper().lstrip("^")
        if len(clean) >= 2 and re.search(rf"\b{re.escape(clean)}\b", text):
            found.add(clean)

    # Put watchlist tickers first for clean display
    watchlist_set = {w.upper().lstrip("^") for w in watchlist}
    ordered = sorted(found, key=lambda s: (0 if s in watchlist_set else 1, s))
    return ordered[:6]


def score_news_item(item: NewsItem, config: Dict[str, Any]) -> NewsItem:
    """Populate tickers, matched_signals, watchlist flag, and rule_score (1-10)."""
    watchlist = [t.upper().lstrip("^") for t in config.get("watchlist", [])]
    watchlist_set = set(watchlist)
    watchlist_boost = int(config.get("watchlist_score_boost", 2))

    item.tickers = extract_tickers(item, watchlist)
    item.is_watchlist_hit = any(t in watchlist_set for t in item.tickers)

    if item.is_mover_event:
        return item

    # Federal Reserve official press releases are always high-signal macro
    if "federal reserve" in item.source.lower():
        item.rule_score = 9
        item.matched_signals = ["official_fed_release"]
        item.feed_category = "MACRO"
        return item

    text = f"{item.title}. {item.summary}"
    raw_points = 3  # baseline for reputable financial feeds
    signals: List[str] = []
    best_cat = item.feed_category
    best_cat_weight = 0

    for pattern, weight, label, cat_hint in SIGNAL_RULES:
        if pattern.search(text):
            raw_points += weight
            signals.append(label)
            if weight > best_cat_weight:
                best_cat_weight = weight
                best_cat = cat_hint

    if item.is_watchlist_hit:
        raw_points += watchlist_boost
        signals.append("watchlist_hit")

    # Clamp to 1-10
    item.rule_score = max(1, min(10, raw_points))
    item.matched_signals = signals
    if best_cat_weight > 0:
        item.feed_category = best_cat
    elif item.is_watchlist_hit:
        item.feed_category = "WATCHLIST"

    return item


def infer_sentiment(text: str) -> str:
    bull = len(BULLISH_RE.findall(text))
    bear = len(BEARISH_RE.findall(text))
    if bull > bear:
        return "BULLISH"
    if bear > bull:
        return "BEARISH"
    return "NEUTRAL"


def determine_channel_route(category: str, is_watchlist: bool, is_mover: bool) -> str:
    if is_mover or category == "MOVER":
        return "movers"
    if category == "MACRO":
        return "macro"
    if is_watchlist or category == "WATCHLIST":
        return "watchlist"
    return "default"


def build_rule_alert(item: NewsItem) -> TriagedAlert:
    """Convert a rule-scored NewsItem (or mover event) into a TriagedAlert without LLM."""
    text = f"{item.title} {item.summary}"
    if item.is_mover_event:
        sentiment = "BULLISH" if "+" in item.title else "BEARISH"
        category = "MOVER"
        impact = "Intraday volatility spike — check news catalysts & volume."
        scored_by = "mover"
    else:
        sentiment = infer_sentiment(text)
        category = item.feed_category
        if item.is_watchlist_hit:
            impact = f"Direct watchlist catalyst ({', '.join('$' + t for t in item.tickers[:3])})."
        elif category == "MACRO":
            impact = "Broad US equities, yields, and rate expectations."
        elif category == "EARNINGS":
            impact = "Earnings/guidance reaction likely to drive sector sympathy."
        else:
            impact = "Notable market-moving headline."
        scored_by = "rules"

    summary = item.summary.strip() if item.summary else ""
    route = determine_channel_route(category, item.is_watchlist_hit, item.is_mover_event)

    return TriagedAlert(
        news_item=item,
        importance_score=item.rule_score,
        category=category,
        sentiment=sentiment,
        tickers=item.tickers,
        headline_short=item.title,
        bullet_summary=summary,
        market_impact=impact,
        scored_by=scored_by,
        channel_route=route,
    )
