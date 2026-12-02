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
    "meta": "META",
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
    "wells fargo": "WFC",
    "citigroup": "C",
    "blackrock": "BLK",
    "charles schwab": "SCHW",
    "robinhood": "HOOD",
    "sofi": "SOFI",
    "berkshire hathaway": "BRK.B",
    "eli lilly": "LLY",
    "novo nordisk": "NVO",
    "unitedhealth": "UNH",
    "pfizer": "PFE",
    "moderna": "MRNA",
    "merck": "MRK",
    "johnson & johnson": "JNJ",
    "abbvie": "ABBV",
    "amgen": "AMGN",
    "exxon": "XOM",
    "exxonmobil": "XOM",
    "chevron": "CVX",
    "conocophillips": "COP",
    "walmart": "WMT",
    "costco": "COST",
    "target corp": "TGT",
    "home depot": "HD",
    "lowe's": "LOW",
    "nike": "NKE",
    "starbucks": "SBUX",
    "mcdonald's": "MCD",
    "coca-cola": "KO",
    "pepsico": "PEP",
    "disney": "DIS",
    "boeing": "BA",
    "lockheed martin": "LMT",
    "rtx": "RTX",
    "raytheon": "RTX",
    "caterpillar": "CAT",
    "deere": "DE",
    "ford": "F",
    "general motors": "GM",
    "rivian": "RIVN",
    "lucid": "LCID",
    "intel": "INTC",
    "qualcomm": "QCOM",
    "arm holdings": "ARM",
    "marvell": "MRVL",
    "applied materials": "AMAT",
    "lam research": "LRCX",
    "asml": "ASML",
    "texas instruments": "TXN",
    "micron": "MU",
    "super micro": "SMCI",
    "taiwan semiconductor": "TSM",
    "tsmc": "TSM",
    "salesforce": "CRM",
    "oracle": "ORCL",
    "adobe": "ADBE",
    "servicenow": "NOW",
    "snowflake": "SNOW",
    "crowdstrike": "CRWD",
    "palo alto networks": "PANW",
    "cisco": "CSCO",
    "ibm": "IBM",
    "dell": "DELL",
    "uber": "UBER",
    "airbnb": "ABNB",
    "doordash": "DASH",
    "shopify": "SHOP",
    "paypal": "PYPL",
    "visa": "V",
    "mastercard": "MA",
    "american express": "AXP",
    "coinbase": "COIN",
    "microstrategy": "MSTR",
    "spotify": "SPOT",
    "roblox": "RBLX",
    "reddit": "RDDT",
    "snapchat": "SNAP",
    "snap inc": "SNAP",
    "applovin": "APP",
    "vertiv": "VRT",
    "fedex": "FDX",
    "united parcel service": "UPS",
    "delta air lines": "DAL",
    "united airlines": "UAL",
    "verizon": "VZ",
    "at&t": "T",
    "t-mobile": "TMUS",
    "comcast": "CMCSA",
    "s&p 500": "SPY",
    "nasdaq 100": "QQQ",
    "dow jones": "DIA",
    "russell 2000": "IWM",
    "vix": "VIX",
    "bitcoin": "BTC",
    "ethereum": "ETH",
}

# Major private market-moving companies (displayed without '$' prefix)
PRIVATE_ENTITIES: Dict[str, str] = {
    "spacex": "SpaceX",
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "stripe": "Stripe",
    "databricks": "Databricks",
    "bytedance": "ByteDance",
    "xai": "xAI",
    "anduril": "Anduril",
}

# Known unambiguous uppercase tickers (3+ chars) we can match directly in headlines/text
KNOWN_EXPLICIT_SYMBOLS: Set[str] = {
    sym for sym in COMPANY_ALIASES.values() if len(sym) >= 3
} - {"ALL", "APP", "ARM", "CAT", "COP", "LOW", "NOW", "SNAP"}

# Non-ticker uppercase acronyms to ignore in parenthesized / explicit matches
NON_TICKER_ACRONYMS: Set[str] = {
    "USD", "EUR", "GBP", "JPY", "CNY", "CEO", "CFO", "COO", "CTO", "IPO", "SEC", "FDA",
    "FED", "DOJ", "FTC", "CPI", "PCE", "PPI", "GDP", "ETF", "ETFS", "AI", "EV", "EVS",
    "US", "USA", "UK", "EU", "UN", "IMF", "ECB", "BOJ", "BOE", "OPEC", "NATO", "FOMC",
    "YOY", "QOQ", "MOM", "EPS", "PE", "PS", "FY", "Q1", "Q2", "Q3", "Q4", "EST", "EDT",
    "PST", "PDT", "UTC", "GMT", "NYSE", "AMEX", "WSJ", "CNBC", "AP", "PR", "TV", "IT",
    "HR", "LLC", "INC", "CORP", "LTD", "GPU", "CPU", "API", "AR", "VR", "XR", "5G",
    "IRA", "GOP", "DEM", "TAX", "LAW", "ACT", "WTI", "OIL", "GAS", "ESG", "IPO", "SPAC",
    "NYSE", "NASDAQ", "CBOE", "BATS",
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
    r"(?:\$([A-Z]{1,5}(?:\.[A-Z])?)\b"
    r"|\b(?:NASDAQ|NYSE|AMEX|NYSE\s*Arca|BATS)\s*:\s*([A-Z]{1,5}(?:\.[A-Z])?)\b"
    r"|\(([A-Z]{2,5}(?:\.[A-Z])?)\))"
)

VIX_BEARISH_RE = re.compile(r"\bvix\b.{0,30}\b(surges?|spikes?|spiking|jumps?|soars?|rises?|climbs?|up\s+\+?\d)", re.I)
VIX_BULLISH_RE = re.compile(r"\bvix\b.{0,30}\b(drops?|dropping|falls?|falling|plunges?|slides?|sliding|sinks?|tumbles?|cools?|eases?|down\s+-?\d)", re.I)


def is_public_ticker(symbol: str) -> bool:
    """True for standard uppercase stock/index ticker symbols (not mixed-case private names like SpaceX)."""
    return bool(re.fullmatch(r"[A-Z]{1,5}(?:\.[A-Z])?", symbol))


def format_ticker_tag(symbol: str) -> str:
    return f"${symbol}" if is_public_ticker(symbol) else symbol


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
    """Extract all mentioned tickers & major private entities from tags, aliases, and watchlist."""
    found: List[str] = []
    seen_lower: Set[str] = set()

    def _add(sym: str) -> None:
        key = sym.lower()
        if sym and key not in seen_lower:
            seen_lower.add(key)
            found.append(sym)

    for t in item.tickers:
        if t:
            _add(t if not is_public_ticker(t.upper()) else t.upper())

    text = f"{item.title} {item.summary}"
    text_lower = text.lower()

    # 1. Explicit $NVDA, NASDAQ: NVDA, or (NVDA)
    for m in EXPLICIT_TICKER_RE.finditer(text):
        sym = (m.group(1) or m.group(2) or m.group(3) or "").upper()
        if sym and sym not in NON_TICKER_ACRONYMS:
            _add(sym)

    # 2. Company name aliases -> US tickers
    for name, sym in COMPANY_ALIASES.items():
        if re.search(rf"\b{re.escape(name)}\b", text_lower):
            _add(sym)

    # 3. Major private market-moving entities (e.g., SpaceX, OpenAI)
    for name, display in PRIVATE_ENTITIES.items():
        if re.search(rf"\b{re.escape(name)}\b", text_lower):
            _add(display)

    # 4. Exact uppercase ticker mentions from user's watchlist & known unambiguous tickers
    for wt in watchlist:
        clean = wt.upper().lstrip("^")
        if len(clean) >= 2 and re.search(rf"\b{re.escape(clean)}\b", text):
            _add(clean)

    for sym in KNOWN_EXPLICIT_SYMBOLS:
        if re.search(rf"\b{re.escape(sym)}\b", text):
            _add(sym)

    # Put watchlist tickers first, then other public tickers, then private entities
    watchlist_set = {w.upper().lstrip("^") for w in watchlist}
    ordered = sorted(
        found,
        key=lambda s: (
            0 if s.upper() in watchlist_set else (1 if is_public_ticker(s) else 2),
            s.upper(),
        ),
    )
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
    # VIX is an inverse fear gauge: VIX falling = bullish for equities, VIX spiking = bearish
    if VIX_BULLISH_RE.search(text):
        return "BULLISH"
    if VIX_BEARISH_RE.search(text):
        return "BEARISH"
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
        is_up = "+" in item.title
        is_vix = any(t.upper().lstrip("^") == "VIX" for t in item.tickers) or item.title.upper().startswith("VIX ")
        if is_vix:
            # Inverse indicator: VIX falling is bullish for stocks; VIX spiking is bearish
            sentiment = "BEARISH" if is_up else "BULLISH"
            impact = (
                "Volatility & fear surging — risk-off / bearish pressure on US equities ($SPY, $QQQ)."
                if is_up
                else "Volatility cooling sharply — risk-on / bullish tailwind for US equities ($SPY, $QQQ)."
            )
        else:
            sentiment = "BULLISH" if is_up else "BEARISH"
            impact = (
                "Sharp upside momentum — check news catalysts & volume."
                if is_up
                else "Sharp downside pressure — check news catalysts & volume."
            )
        category = "MOVER"
        scored_by = "mover"
    else:
        sentiment = infer_sentiment(text)
        category = item.feed_category
        if item.is_watchlist_hit:
            tags = ", ".join(format_ticker_tag(t) for t in item.tickers[:5])
            impact = f"Direct watchlist catalyst ({tags})."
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
