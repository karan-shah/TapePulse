# Market Wire — Free Personal US Stock Market & Macro News Wire for Discord

A 100% free, zero-subscription personal breaking-news wire (inspired by Caktus Jxck / FinancialJuice) that monitors US stock market news, Fed/macro releases, earnings, and unusual intraday movers — filters out clickbait — and delivers crisp, color-coded alert cards straight to **Discord**.

## Why This Costs \$0 Forever
- **News Ingestion:** Free public RSS/Atom feeds (CNBC, Yahoo Finance, MarketWatch, Federal Reserve, Google News Finance, plus per-ticker Yahoo watchlist feeds) + optional Finnhub free tier (60 req/min).
- **Intraday Movers:** Free real-time-ish `% change` scan via `yfinance` for your watchlist + `SPY`, `QQQ`, `DIA`, `IWM`, and `^VIX`.
- **Smart Deduplication:** Local SQLite store (`data/state.db`) eliminates both duplicate URLs (ignoring UTM params) and cross-outlet duplicate headlines via fuzzy Jaccard token matching.
- **Noise Filter + Free AI Triage:**
  1. Built-in rule engine immediately drops clickbait ("3 Stocks to Buy...", Motley Fool listicles, personal finance fluff).
  2. Batches all remaining candidates into **one** free-tier LLM call (**Google Gemini** or **Groq**, with automatic failover to the rule engine if no key is configured or rate-limited) to score importance (`1–10`), classify sentiment (`BULLISH` / `BEARISH` / `NEUTRAL`), and write a crisp terminal-style summary.
- **Delivery:** Free **Discord Webhooks** with rich color-coded embeds (🟢 Bullish, 🔴 Bearish, 🟡 Macro, 🟣 Watchlist) and live relative timestamps.
- **Hosting:** Run locally on your Mac (`--daemon`) **or** 100% free in the cloud via **GitHub Actions** (every 5 minutes during US market hours).

---

## 5-Minute Setup

### 1. Create a Free Discord Webhook (1 minute)
1. Open Discord and create a private personal server (click `+` on the left sidebar → *Create My Own* → *For me and my friends*).
2. Pick a channel (e.g. `#market-wire`) → click the **⚙️ Edit Channel** gear → **Integrations** → **Webhooks** → **New Webhook**.
3. Name it `Market Wire` and click **Copy Webhook URL**.
4. *(Optional)* Create separate channels (`#macro`, `#watchlist`, `#movers`) and copy their webhook URLs too — Market Wire automatically routes alerts to the right channel if those env vars are set.

### 2. Get a Free AI Key (Optional, Recommended — 1 minute)
Pick **either** (or both for automatic failover):
- **Google Gemini Free Tier:** [aistudio.google.com/apikey](https://aistudio.google.com/apikey) → Create API Key → paste into `GEMINI_API_KEY`.
- **Groq Free Tier:** [console.groq.com/keys](https://console.groq.com/keys) → Create API Key → paste into `GROQ_API_KEY`.

> If you leave both blank, Market Wire runs seamlessly using its built-in rule-based market scorer with zero API keys!

### 3. Configure & Test Locally
```bash
cd market-wire
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Edit .env and paste your DISCORD_WEBHOOK_URL (and optional GEMINI_API_KEY / GROQ_API_KEY)
```

Customize your watchlist and thresholds anytime in `config.json`:
```json
{
  "watchlist": ["NVDA", "AAPL", "MSFT", "GOOGL", "AMZN", "META", "TSLA", "AMD", "SPY", "QQQ"],
  "min_importance_score": 7
}
```

Test everything in 2 commands:
```bash
# 1. Verify your Discord webhook receives a color-coded card immediately
python3 main.py --test-discord

# 2. Preview live scored news right in your terminal without sending to Discord
python3 main.py --dry-run
```

---

## Running Continuously (Pick One — Both \$0)

### Option A: Free Cloud Automation via GitHub Actions (Recommended)
No computer needs to stay on!
1. Push the `market-wire/` folder as its own **public** GitHub repository (public repos get unlimited free GitHub Actions minutes; `.env` and `data/` are gitignored and all keys stay encrypted in GitHub Secrets).
2. In your GitHub repo, go to **Settings → Secrets and variables → Actions → New repository secret** and add:
   - `DISCORD_WEBHOOK_URL` *(required)*
   - `GEMINI_API_KEY` *(optional)*
   - `GROQ_API_KEY` *(optional)*
   - `FINNHUB_API_KEY` *(optional)*
   - `DISCORD_WEBHOOK_MACRO`, `DISCORD_WEBHOOK_WATCHLIST`, `DISCORD_WEBHOOK_MOVERS` *(optional)*
3. The included `.github/workflows/market_wire.yml` automatically polls every **5 minutes Mon–Fri** during US pre-market, regular hours, and after-hours (and caches `data/state.db` automatically across runs so you never get duplicate alerts).
4. You can also trigger a manual run anytime from **Actions → Market Wire → Run workflow**.

### Option B: Run Locally on Your Mac (Sub-2-Minute Latency)
```bash
python3 main.py --daemon
```
Daemon mode automatically polls every **2 minutes** during US market/extended hours (Mon–Fri 4 AM–8 PM ET) and every **10 minutes** overnight/weekends, reloading `config.json` dynamically whenever you edit your watchlist.

---

## CLI Flags
| Flag | Description |
| :--- | :--- |
| `--once` | Run a single poll cycle and exit (default) |
| `--daemon` | Run continuously with smart market-hours cadence |
| `--dry-run` | Fetch, dedupe, and score live news — print previews to terminal without posting |
| `--test-discord` | Send a sample color-coded alert card to verify your Discord webhook |
| `--no-ai` | Bypass Gemini/Groq and use the built-in zero-key rule engine |
| `--skip-movers` | Skip the `yfinance` intraday % mover scan |
