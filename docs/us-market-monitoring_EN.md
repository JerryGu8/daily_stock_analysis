# US Daily Report and Hourly Scanner

Both jobs run on GitHub Actions and do not require a local terminal or an always-on computer:

- **US Daily Market Review** runs at 17:30 America/New_York on weekdays. It uses the configured Kimi/OpenAI-compatible API and sends the Chinese report to WeCom.
- **US Hourly Opportunity Scan** runs hourly from 09:45 through 15:45 during the regular US session. It scans the latest iShares OEF equity holdings (an S&P 100 tracker) plus `US_WATCHLIST`.

The hourly scan is deterministic and does not call an LLM for every ticker. Its 0–100 score combines moving-average trend, 5/20-day momentum, distance from the 52-week high, dollar liquidity, and 20-day volatility. Results are research candidates, not valuation conclusions, trade instructions, or return guarantees. Yahoo Finance quotes may be delayed.

## GitHub configuration

Under `Settings → Secrets and variables → Actions`, keep these Secrets:

- `OPENAI_API_KEY`: Kimi API key for the daily report.
- `WECHAT_WEBHOOK_URL`: WeCom group robot webhook for both jobs.

The Kimi endpoint and model are Repository variables:

- `OPENAI_BASE_URL=https://api.moonshot.cn/v1`
- `OPENAI_MODEL=<a Kimi model available to the account>`

Add holdings/watchlist symbols as a Repository variable:

- `US_WATCHLIST=AAPL,MSFT,NVDA,BRK.B`

Optional Repository variables:

| Variable | Default | Purpose |
|---|---:|---|
| `US_SCAN_SCORE_THRESHOLD` | `75` | S&P 100 alert threshold |
| `US_WATCHLIST_SCORE_THRESHOLD` | `65` | Watchlist alert threshold |
| `US_SCAN_MAX_ALERTS` | `5` | Maximum new candidates per run |
| `US_SCAN_MIN_DOLLAR_VOLUME` | `50000000` | Minimum 20-day median daily dollar volume |
| `US_SP100_DOWNLOAD_TIMEOUT` | `20` | Official holdings download timeout in seconds |

## First-run check

1. Run **US Daily Market Review** manually; enable force-run if testing outside a trading day.
2. Run **US Hourly Opportunity Scan** with dry-run enabled. Candidates are printed but not sent.
3. Run it again with dry-run disabled. A message is sent only if at least one new candidate reaches its threshold.

The scanner sends the same ticker at most once per US trading date. It persists this state through GitHub Actions Cache; cache loss can rarely cause a duplicate alert. GitHub schedules can also be delayed under load, and public-repository schedules may be disabled after 60 days without repository activity.

Disable either workflow from its Actions page to roll back without affecting the existing China-market workflow.
