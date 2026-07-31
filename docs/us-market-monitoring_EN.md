# China/US Market-Open Analysis and Hourly Scanner

The jobs run on GitHub Actions and do not require a local terminal or an always-on computer:

- **China Market Open and Opportunities** starts at 09:35 Asia/Shanghai on weekdays. The market report and deterministic A-share watchlist scan run independently and send as soon as each finishes.
- **US Market Open Review** runs at 09:35 America/New_York on weekdays.
- **US Watchlist Open Analysis** runs at 09:40 America/New_York, analyzes only `US_WATCHLIST` with two workers, and sends every two successful results. A final one-item remainder is also sent.
- **US Hourly Opportunity Scan** runs hourly from 09:45 through 15:45 during the regular US session. It scans the latest iShares OEF equity holdings (an S&P 100 tracker) plus `US_WATCHLIST`.

The legacy **Manual Stock Analysis** workflow no longer has a schedule. JSON integrity completion is capped at one retry. If the model still returns invalid JSON but provides non-empty text, that text is retained as a low-confidence degraded result; empty output remains a failure.

The hourly scan is deterministic and does not call an LLM for every ticker. Its 0–100 score combines moving-average trend, 5/20-day momentum, distance from the 52-week high, dollar liquidity, and 20-day volatility. Results are research candidates, not valuation conclusions, trade instructions, or return guarantees. Yahoo Finance quotes may be delayed.

## GitHub configuration

Under `Settings → Secrets and variables → Actions`, keep these Secrets:

- `OPENAI_API_KEY`: API key for the configured OpenAI-compatible provider, such as DeepSeek or Kimi.
- `WECHAT_WEBHOOK_URL`: WeCom group robot webhook for all reports.

The endpoint and model are Repository variables:

- `OPENAI_BASE_URL=<the provider's OpenAI-compatible endpoint>`
- `OPENAI_MODEL=<an available model>`
- `LITELLM_MODEL=openai/<model>`

Add holdings/watchlist symbols as a Repository variable:

- `US_WATCHLIST=AAPL,MSFT,NVDA,BRK.B`

The A-share opportunity scan reuses `STOCK_LIST` and does not make an LLM call per A-share symbol.

Optionally store a Tushare token as the Repository Secret `TUSHARE_TOKEN`. It usually makes A-share daily/history retrieval more stable and reduces public-source retries. Standard `daily` data is updated after the close, so market-open live prices still use realtime fallback sources unless the account also has Tushare realtime-minute access. Tushare does not reduce LLM generation time or fix invalid model JSON.

Optional Repository variables:

| Variable | Default | Purpose |
|---|---:|---|
| `US_SCAN_SCORE_THRESHOLD` | `75` | S&P 100 alert threshold |
| `US_WATCHLIST_SCORE_THRESHOLD` | `65` | Watchlist alert threshold |
| `US_SCAN_MAX_ALERTS` | `5` | Maximum new candidates per run |
| `US_SCAN_MIN_DOLLAR_VOLUME` | `50000000` | Minimum 20-day median daily dollar volume |
| `US_SP100_DOWNLOAD_TIMEOUT` | `20` | Official holdings download timeout in seconds |
| `A_SCAN_SCORE_THRESHOLD` | `65` | A-share watchlist opportunity threshold |
| `A_SCAN_MAX_CANDIDATES` | `5` | Maximum A-share candidates per open scan |

## First-run check

1. Run **China Market Open and Opportunities** manually, initially with opportunity dry-run enabled.
2. Run **US Market Open Review** manually; enable force-run outside a trading day.
3. Run **US Watchlist Open Analysis** and confirm messages arrive in batches of at most two symbols.
4. Run **US Hourly Opportunity Scan** with dry-run enabled, then disable dry-run after validating the candidates.

The scanner sends the same ticker at most once per US trading date. It persists this state through GitHub Actions Cache; cache loss can rarely cause a duplicate alert. GitHub schedules can also be delayed under load, and public-repository schedules may be disabled after 60 days without repository activity.

Disable any workflow from its Actions page to pause that path without affecting the others.
