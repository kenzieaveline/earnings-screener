# Earnings Run-Up Screener

A screener that finds stocks with upcoming earnings (30–180 days out by default)
that have NOT yet had a big price run-up — i.e. candidates that might still be
"unnoticed" before their pre-earnings momentum potentially kicks in.

**This must be run on your own machine via Claude Code (or any local Python setup) —
it needs real internet access to pull live stock data, which this sandboxed chat
environment does not have.**

---

## Setup

1. Install Claude Code if you haven't already (ask Claude in chat for the link,
   or see https://docs.claude.com).
2. Open this folder in Claude Code, or just copy `earnings_screener.py` to a
   folder on your computer.
3. Install dependencies:

   ```bash
   pip install yfinance pandas requests scikit-learn
   ```

4. Run it:

   ```bash
   python earnings_screener.py
   ```

It will take a few minutes (intentionally rate-limited so Yahoo Finance doesn't
block the requests). The 20 quietest matches are printed to the terminal and all
matches are saved to `earnings_screener_results.csv`. Tickers with
missing data are listed after screening; if there are many, Yahoo is probably
rate-limiting you, so wait and rerun. (`scikit-learn` is only needed
for the classifier described below.)

---

## What it actually does

1. Builds a universe of tickers: the live S&P 500 list (pulled from a
   public GitHub dataset, with Wikipedia as backup)
   combined with a curated list of ~60 AI/semiconductor/small-mid cap tech names
   (since true Russell 2000 full constituent data is generally paywalled).
2. For each ticker, pulls:
   - Next earnings date
   - Current price, YTD % change (from last year's final close), 30-calendar-day
     % change
   - Market cap, sector, analyst target price, P/E ratio
3. Filters down to only tickers where:
   - Earnings are 30–180 days away (configurable)
   - YTD change is between -15% and +30% (configurable) — i.e. hasn't already run
     hard, and hasn't crashed either. Until April this is measured over the last 90
     days instead (`run_up_pct`), because YTD restarts at zero each January
   - 30-day change is below 15% (configurable) — i.e. no recent spike either
   - Market cap is above $300M (avoids illiquid micro-caps)
4. Adds `expected_move_pct`: the price of an at-the-money call plus put, as a % of
   the share price, using the first usable options expiry after earnings. It covers
   all movement until that expiry, not just earnings day, so compare it only
   between stocks with similar earnings dates. Blank when options are too thin.
5. Ranks the matches by `quiet_rank`: 1 is the stock that has moved least, up or
   down, giving equal weight to its `run_up_pct` and 30-day moves. It sets a research order;
   it does not predict returns.

## Tuning it

All the thresholds are constants at the top of `earnings_screener.py`:

```python
MIN_DAYS_TO_EARNINGS = 30
MAX_DAYS_TO_EARNINGS = 180
MIN_YTD_CHANGE_PCT   = -15.0
MAX_YTD_CHANGE_PCT   = 30.0
MIN_RUN_UP_DAYS      = 90
MAX_30D_CHANGE_PCT   = 15.0
MIN_MARKET_CAP       = 300_000_000
```

Loosen `MAX_YTD_CHANGE_PCT` if you get zero results — quiet stocks are quiet
precisely because the market doesn't always cooperate with finding many of them
at once.

To add specific tickers you want covered (e.g. something a friend mentioned, or
something from NTU Quant Finance Academy chat), just add the ticker string to
the `AI_TECH_FOCUS_LIST` list near the top of the script.

---

## Does it work? Backtest results

**Not as a way to find run-ups.** Over 93 monthly rounds (December 2018 to August
2026), the screener's picks did slightly worse before earnings than the stocks it
rejected. Each round used only prices known that day and followed each stock to the
last close before its next earnings report.

| Average per round | Rose | Rose 10%+ | Return | Worst 10% fell at least |
|---|---|---|---|---|
| Picks | 59.3% | 21.0% | 2.6% | 8.5% |
| Quietest 20 | 58.2% | 18.9% | 2.2% | 7.4% |
| Rejected | 59.0% | 29.1% | 4.2% | 11.9% |

- Picks trailed rejected stocks by 1.5 points (95% interval 0.4 to 2.7), or by 1.0
  (0.1 to 1.9) using only stocks already in the S&P 500 at the time.
- `quiet_rank` did not improve results.
- Picks had smaller losses, so treat the output as a list of calmer stocks with
  earnings coming up, not as likely winners.

Limits: companies that failed or left the index are missing, which probably flatters
the rejected group. Actual earnings dates stand in for the dates expected at the
time. Expected move and the $300M market-cap floor could not be tested.

To repeat it (the download takes about 5 minutes, the backtest under a minute):

```bash
python backtest_data.py
python backtest_screener.py
```

Downloaded data is kept in `backtest_cache/`. Delete that folder to fetch fresh data.

---

## Do stocks keep rising after a big earnings beat?

**Not reliably enough to trade.** Two backtests on S&P 500 members, after 0.2% costs
(percentage points per trade, 95% interval):

| Test | Reports from | Held | vs SPY | vs average stock |
|---|---|---|---|---|
| `backtest_drift.py` | 2019 to 2023 | 40 trading days | +0.3 (-1.2 to 2.0) | +0.2 (-0.7 to 1.1) |
| `backtest_drift_60d.py` | 2019 to 2026 | 60 trading days | +0.8 (-0.7 to 2.5) | +1.0 (-0.02 to 2.1) |

Big beats did do better than other reports (+1.6 points over 60 days, before costs),
so a small effect may exist. `backtest_drift_60d.py` prints an overall PASS, but its
rules were too lenient; its header explains why.

## Forward log: testing on earnings that haven't happened yet

`forward_log.py` records signals before their outcomes are known, so they can't be
fitted to past data. It tracks earnings surprises and 30-day changes in analyst
estimates. The rules are in the file header and should not change midway.

```bash
python forward_log.py           # weekly entry, about 5 minutes
python forward_log.py --score   # results so far
```

- Run it every week. Reports more than 10 days old are skipped for good.
- If it says Yahoo is limiting requests, wait an hour and rerun; it fills the gaps.
- Commit `forward_log/` after each run, so git shows when each signal was recorded.
- Each trade takes 40 trading days to finish, and there is no verdict until trades
  have been bought in 12 different months. The first entry was 2026-12-25, so the
  soonest is around the end of 2027.

---

## Beat-probability classifier (experimental, not used by the screener)

`train_classifiers.py` tests whether past data can predict if a company will beat
its EPS estimate. It uses `earnings_history.csv`: 1,330 past reports from 29 large
companies.

```bash
python train_classifiers.py
```

| Trained through 2021, tested on 2022 to mid-2026 | AUC | Accuracy |
|---|---|---|
| Model A: trailing beat rate + 30-day momentum | 0.674 | 0.802 |
| Model B: A + analyst rating changes + sector momentum | 0.682 | 0.804 |
| Ticker's past beat rate only | 0.640 | 0.783 |
| Always predict "beat" | 0.500 | 0.810 |

The signal is weak. Neither model is more accurate than always predicting "beat",
and neither is clearly better than knowing a company's past beat rate. That is why
its output is not in the screener results.

The dataset was built by running these in order: `build_earnings_history.py`,
`add_trailing_beat_rate.py`, `add_momentum_feature.py`,
`add_analyst_rating_feature.py`, `add_sector_momentum.py`. Rebuilding it takes the
30 largest companies from the **latest** screener results, so the tickers and
scores will change.

---

## Important honest limitations

- **This is a screener, not a signal.** It narrows hundreds of tickers down to a
  shortlist worth manually researching — it does NOT tell you a stock will go up.
- **"Hasn't run up" ≠ "will run up."** Plenty of quiet stocks stay quiet, or drop
  further. The filter just removes names that have *already* made their move.
- **Russell 2000 isn't fully covered.** True full small-cap universe data is
  usually behind a paid data feed (e.g. Polygon.io, IEX Cloud). The curated
  AI/Tech list is a reasonable proxy for your stated interest, not a full
  small-cap sweep.
- **yfinance can be flaky.** It's an unofficial wrapper around Yahoo Finance, not
  a paid guaranteed API. If you get a lot of errors, try re-running, or add
  retry logic.
- **Always verify the top candidates manually** — re-check price and earnings
  date on Moomoo or directly with Claude in chat before doing anything with
  real money, the same way we cross-checked AVGO and MU.

---

## Suggested workflow going forward

1. Run this screener locally every 1–2 weeks (or set up a scheduled run).
2. Take the top 3–5 candidates from the CSV (lowest `quiet_rank`).
3. Bring those specific tickers back to Claude in chat — Claude can then verify
   live prices via web search, dig into recent news/catalysts, and help assess
   whether the setup is genuinely interesting or just statistically quiet.
4. Decide entry/exit/stop-loss together, same as the DELL/AVGO playbook.
