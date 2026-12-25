"""
Forward test: record signals before their outcomes are known, score them later.

    python forward_log.py           weekly entry (about 5 minutes; safe to rerun)
    python forward_log.py --score   results so far

Rules, fixed 2026-12-25 before any entry was scored. Do not change them midway:
  - Universe: S&P 500 members on the day of logging.
  - surprise : (reported - estimated EPS) / price before the report. Strong/weak =
               top/bottom 20% against the previous 12 months' reports.
  - estimates: 30-day % change in the current-fiscal-year EPS estimate. Strong/weak
               = top/bottom 20% of that week's snapshot.
  - Buy at the first close after the logging date; hold 40 trading days.
  - Strong signals pay 0.2% costs. Reports over MAX_REPORT_AGE days old are not logged.
  - No verdict before MIN_MONTHS different buying months. Then strong passes if its
    interval vs SPY is above zero, weak ("avoid") if below zero. Intervals are 98.75%
    because four things are being tested at once.
"""

import argparse
from datetime import timedelta
from pathlib import Path
import time

import numpy as np
import pandas as pd
import yfinance as yf

from backtest_data import CACHE, DELAY_SEC, MAX_RATE_LIMITS
from backtest_drift import COST_PCT, HOLD_DAYS, TOP_SHARE, interval
from earnings_screener import get_sp500_tickers

LOG            = Path("forward_log")
REPORTS        = LOG / "reports.csv"      # blank logged_on = history used for cut-offs only
CALENDAR       = LOG / "calendar.csv"
SNAPSHOTS      = LOG / "estimates"
MAX_REPORT_AGE = 10     # days
LOOK_AHEAD     = 14     # also recheck dates this close, in case a report moved earlier
MIN_MONTHS     = 12
LEVEL          = 98.75
REPORT_COLS    = ["ticker", "report", "estimate", "actual", "price_before",
                  "surprise", "signal", "logged_on"]


def ny_today() -> pd.Timestamp:
    return pd.Timestamp.now("America/New_York").tz_localize(None).normalize()


class Fetcher:
    """Paced requests that stop after several failures in a row."""

    def __init__(self):
        self.in_a_row, self.failed = 0, []

    @property
    def blocked(self) -> bool:
        return self.in_a_row >= MAX_RATE_LIMITS

    def get(self, ticker: str, func):
        if self.blocked:
            self.failed.append(ticker)
            return None
        try:
            result = func(yf.Ticker(ticker))
        except Exception:
            result = None
        if result is None or len(result) == 0:
            self.in_a_row += 1
            self.failed.append(ticker)
            result = None
        else:
            self.in_a_row = 0
        time.sleep(DELAY_SEC)
        return result


def tidy(dates: pd.DataFrame) -> pd.DataFrame:
    """Columns report, estimate, actual from yfinance's earnings table."""
    out = dates[["EPS Estimate", "Reported EPS"]].copy()
    out.columns = ["estimate", "actual"]
    out.insert(0, "report", pd.DatetimeIndex(out.index).tz_localize(None).normalize())
    return out.drop_duplicates("report").reset_index(drop=True)


def next_report(table: pd.DataFrame, today: pd.Timestamp):
    future = table.loc[(table["report"] >= today) & table["actual"].isna(), "report"]
    return future.min()


def label(value: float, past: pd.Series) -> str:
    low, high = past.quantile([TOP_SHARE, 1 - TOP_SHARE])
    return "strong" if value >= high else "weak" if value <= low else ""


def seed(tickers: list[str], today: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    """First run only: a year of past reports for cut-offs, from the backtest download."""
    prices = pd.read_csv(CACHE / "prices.csv", index_col=0, parse_dates=True)
    rows, calendar = [], {}
    for t in tickers:
        path = CACHE / "surprises" / f"{t}.csv"
        if not path.exists():
            continue
        table = tidy(pd.read_csv(path, index_col=0, parse_dates=True))
        calendar[t] = next_report(table, today)
        old = table.dropna()
        old = old[old["report"].between(today - timedelta(days=400),
                                        today - timedelta(days=MAX_REPORT_AGE + 1))]
        for r in old.itertuples():
            before = prices[t].loc[:r.report - timedelta(days=1)].dropna()
            if len(before):
                p = before.iloc[-1]
                rows.append([t, r.report, r.estimate, r.actual, p,
                             (r.actual - r.estimate) / p * 100, "", pd.NaT])
    return pd.DataFrame(rows, columns=REPORT_COLS), calendar


def log_reports(tickers: list[str], today: pd.Timestamp) -> None:
    if REPORTS.exists():
        reports  = pd.read_csv(REPORTS, parse_dates=["report", "logged_on"], keep_default_na=True)
        reports["signal"] = reports["signal"].fillna("")
        calendar = pd.read_csv(CALENDAR, index_col=0, parse_dates=["next_report"])["next_report"].to_dict()
    else:
        reports, calendar = seed(tickers, today)
        recent = [t for t in tickers if t in calendar]
        for t in recent:    # a report in the last few days still needs a live check
            last = tidy(pd.read_csv(CACHE / "surprises" / f"{t}.csv", index_col=0, parse_dates=True))
            last = last.loc[last["report"] < today, "report"].max()
            if last >= today - timedelta(days=MAX_REPORT_AGE):
                calendar[t] = last
    known = set(zip(reports["ticker"], reports["report"]))
    due   = [t for t in tickers if pd.isna(calendar.get(t, pd.NaT))
             or calendar[t] <= today + timedelta(days=LOOK_AHEAD)]

    fetch, new, late, waiting = Fetcher(), [], [], []
    for t in due:
        dates = fetch.get(t, lambda tk: tk.get_earnings_dates(limit=12))
        if dates is None:
            continue
        table, expected = tidy(dates), calendar.get(t, pd.NaT)
        calendar[t] = next_report(table, today)
        window = table[table["report"].between(today - timedelta(days=100), today)]
        for r in window.itertuples():
            age = (today - r.report).days
            if (t, r.report) in known:
                continue
            if pd.isna(r.actual) or pd.isna(r.estimate):
                if age <= MAX_REPORT_AGE:
                    waiting.append(t)
                    calendar[t] = r.report      # look again next run
                continue
            # Yahoo sometimes shifts a past date by a day or two; don't log it twice
            if any(k == t and abs((d - r.report).days) <= 20 for k, d in known):
                continue
            if age > MAX_REPORT_AGE:
                late.append(t)
                continue
            hist = fetch.get(t, lambda tk: tk.history(
                start=(r.report - timedelta(days=12)).strftime("%Y-%m-%d"),
                end=r.report.strftime("%Y-%m-%d"))["Close"].dropna())
            if hist is None:
                calendar[t] = r.report
                continue
            p = float(hist.iloc[-1])
            new.append([t, r.report, r.estimate, r.actual, p,
                        (r.actual - r.estimate) / p * 100, "", today])
            known.add((t, r.report))

    past_year = reports.loc[reports["report"] >= today - timedelta(days=365), "surprise"]
    for row in new:
        row[6] = label(row[5], past_year)
    if new:
        reports = pd.concat([reports, pd.DataFrame(new, columns=REPORT_COLS)], ignore_index=True)
    reports.to_csv(REPORTS, index=False, date_format="%Y-%m-%d")
    pd.Series(calendar, name="next_report").rename_axis("ticker").to_csv(CALENDAR, date_format="%Y-%m-%d")

    print(f"Reports: checked {len(due)}, logged {len(new)} new "
          f"(cut-offs from {len(past_year)} past reports)")
    for row in new:
        print(f"  {row[0]:<6}{row[1]:%Y-%m-%d}  EPS {row[3]:.2f} vs {row[2]:.2f}  {row[6] or 'neither'}")
    for what, names in (("result not on Yahoo yet", waiting), ("too old to log", late),
                        ("could not be checked, rerun later", fetch.failed)):
        if names:
            print(f"  {len(names)} {what}: {', '.join(names[:20])}")


def log_estimates(tickers: list[str], today: pd.Timestamp) -> None:
    """One snapshot per calendar week; a rerun the same week fills in the gaps."""
    monday = today - timedelta(days=today.weekday())
    path   = SNAPSHOTS / f"week_{monday:%Y-%m-%d}.csv"
    snap   = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["ticker"])
    todo   = [t for t in tickers if t not in set(snap["ticker"])]

    def pull(tk) -> dict:
        trend, rev = tk.eps_trend, tk.eps_revisions
        row = {}
        for period in ("0q", "+1q", "0y", "+1y"):
            for name, source, col in (("eps", trend, "current"), ("eps_7d_ago", trend, "7daysAgo"),
                                      ("eps_30d_ago", trend, "30daysAgo"), ("eps_90d_ago", trend, "90daysAgo"),
                                      ("up_30d", rev, "upLast30days"), ("down_30d", rev, "downLast30days")):
                row[f"{period}_{name}"] = source.at[period, col]
        return row

    fetch, rows = Fetcher(), []
    for t in todo:
        got = fetch.get(t, pull)
        if got:
            rows.append({"ticker": t, "logged_on": f"{today:%Y-%m-%d}", **got})
    if rows:
        new = pd.DataFrame(rows)
        snap = pd.concat([snap, new], ignore_index=True) if len(snap) else new
        snap.to_csv(path, index=False)
    print(f"Estimates: {len(snap)} of {len(tickers)} tickers in {path.name}")
    if fetch.failed:
        print(f"  {len(fetch.failed)} missing: {', '.join(fetch.failed[:20])}")
    if fetch.blocked:
        print("  Yahoo is limiting requests. Wait an hour and run this again to fill the gaps.")


def estimate_signals() -> pd.DataFrame:
    out = []
    for path in sorted(SNAPSHOTS.glob("week_*.csv")):
        s = pd.read_csv(path, parse_dates=["logged_on"])
        change = (s["0y_eps"] / s["0y_eps_30d_ago"] - 1).where(s["0y_eps_30d_ago"] > 0).dropna() * 100
        if len(change) >= 200:
            ranks = change.rank(pct=True)
            signal = np.where(ranks > 1 - TOP_SHARE, "strong", np.where(ranks <= TOP_SHARE, "weak", ""))
            out.append(s.loc[change.index, ["ticker", "logged_on"]].assign(signal=signal, kind="estimates"))
    return pd.concat(out) if out else pd.DataFrame(columns=["ticker", "logged_on", "signal", "kind"])


def score_trades(signals: pd.DataFrame, prices: pd.DataFrame, members: dict) -> pd.DataFrame:
    """Completed trades only. `members` maps each logging date to that week's tickers."""
    index, filled, rows = prices.index, prices.ffill(), []
    for s in signals.itertuples():
        buy  = index.searchsorted(s.logged_on, side="right")
        sell = buy + HOLD_DAYS
        if sell >= len(index) or s.ticker not in prices or pd.isna(prices[s.ticker].iloc[buy]):
            continue
        growth = filled.iloc[sell] / prices.iloc[buy] - 1
        group  = [t for t in members[s.logged_on] if t in growth.index]
        rows.append({"kind": s.kind, "signal": s.signal, "ticker": s.ticker, "buy": index[buy],
                     "vs_spy": (growth[s.ticker] - growth["SPY"]) * 100,
                     "vs_avg": (growth[s.ticker] - growth[group].mean()) * 100})
    return pd.DataFrame(rows, columns=["kind", "signal", "ticker", "buy", "vs_spy", "vs_avg"])


def score() -> None:
    reports = pd.read_csv(REPORTS, parse_dates=["report", "logged_on"]).dropna(subset=["logged_on"])
    signals = pd.concat([reports.assign(kind="surprise")[["ticker", "logged_on", "signal", "kind"]],
                         estimate_signals()], ignore_index=True)
    signals = signals[signals["signal"].isin(["strong", "weak"])]
    if signals.empty:
        print("No signals logged yet.")
        return
    weeks = {pd.Timestamp(p.stem[5:]): pd.read_csv(p)["ticker"].tolist() for p in SNAPSHOTS.glob("week_*.csv")}
    members = {d: weeks[max((w for w in weeks if w <= d), default=min(weeks))]
               for d in signals["logged_on"].unique()}
    names  = sorted(set(signals["ticker"]).union(*members.values()) | {"SPY"})
    prices = yf.download(names, start=signals["logged_on"].min().strftime("%Y-%m-%d"),
                         auto_adjust=True, progress=False, threads=2)["Close"]
    now = pd.Timestamp.now("America/New_York")
    if now.hour < 17:       # today's bar is not a closing price yet
        prices = prices[prices.index < now.tz_localize(None).normalize()]
    gone = [t for t in names if t not in prices or prices[t].isna().all()]
    if len(prices) and gone:
        print(f"[!] No prices for {len(gone)}, left out of the score: {', '.join(gone[:20])}")
    if "SPY" in gone:
        print("No SPY prices yet; try again after the next market close.")
        return
    show(signals, score_trades(signals, prices, members))


def show(signals: pd.DataFrame, trades: pd.DataFrame) -> None:
    fmt = lambda t: f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"
    print(f"\n{'Signal':<18}{'Logged':>7}{'Done':>6}{'Months':>8}  "
          f"{'vs SPY':<24}{'vs average stock':<24}Verdict")
    for kind in ("surprise", "estimates"):
        for side in ("strong", "weak"):
            logged = ((signals["kind"] == kind) & (signals["signal"] == side)).sum()
            t = trades[(trades["kind"] == kind) & (trades["signal"] == side)].copy()
            months = t["buy"].dt.to_period("M").nunique() if len(t) else 0
            line = f"{kind + ' ' + side:<18}{logged:>7}{len(t):>6}{months:>8}  "
            if months < 2:
                print(line + f"{'-':<24}{'-':<24}too early")
                continue
            if side == "strong":
                t[["vs_spy", "vs_avg"]] -= COST_PCT
            spy = interval(t, "vs_spy", LEVEL)
            passed = spy[1] > 0 if side == "strong" else spy[2] < 0
            verdict = "too early" if months < MIN_MONTHS else "PASS" if passed else "not proven"
            print(line + f"{fmt(spy):<24}{fmt(interval(t, 'vs_avg', LEVEL)):<24}{verdict}")
    print(f"\nPercentage points per trade over {HOLD_DAYS} trading days [{LEVEL}% interval]. "
          f"Verdicts need {MIN_MONTHS} months.")


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--score", action="store_true")
    if args.parse_args().score:
        score()
        return
    SNAPSHOTS.mkdir(parents=True, exist_ok=True)
    today, tickers = ny_today(), get_sp500_tickers()
    if len(tickers) < 400:
        raise SystemExit("Could not get the S&P 500 list; nothing logged.")
    print(f"Logging date (New York): {today:%Y-%m-%d}")
    log_reports(tickers, today)
    log_estimates(tickers, today)


if __name__ == "__main__":
    main()
