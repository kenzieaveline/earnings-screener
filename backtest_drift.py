"""
Backtest drift after earnings (run backtest_data.py first).

Do stocks with a strong report keep beating the market afterwards? Rules fixed
before any results were seen:
  - Buy at the first close after the report day; hold HOLD_DAYS trading days.
  - Only stocks already in the S&P 500 on the buy date.
  - "Strong" = top 20% of the previous 12 months' reports (no look-ahead).
  - Choose the signal on DEV years, then check that one signal on later data.
  - Pass = beats SPY after costs with a 95% interval above zero, and also beats
    the average stock after costs.

    python backtest_drift.py                  download surprises, development years
    python backtest_drift.py --final SIGNAL   one-time check on held-out years
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yfinance as yf

from backtest_data import CACHE, DELAY_SEC, MAX_RATE_LIMITS, WORKERS, load_universe

DEV_START, HOLDOUT_START = "2019-01-01", "2024-01-01"
HOLD_DAYS    = 40
TOP_SHARE    = 0.20
COST_PCT     = 0.2      # round trip
N_BOOT       = 5000
BLOCK_MONTHS = 3
SIGNALS      = ["surprise", "reaction", "both"]


def fetch_surprises(tickers: list[str]) -> None:
    folder = CACHE / "surprises"
    folder.mkdir(exist_ok=True)
    failed = []

    def fetch(ticker: str) -> None:
        path = folder / f"{ticker}.csv"
        if path.exists() or len(failed) >= MAX_RATE_LIMITS:
            return
        try:
            df = yf.Ticker(ticker).get_earnings_dates(limit=40)
            if df is None or df.empty:
                failed.append(ticker)
            else:
                df.index = df.index.tz_localize(None)
                df[["EPS Estimate", "Reported EPS"]].rename_axis("time").to_csv(path)
        except Exception:
            failed.append(ticker)
        time.sleep(DELAY_SEC)

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(fetch, tickers))
    missing = [t for t in tickers if not (folder / f"{t}.csv").exists()]
    print(f"Surprises: {len(tickers) - len(missing)} tickers, missing {len(missing)}: {missing[:15]}")


def build_events() -> pd.DataFrame:
    """One row per report, with signals known at the buy date and later returns."""
    prices = pd.read_csv(CACHE / "prices.csv", index_col=0, parse_dates=True).sort_index()
    added  = pd.to_datetime(load_universe().set_index("ticker")["sp500_added"])
    index, spy = prices.index, prices["SPY"].to_numpy()
    stocks = prices.drop(columns="SPY")
    raw, filled = stocks.to_numpy(), stocks.ffill().to_numpy()
    joined = added.reindex(stocks.columns).to_numpy()

    def average(start: int, end: int) -> float:
        """Mean return of S&P members at `start`, bought and held to `end`."""
        ok = (joined <= index[start].to_datetime64()) & ~np.isnan(raw[start])
        return (filled[end, ok] / raw[start, ok]).mean() - 1

    rows, cache = [], {}
    for col, ticker in enumerate(stocks.columns):
        path = CACHE / "surprises" / f"{ticker}.csv"
        if not path.exists():
            continue
        reports = pd.read_csv(path, parse_dates=["time"]).dropna()
        reports.columns = ["time", "estimate", "actual"]
        reports["day"] = reports["time"].dt.normalize()
        for r in reports.drop_duplicates("day").itertuples():
            before = index.searchsorted(r.day) - 1
            buy    = index.searchsorted(r.day, side="right")
            sell   = buy + HOLD_DAYS
            if before < 0 or sell >= len(index) or not joined[col] <= index[buy].to_datetime64():
                continue
            if np.isnan(raw[before, col]) or np.isnan(raw[buy, col]):
                continue
            for span in ((before, buy), (buy, sell)):
                if span not in cache:
                    cache[span] = average(*span)
            ret = filled[sell, col] / raw[buy, col] - 1
            rows.append({
                "ticker": ticker, "report": r.day, "buy": index[buy], "sell": index[sell],
                "surprise": (r.actual - r.estimate) / raw[before, col] * 100,
                "reaction": (raw[buy, col] / raw[before, col] - 1 - cache[before, buy]) * 100,
                "ret": ret * 100,
                "vs_avg": (ret - cache[buy, sell]) * 100,
                "vs_spy": (ret - (spy[sell] / spy[buy] - 1)) * 100})
    df = pd.DataFrame(rows).sort_values(["buy", "ticker"]).reset_index(drop=True)

    for s in ("surprise", "reaction"):
        hi, lo = np.full(len(df), np.nan), np.full(len(df), np.nan)
        for day, idx in df.groupby("buy").groups.items():
            past = df.loc[(df["buy"] < day) & (df["buy"] >= day - pd.Timedelta(days=365)), s]
            if len(past) >= 200:
                lo[idx], hi[idx] = past.quantile([TOP_SHARE, 1 - TOP_SHARE])
        df[f"{s}_top"], df[f"{s}_bottom"] = df[s] >= hi, df[s] <= lo
    for side in ("top", "bottom"):
        df[f"both_{side}"] = df[f"surprise_{side}"] & df[f"reaction_{side}"]
    return df


def interval(df: pd.DataFrame, col: str, level: float = 95) -> tuple[float, float, float]:
    """Mean per trade and its interval, resampling blocks of consecutive months."""
    g = df.groupby(df["buy"].dt.to_period("M"))[col].agg(["sum", "count"])
    g = g.reindex(pd.period_range(g.index.min(), g.index.max(), freq="M"), fill_value=0)
    rng, n = np.random.default_rng(0), len(g)
    starts = rng.integers(n, size=(N_BOOT, -(-n // BLOCK_MONTHS)))
    idx = (starts[..., None] + np.arange(BLOCK_MONTHS)).reshape(N_BOOT, -1)[:, :n] % n
    means = g["sum"].to_numpy()[idx].sum(1) / g["count"].to_numpy()[idx].sum(1)
    return df[col].mean(), *np.percentile(means, [(100 - level) / 2, (100 + level) / 2])


def report(df: pd.DataFrame, signals: list[str], title: str) -> None:
    print(f"\n{title}: {len(df)} reports, {df['buy'].min().date()} to {df['buy'].max().date()}")
    print(f"Held {HOLD_DAYS} trading days. Strong = after {COST_PCT}% costs; weak = no costs.")
    fmt = lambda t: f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"
    print(f"  {'':<18}{'Trades':>7}  {'vs SPY':<24}{'vs average stock':<24}{'Beat SPY':>9}")
    for s in signals:
        for side, cost in (("top", COST_PCT), ("bottom", 0)):
            t = df[df[f"{s}_{side}"]].copy()
            t[["vs_spy", "vs_avg"]] -= cost
            name = f"{s} {'strong' if side == 'top' else 'weak'}"
            print(f"  {name:<18}{len(t):>7}  {fmt(interval(t, 'vs_spy')):<24}"
                  f"{fmt(interval(t, 'vs_avg')):<24}{(t['vs_spy'] > 0).mean():>8.1%}")


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--final", choices=SIGNALS)
    final = args.parse_args().final

    fetch_surprises(load_universe()["ticker"].tolist())
    df = build_events()
    if final:
        report(df[df["buy"] >= HOLDOUT_START], [final], "HELD-OUT CHECK")
    else:
        # Trades must also be sold before the held-out period begins
        report(df[(df["buy"] >= DEV_START) & (df["sell"] < HOLDOUT_START)], SIGNALS, "DEVELOPMENT")


if __name__ == "__main__":
    main()
