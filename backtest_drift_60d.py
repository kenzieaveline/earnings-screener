"""
Test post-earnings drift: do stocks keep outperforming after a big earnings beat?
Run backtest_data.py first. See backtest_drift.py for the stricter version.

Rules fixed before any results were seen:
  Surprise  : (reported EPS - estimate) / last close before the report date.
  Big beat  : surprise at or above the 80th percentile of the reports from the
              previous 365 days (so only information known at the time).
  Entry     : close of the first trading day AFTER the report date, whether the
              report came before the open or after the close.
  Hold      : 60 trading days (primary), 20 (secondary).
  Excess    : the stock's return minus the average S&P 500 member over the same days.
  Universe  : stocks already in the S&P 500 on the report date.

PASS needs all three, on the 60-day hold:
  1. big beats beat the average stock (95% interval above zero)
  2. big beats beat all other reports (95% interval above zero)
  3. both differences are positive in 2019-2022 and again in 2023-2026

READ THIS BEFORE TRUSTING A PASS: these rules turned out to be too lenient. They
weight every month equally (so quiet months with few reports count too much), ignore
trading costs, and never compare with SPY. Weighting every trade equally and taking
off 0.2% costs, the result is no longer clearly above zero: +0.97 [-0.02, +2.05] vs
the average stock and +0.84 [-0.68, +2.47] vs SPY. backtest_drift.py, which uses
stricter rules, does not pass either.
"""

import numpy as np
import pandas as pd

from backtest_data import CACHE, load_universe
from backtest_screener import ci

FIRST_REPORT  = "2019-01-01"
SECOND_HALF   = "2023-01-01"
PRIMARY_HOLD  = 60
HOLDS         = (20, 60)
TOP_QUANTILE  = 0.80
MIN_HISTORY   = 200     # reports needed in the past year to set the cut-offs


def load() -> tuple:
    prices = pd.read_csv(CACHE / "prices.csv", index_col=0, parse_dates=True).sort_index()
    universe = load_universe().set_index("ticker")
    reports = pd.concat([pd.read_csv(CACHE / "earnings" / f"{t}.csv", parse_dates=["earnings"]).assign(ticker=t)
                         for t in universe.index], ignore_index=True)
    return prices, pd.to_datetime(universe["sp500_added"]), reports


def build_events(prices: pd.DataFrame, added: pd.Series, reports: pd.DataFrame) -> pd.DataFrame:
    """One row per report, with its surprise and what the stock did afterwards."""
    ev = reports.dropna(subset=["eps_estimate", "eps_actual"]).copy()
    ev["date"] = ev["earnings"].dt.normalize()
    ev = ev.drop_duplicates(["ticker", "date"])
    ev = ev[(ev["ticker"].map(added) <= ev["date"]).to_numpy()]

    stocks = prices.drop(columns="SPY")
    filled = stocks.ffill()
    index, values = stocks.index, filled.to_numpy()
    member_from = stocks.columns.map(added).to_numpy()
    before = index.searchsorted(ev["date"]) - 1
    entry  = index.searchsorted(ev["date"], side="right")
    ok = (before >= 0) & (entry < len(index))
    ev, before, entry = ev[ok], before[ok], entry[ok]
    col = stocks.columns.get_indexer(ev["ticker"])

    ev["surprise"] = (ev["eps_actual"] - ev["eps_estimate"]) / values[before, col] * 100

    def average_member(start: np.ndarray, end: np.ndarray) -> np.ndarray:
        cache = {}
        for a, b in set(zip(start, end)):
            member = member_from <= index[a].to_datetime64()
            cache[a, b] = np.nanmean(values[b, member] / values[a, member]) - 1
        return np.array([cache[k] for k in zip(start, end)])

    ev["reaction"] = (values[entry, col] / values[before, col] - 1 - average_member(before, entry)) * 100
    for hold in HOLDS:
        done = entry + hold < len(index)
        end  = np.where(done, entry + hold, entry)
        raw  = values[end, col] / values[entry, col] - 1
        ev[f"ret{hold}"]    = np.where(done, raw * 100, np.nan)
        ev[f"excess{hold}"] = np.where(done, (raw - average_member(entry, end)) * 100, np.nan)
    return ev.dropna(subset=["surprise", "reaction"]).sort_values(["date", "ticker"]).reset_index(drop=True)


def add_groups(ev: pd.DataFrame) -> pd.DataFrame:
    """Rank each report only against reports from the 365 days before it."""
    dates, surprise = ev["date"].to_numpy(), ev["surprise"].to_numpy()
    hi, lo = np.full(len(ev), np.nan), np.full(len(ev), np.nan)
    for d in np.unique(dates):
        past = surprise[np.searchsorted(dates, d - np.timedelta64(365, "D")):np.searchsorted(dates, d)]
        if len(past) >= MIN_HISTORY:
            today = dates == d
            hi[today], lo[today] = np.quantile(past, [TOP_QUANTILE, 1 - TOP_QUANTILE])
    ev["big_beat"] = ev["surprise"] >= hi
    ev["bottom"]   = ev["surprise"] <= lo
    ev = ev[~np.isnan(hi) & (ev["date"] >= FIRST_REPORT)].copy()
    ev["month"] = ev["date"].dt.to_period("M")
    return ev


def monthly_diff(ev: pd.DataFrame, a: pd.Series, b: pd.Series, col: str) -> pd.Series:
    return ev[a].groupby("month")[col].mean() - ev[b].groupby("month")[col].mean()


def main():
    ev = add_groups(build_events(*load()))
    primary = f"excess{PRIMARY_HOLD}"
    big, bottom = ev["big_beat"], ev["bottom"]
    middle = ~big & ~bottom
    print(f"{len(ev)} reports, {ev['date'].min():%Y-%m-%d} to {ev['date'].max():%Y-%m-%d}, "
          f"{ev['ticker'].nunique()} stocks, {big.sum()} big beats")

    groups = {"Big beats": big, "Middle": middle, "Bottom fifth": bottom,
              "Big beat + price rose": big & (ev["reaction"] > 0),
              "Big beat + price fell": big & (ev["reaction"] <= 0)}
    for hold in HOLDS:
        e, r = f"excess{hold}", f"ret{hold}"
        print(f"\nHold {hold} trading days")
        print(pd.DataFrame({n: {"reports": ev[m][e].notna().sum(),
                                "rose %": (ev[m][r].dropna() > 0).mean() * 100,
                                "beat avg %": (ev[m][e].dropna() > 0).mean() * 100,
                                "return %": ev[m][r].mean(), "excess %": ev[m][e].mean(),
                                "median excess %": ev[m][e].median(),
                                "worst 10% below": ev[m][r].quantile(0.1)}
                            for n, m in groups.items()}).T.round(2).to_string())
        print("  Average per month, percentage points [95% interval]")
        print(f"    Big beats vs average stock  {ci(ev[big].groupby('month')[e].mean())}")
        print(f"    Big beats vs other reports  {ci(monthly_diff(ev, big, ~big, e))}")
        print(f"    Big beats vs bottom fifth   {ci(monthly_diff(ev, big, bottom, e))}")

    print(f"\nBy year ({PRIMARY_HOLD}-day excess)")
    year = ev["date"].dt.year
    print(pd.DataFrame({"big beats": ev[big].groupby(year)[primary].mean(),
                        "other reports": ev[~big].groupby(year)[primary].mean(),
                        "n big": ev[big].groupby(year)[primary].count()}).round(2).to_string())

    alone, versus = ev[big].groupby("month")[primary].mean(), monthly_diff(ev, big, ~big, primary)
    lower = lambda x: float(ci(x).split("[")[1].split(",")[0])
    split = pd.Period(SECOND_HALF, "M")
    halves = {f"{name} {half}": x[m].mean() for name, x in {"vs average": alone, "vs others": versus}.items()
              for half, m in {"2019-2022": x.index < split, "2023-2026": x.index >= split}.items()}
    print("\nPreset pass rules")
    checks = {"1. beats the average stock": lower(alone) > 0, "2. beats other reports": lower(versus) > 0,
              "3. positive in both halves": min(halves.values()) > 0}
    for name, passed in checks.items():
        print(f"  {name:<30} {'PASS' if passed else 'FAIL'}")
    print("  " + ", ".join(f"{k} {v:+.2f}" for k, v in halves.items()))
    print(f"  Overall: {'PASS' if all(checks.values()) else 'FAIL'}")
    ev.to_csv(CACHE / "drift_60d_events.csv", index=False)


if __name__ == "__main__":
    main()
