"""
Download and cache the history needed by backtest_screener.py and backtest_drift_60d.py.

Safe to rerun: anything already cached is skipped, so if Yahoo rate-limits the
download, wait a while and run it again.
"""

import io
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

from earnings_screener import AI_TECH_FOCUS_LIST

CACHE         = Path("backtest_cache")
PRICE_START   = "2017-10-01"
SP500_URL     = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
WORKERS       = 2
DELAY_SEC     = 0.5
MAX_RATE_LIMITS = 6     # stop rather than keep hitting Yahoo while blocked


def load_universe() -> pd.DataFrame:
    path = CACHE / "universe.csv"
    if not path.exists():
        resp = requests.get(SP500_URL, timeout=15)
        resp.raise_for_status()
        sp = pd.read_csv(io.StringIO(resp.text))
        sp["ticker"] = sp["Symbol"].str.replace(".", "-", regex=False)
        uni = sp[["ticker", "Date added"]].rename(columns={"Date added": "sp500_added"})
        extra = sorted(set(AI_TECH_FOCUS_LIST) - set(uni["ticker"]))
        pd.concat([uni, pd.DataFrame({"ticker": extra})]).to_csv(path, index=False)
    return pd.read_csv(path)


def fetch_prices(tickers: list[str]) -> None:
    path = CACHE / "prices.csv"
    have = pd.read_csv(path, index_col=0, parse_dates=True) if path.exists() else pd.DataFrame()
    todo = [t for t in tickers + ["SPY"] if t not in have]
    if todo:
        new = yf.download(todo, start=PRICE_START, auto_adjust=True, progress=False,
                          threads=WORKERS)["Close"].dropna(axis=1, how="all")
        have = pd.concat([have, new], axis=1)
        have.to_csv(path)
    print(f"Prices: {have.shape[1]} tickers, still missing {[t for t in todo if t not in have]}")


def fetch_earnings(tickers: list[str]) -> None:
    folder = CACHE / "earnings"
    folder.mkdir(exist_ok=True)
    limited = []

    def fetch(ticker: str) -> None:
        path = folder / f"{ticker}.csv"
        complete = path.exists() and "eps_actual" in path.open().readline()
        if complete or len(limited) >= MAX_RATE_LIMITS:
            return
        try:
            dates = yf.Ticker(ticker).get_earnings_dates(limit=40)
            if dates is None or dates.empty:
                limited.append(ticker)
            else:
                out = pd.DataFrame({"earnings": dates.index.tz_localize(None),
                                    "eps_estimate": dates["EPS Estimate"].to_numpy(),
                                    "eps_actual": dates["Reported EPS"].to_numpy()})
                out.drop_duplicates("earnings").sort_values("earnings").to_csv(path, index=False)
        except Exception:
            limited.append(ticker)
        time.sleep(DELAY_SEC)

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(fetch, tickers))
    missing = [t for t in tickers if not (folder / f"{t}.csv").exists()
               or "eps_actual" not in (folder / f"{t}.csv").open().readline()]
    print(f"Earnings dates: {len(tickers) - len(missing)} tickers, missing {len(missing)}: {missing[:15]}")


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    universe = load_universe()["ticker"].tolist()
    fetch_prices(universe)
    fetch_earnings(universe)
