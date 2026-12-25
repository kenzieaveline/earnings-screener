"""
Backtest the screener's rules on past dates (run backtest_data.py first).

One round per month-end. Each round applies the screener's filters and
quiet_rank using only prices up to that day, then measures each stock from that
close to the last close BEFORE its next earnings report.

"Excess" is the stock's return minus the average stock in the list over the same
days, which cancels out general market moves and most of the bias from using
today's list of companies.

Cannot be tested: expected_move_pct (no historical option prices) and the $300M
market-cap floor (no historical caps). Actual report dates stand in for the dates
that were expected at the time.
"""

import numpy as np
import pandas as pd

import earnings_screener as es
from backtest_data import CACHE, load_universe

FIRST_ROUND, LAST_ROUND = "2018-12-31", "2026-08-31"
TOP_N        = 20
BIG_RUN_UP   = 10.0
N_BOOT       = 2000
BLOCK_ROUNDS = 6      # resample 6-month blocks, since neighbouring rounds overlap


def load() -> tuple:
    prices = pd.read_csv(CACHE / "prices.csv", index_col=0, parse_dates=True).sort_index()
    universe = load_universe().set_index("ticker")
    earnings = {t: pd.read_csv(CACHE / "earnings" / f"{t}.csv", parse_dates=["earnings"])
                ["earnings"].dt.normalize().drop_duplicates().sort_values().to_numpy()
                for t in universe.index}
    return prices, pd.to_datetime(universe["sp500_added"]), earnings


def features(prices: pd.DataFrame, asof: pd.Timestamp) -> pd.DataFrame:
    """Vectorised es.price_changes for every ticker, from closes up to asof only."""
    past    = prices.loc[:asof]
    filled  = past.ffill()
    first   = past.bfill().iloc[0]
    base    = lambda d: filled.loc[:d].iloc[-1]
    year_end = pd.Timestamp(asof.year - 1, 12, 31)
    current  = past.iloc[-1]
    run_base = base(min(year_end, asof - pd.Timedelta(days=es.MIN_RUN_UP_DAYS))).fillna(first)
    d30_base = base(asof - pd.Timedelta(days=30))
    return pd.DataFrame({"run_up_pct": (current / run_base - 1) * 100,
                         "30d_change_pct": (current / d30_base - 1) * 100}).dropna()


def run_round(prices, added, earnings, asof, members_only=False) -> pd.DataFrame:
    if members_only:    # only stocks already in the S&P 500, for picks and average alike
        prices = prices[[t for t in prices if t == "SPY" or added[t] <= asof]]
    df = features(prices.drop(columns="SPY"), asof)
    df["earnings"] = [next(iter(earnings[t][earnings[t] > asof.to_datetime64()]), pd.NaT) for t in df.index]
    df = df.dropna(subset=["earnings"])
    df["days"] = (df["earnings"] - asof).dt.days
    df = df[df["days"].between(es.MIN_DAYS_TO_EARNINGS, es.MAX_DAYS_TO_EARNINGS)]

    index  = prices.index
    growth = prices.loc[asof:].ffill().div(prices.loc[asof])
    basket = growth.drop(columns="SPY").mean(axis=1)
    before = index.searchsorted(df["earnings"]) - 1             # last close before the report
    after  = index.searchsorted(df["earnings"], side="right")   # first close after report day
    start  = index.get_loc(asof)
    ok     = after < len(index)
    df, before, after = df[ok], before[ok] - start, after[ok] - start
    cols   = growth.columns.get_indexer(df.index)
    g      = growth.to_numpy()

    df["ret"]        = (g[before, cols] - 1) * 100
    df["excess"]     = df["ret"] - (basket.to_numpy()[before] - 1) * 100
    df["vs_spy"]     = df["ret"] - (growth["SPY"].to_numpy()[before] - 1) * 100
    df["excess_thru"] = ((g[after, cols] - 1) - (basket.to_numpy()[after] - 1)) * 100
    df["picked"] = (df["run_up_pct"].between(es.MIN_YTD_CHANGE_PCT, es.MAX_YTD_CHANGE_PCT)
                    & (df["30d_change_pct"] <= es.MAX_30D_CHANGE_PCT))
    df["market_cap_b"]  = 0.0     # tie-breaker only; historical caps are unavailable
    picks = es.rank_by_quietness(df[df["picked"]].rename_axis("ticker").reset_index())
    df["quiet_rank"] = picks.set_index("ticker")["quiet_rank"]
    return df.assign(asof=asof).rename_axis("ticker").reset_index()


def ci(per_round: pd.Series) -> str:
    """95% interval for the mean across rounds, by circular block bootstrap."""
    x, rng = per_round.dropna().to_numpy(), np.random.default_rng(0)
    starts = rng.integers(len(x), size=(N_BOOT, int(np.ceil(len(x) / BLOCK_ROUNDS))))
    idx = (starts[..., None] + np.arange(BLOCK_ROUNDS)).reshape(N_BOOT, -1)[:, :len(x)] % len(x)
    lo, hi = np.percentile(x[idx].mean(axis=1), [2.5, 97.5])
    return f"{x.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"


def by_round(df: pd.DataFrame, mask: pd.Series, col: str) -> pd.Series:
    return df[mask].groupby("asof")[col].mean()


def group_table(df: pd.DataFrame, groups: dict) -> pd.DataFrame:
    rows = {}
    for name, m in groups.items():
        g = df[m]
        per = g.assign(up=g["ret"] > 0, beat=g["excess"] > 0, big=g["ret"] >= BIG_RUN_UP).groupby("asof")[
            ["up", "beat", "big", "ret", "excess"]].mean().mean()
        rows[name] = {"per round": len(g) / df["asof"].nunique(), "rose %": per["up"] * 100,
                      "beat avg %": per["beat"] * 100, f"rose {BIG_RUN_UP:.0f}%+ %": per["big"] * 100,
                      "return %": per["ret"], "excess %": per["excess"],
                      "median %": g.groupby("asof")["ret"].median().mean(),
                      "worst 10% below": g.groupby("asof")["ret"].quantile(0.1).mean()}
    return pd.DataFrame(rows).T.round(2)


def report(df: pd.DataFrame, title: str) -> None:
    p, everything = df["picked"], pd.Series(True, index=df.index)
    top, rest = p & (df["quiet_rank"] <= TOP_N), p & (df["quiet_rank"] > TOP_N)
    print(f"\n{'=' * 78}\n  {title}: {df['asof'].nunique()} rounds, {len(df)} stock-rounds\n{'=' * 78}")
    print(group_table(df, {"All with earnings 30-180d": everything, "Picks": p, "Rejected": ~p,
                           f"Quietest {TOP_N}": top, "Other picks": rest}).to_string())
    diff = lambda a, b, col="excess": by_round(df, a, col) - by_round(df, b, col)
    print("\n  Average per round, percentage points [95% interval]")
    print(f"  Picks vs average stock           {ci(by_round(df, p, 'excess'))}")
    print(f"  Picks vs SPY                     {ci(by_round(df, p, 'vs_spy'))}")
    print(f"  Picks vs rejected                {ci(diff(p, ~p))}")
    print(f"  Quietest {TOP_N} vs other picks       {ci(diff(top, rest))}")
    print(f"  Picks vs rejected, thru earnings {ci(diff(p, ~p, 'excess_thru'))}")
    d = diff(p, ~p)
    print(f"  Rounds where picks beat rejected: {(d > 0).sum()} of {d.notna().sum()}")


def main():
    prices, added, earnings = load()
    days   = prices.index.to_series()
    rounds = [d for d in days.groupby(days.dt.to_period("M")).max()
              if pd.Timestamp(FIRST_ROUND) <= d <= pd.Timestamp(LAST_ROUND)]
    df, members = (pd.concat([run_round(prices, added, earnings, d, m) for d in rounds],
                             ignore_index=True) for m in (False, True))

    report(df, "ALL TICKERS")
    report(members, "ONLY STOCKS ALREADY IN THE S&P 500 AT THE TIME")

    print("\nEach reject reason vs picks (excess, percentage points)")
    p = df["picked"]
    for name, m in {"Run-up above max": df["run_up_pct"] > es.MAX_YTD_CHANGE_PCT,
                    "Run-up below min": df["run_up_pct"] < es.MIN_YTD_CHANGE_PCT,
                    "30-day above max": df["30d_change_pct"] > es.MAX_30D_CHANGE_PCT}.items():
        d = by_round(df, m, "excess") - by_round(df, p, "excess")
        print(f"  {name:<18} {m.sum() / len(rounds):5.0f}/round   {ci(d)}")

    print("\nBy year")
    year = df["asof"].dt.year
    print(pd.DataFrame({y: {
        "rounds": g["asof"].nunique(), "picks rose %": (g[g["picked"]]["ret"] > 0).mean() * 100,
        "picks excess": by_round(g, g["picked"], "excess").mean(),
        "rejected excess": by_round(g, ~g["picked"], "excess").mean(),
        f"quietest {TOP_N} excess": by_round(g, g["quiet_rank"] <= TOP_N, "excess").mean()}
        for y, g in df.groupby(year)}).T.round(2).to_string())
    df.to_csv(CACHE / "rounds.csv", index=False)


if __name__ == "__main__":
    main()
