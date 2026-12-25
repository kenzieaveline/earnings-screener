"""
Earnings Run-Up Screener
=========================
Finds stocks that:
  1. Have upcoming earnings within a configurable window (default 30-180 days)
  2. Have NOT already had a big price run-up (YTD or trailing N-day change below threshold)
  3. Are pulled from a combined universe: S&P 500 + Russell 2000 (sample) + a curated AI/Tech list

This is a SCREENER, not a recommendation engine. It narrows hundreds of tickers down to
a shortlist worth manually researching (news, fundamentals, analyst sentiment) before
considering any trade.

RUN THIS LOCALLY (e.g. via Claude Code on your own machine) — it needs real internet
access to pull live data, which a sandboxed environment may not have.

Usage:
    python earnings_screener.py

Requires:
    pip install yfinance pandas requests
"""

import io
import time
import warnings
from datetime import datetime, timedelta

import pandas as pd
import requests
import yfinance as yf

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG — tweak these to change what counts as "unnoticed" and the time window
# ─────────────────────────────────────────────────────────────────────────────
MIN_DAYS_TO_EARNINGS = 30      # Don't bother with anything reporting sooner than this
MAX_DAYS_TO_EARNINGS = 180     # Don't look further out than this (~6 months)
MIN_YTD_CHANGE_PCT   = -15.0   # Exclude stocks that have already crashed hard YTD
MAX_YTD_CHANGE_PCT   = 30.0    # Exclude stocks that have already run up hard YTD
MIN_RUN_UP_DAYS      = 90      # Early in the year, apply the YTD limits to at least this many days
MAX_30D_CHANGE_PCT   = 15.0    # Also exclude anything that's spiked hard in the last 30 days
MIN_MARKET_CAP       = 300_000_000   # Skip illiquid micro caps below $300M
REQUEST_DELAY_SEC    = 0.3     # Be polite to Yahoo Finance — avoid getting rate limited

OUTPUT_CSV = "earnings_screener_results.csv"
TOP_N_TO_PRINT = 20           # Quietest matches shown in the terminal (the CSV has them all)


# ─────────────────────────────────────────────────────────────────────────────
# UNIVERSE — combined S&P 500 (sample) + Russell 2000 (sample) + AI/Tech focus
# ─────────────────────────────────────────────────────────────────────────────
# NOTE: Full S&P 500 and Russell 2000 lists are long. For a complete S&P 500 list,
# this script pulls live from Wikipedia. For Russell 2000, true full constituent
# lists are paywalled/licensed — we use a representative small/mid-cap sample
# focused on tech/AI-adjacent names instead, which fits your stated interest.
# You can freely edit AI_TECH_FOCUS_LIST below to add any tickers you want covered.

AI_TECH_FOCUS_LIST = [
    # AI / Semiconductors / Infrastructure (mix of large, mid, small cap)
    "SMCI", "ARM", "MRVL", "CRDO", "LITE", "ANET", "VRT", "MPWR",
    "ONTO", "LRCX", "KLAC", "ENTG", "COHR", "POWI", "ALAB", "ASTS",
    "RKLB", "IONQ", "QBTS", "RGTI", "SOUN", "BBAI", "AI", "PATH",
    "GTLB", "MNDY", "DDOG", "ESTC", "S", "CRWD", "ZS", "OKTA",
    "NET", "FSLY", "MDB", "TEAM", "HUBS", "BILL", "PCTY",
    "PD", "DOCN", "FROG", "APPN", "BRZE", "AMPL",
    "FN", "NPO", "BE", "PLUG", "FCEL", "CEG", "VST", "NRG",
    "TSEM", "DIOD", "SLAB", "SYNA", "SWKS", "MTSI", "AOSL",
]

def get_sp500_tickers() -> list[str]:
    """Pull live S&P 500 constituent list, trying sources in order."""
    sources = [
        (
            "GitHub datasets CSV",
            "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv",
            "csv",
        ),
        (
            "Wikipedia",
            "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
            "html",
        ),
    ]
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    for name, url, fmt in sources:
        try:
            resp = requests.get(url, headers=headers, timeout=15)
            resp.raise_for_status()
            if fmt == "csv":
                df = pd.read_csv(io.StringIO(resp.text))
            else:
                df = pd.read_html(io.StringIO(resp.text))[0]
            tickers = df["Symbol"].str.replace(".", "-", regex=False).tolist()
            print(f"[*] S&P 500 list fetched from {name} ({len(tickers)} tickers)")
            return tickers
        except Exception as e:
            print(f"[!] {name} failed ({e}), trying next source...")
    print("[!] All S&P 500 sources failed. Falling back to AI/Tech focus list only.")
    return []


def get_universe() -> list[str]:
    """Combine S&P 500 (live) + curated AI/Tech/small-cap focus list, deduplicated."""
    sp500 = get_sp500_tickers()
    combined = sorted(set(sp500) | set(AI_TECH_FOCUS_LIST))
    print(f"[*] Universe size: {len(combined)} tickers "
          f"({len(sp500)} from S&P 500 + {len(AI_TECH_FOCUS_LIST)} AI/Tech focus list, deduped)")
    return combined


# ─────────────────────────────────────────────────────────────────────────────
# CORE SCREENING LOGIC
# ─────────────────────────────────────────────────────────────────────────────
def days_until(date_obj) -> int | None:
    if date_obj is None:
        return None
    if isinstance(date_obj, (int, float)):
        date_obj = datetime.fromtimestamp(date_obj)
    today = datetime.now().date()
    target = date_obj.date() if hasattr(date_obj, "date") else date_obj
    return (target - today).days


# Tickers whose data could not be fetched, so failures aren't mistaken for "filtered out"
FETCH_ERRORS: list[str] = []


def price_changes(close: pd.Series, today: pd.Timestamp) -> dict | None:
    """
    Price changes (%) from a date-indexed close series.

    ytd    : from the last close of the previous year.
    run_up : same as ytd, but always covers at least MIN_RUN_UP_DAYS. YTD restarts
             at zero each January, which would make every stock look quiet; from
             April on the two are identical.
    d30    : from the nearest trading day on or before today - 30 days, matching
             pre_earnings_30d_momentum in the classifier.

    Stocks listed too recently for ytd or run_up use their first available close.
    """
    if close[close.index <= today - timedelta(days=30)].empty:
        return None

    def change_since(date: pd.Timestamp) -> float:
        before = close[close.index <= date]
        base = before.iloc[-1] if not before.empty else close.iloc[0]
        return (close.iloc[-1] / base - 1) * 100

    year_end = pd.Timestamp(today.year - 1, 12, 31)
    return {
        "ytd":    change_since(year_end),
        "run_up": change_since(min(year_end, today - timedelta(days=MIN_RUN_UP_DAYS))),
        "d30":    change_since(today - timedelta(days=30)),
    }


def screen_ticker(ticker: str) -> dict | None:
    """Fetch data for one ticker and return a result row if it passes all filters."""
    try:
        tk = yf.Ticker(ticker)
        info = tk.info

        market_cap = info.get("marketCap")
        if not market_cap:
            FETCH_ERRORS.append(ticker)
            return None
        if market_cap < MIN_MARKET_CAP:
            return None

        # Earnings date
        try:
            cal = tk.get_earnings_dates(limit=4)
            # yfinance returns nothing, rather than raising, when Yahoo rate-limits it
            if cal is None or cal.empty:
                FETCH_ERRORS.append(ticker)
                return None
            now_naive = datetime.now()
            future_dates = [
                d for d in cal.index
                if d.to_pydatetime().replace(tzinfo=None) > now_naive
            ]
            next_earnings = min(future_dates).to_pydatetime().replace(tzinfo=None) if future_dates else None
        except Exception:
            FETCH_ERRORS.append(ticker)
            return None

        if next_earnings is None:
            return None

        days_to_earn = days_until(next_earnings)
        if days_to_earn is None or not (MIN_DAYS_TO_EARNINGS <= days_to_earn <= MAX_DAYS_TO_EARNINGS):
            return None

        # Price history for YTD and 30-day change
        # (400 days always reaches back past the previous year-end)
        today = pd.Timestamp(datetime.now().date())
        hist = tk.history(start=(today - timedelta(days=400)).strftime("%Y-%m-%d"))
        hist = hist.dropna(subset=["Close"])
        if hist.empty:
            FETCH_ERRORS.append(ticker)
            return None
        close = hist["Close"]
        close.index = close.index.tz_localize(None).normalize()

        changes = price_changes(close, today)
        if changes is None:
            return None
        current_price = close.iloc[-1]

        if not (MIN_YTD_CHANGE_PCT <= changes["run_up"] <= MAX_YTD_CHANGE_PCT):
            return None
        if changes["d30"] > MAX_30D_CHANGE_PCT:
            return None

        return {
            "ticker": ticker,
            "name": info.get("shortName", ticker),
            "sector": info.get("sector", "Unknown"),
            "current_price": round(current_price, 2),
            "market_cap_b": round(market_cap / 1e9, 2),
            "next_earnings_date": next_earnings.strftime("%Y-%m-%d"),
            "days_to_earnings": days_to_earn,
            "ytd_change_pct": round(changes["ytd"], 1),
            "run_up_pct": round(changes["run_up"], 1),
            "30d_change_pct": round(changes["d30"], 1),
            "analyst_target": info.get("targetMeanPrice"),
            "analyst_recommendation": info.get("recommendationKey", "n/a"),
            "pe_ratio": info.get("trailingPE"),
        }

    except Exception:
        FETCH_ERRORS.append(ticker)
        return None


def compute_expected_move(ticker: str, earnings_date: str) -> float | None:
    """
    ATM straddle cost as % of current price, using the nearest options expiry
    after earnings_date. Returns None on any failure (no options, missing data, etc).
    """
    try:
        tk = yf.Ticker(ticker)

        hist = tk.history(period="5d")
        hist = hist.dropna(subset=["Close"])
        if hist.empty:
            return None
        current_price = float(hist["Close"].iloc[-1])
        if current_price <= 0:
            return None

        if isinstance(earnings_date, str):
            earnings_dt = datetime.strptime(earnings_date, "%Y-%m-%d").date()
        else:
            earnings_dt = earnings_date.date() if hasattr(earnings_date, "date") else earnings_date

        expirations = tk.options
        if not expirations:
            return None

        future_expiries = [
            e for e in expirations
            if datetime.strptime(e, "%Y-%m-%d").date() > earnings_dt
        ]
        if not future_expiries:
            return None

        # Walk expiries until we find one with enough overlapping strikes.
        # The nearest expiry is often a stub chain with 1–2 contracts and no puts.
        calls = puts = common_strikes = None
        for expiry in future_expiries:
            chain = tk.option_chain(expiry)
            c = chain.calls
            p = chain.puts
            if c.empty or p.empty:
                continue
            common = sorted(set(c["strike"].values) & set(p["strike"].values))
            if len(common) >= 5:
                calls, puts, common_strikes = c, p, common
                break

        if common_strikes is None:
            return None
        atm_strike = min(common_strikes, key=lambda s: abs(s - current_price))

        call_row = calls[calls["strike"] == atm_strike].iloc[0]
        put_row = puts[puts["strike"] == atm_strike].iloc[0]

        def mid_or_last(series):
            try:
                bid, ask = series["bid"], series["ask"]
                if pd.notna(bid) and pd.notna(ask) and float(bid) > 0 and float(ask) > 0:
                    return (float(bid) + float(ask)) / 2
            except (KeyError, TypeError, ValueError):
                pass
            try:
                last = series["lastPrice"]
                if pd.notna(last) and float(last) > 0:
                    return float(last)
            except (KeyError, TypeError, ValueError):
                pass
            return None

        call_premium = mid_or_last(call_row)
        put_premium = mid_or_last(put_row)
        if call_premium is None or put_premium is None:
            return None

        return round((call_premium + put_premium) / current_price * 100, 1)

    except Exception:
        return None


def rank_by_quietness(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add quiet_rank (1 = has moved least) and sort by it.

    Averages each stock's percentile for the size of its run-up (YTD, or
    90 days early in the year) and of its 30-day move, up or down. Ties go to the
    larger company. This orders the research list; it does not predict returns.
    """
    movement = (df["run_up_pct"].abs().rank(pct=True)
                + df["30d_change_pct"].abs().rank(pct=True)) / 2
    df = (df.assign(_movement=movement)
            .sort_values(["_movement", "market_cap_b"], ascending=[True, False])
            .drop(columns=["_movement", "quiet_rank"], errors="ignore")
            .reset_index(drop=True))
    df.insert(0, "quiet_rank", df.index + 1)
    return df


def run_screener():
    universe = get_universe()
    results = []

    print(f"\n[>] Screening {len(universe)} tickers -- this will take a while "
          f"(~{round(len(universe) * REQUEST_DELAY_SEC / 60, 1)} min minimum)...\n")

    for i, ticker in enumerate(universe, 1):
        if i % 25 == 0:
            print(f"   ...{i}/{len(universe)} checked, {len(results)} matches so far")
        row = screen_ticker(ticker)
        if row:
            results.append(row)
            print(f"   [MATCH] {ticker} -- earnings in {row['days_to_earnings']}d, "
                  f"run-up {row['run_up_pct']}%, 30d {row['30d_change_pct']}%")
        time.sleep(REQUEST_DELAY_SEC)

    if FETCH_ERRORS:
        print(f"\n[!] {len(FETCH_ERRORS)} tickers had missing data and were NOT screened "
              f"(rate-limited or delisted; try again later): "
              f"{', '.join(FETCH_ERRORS)}")

    if not results:
        print("\n[!] No matches found. Try loosening MAX_YTD_CHANGE_PCT or widening the earnings window.")
        return

    print(f"\n[>] Computing expected moves for {len(results)} shortlisted tickers...\n")
    for i, row in enumerate(results, 1):
        if i % 25 == 0:
            print(f"   ...{i}/{len(results)} expected moves computed")
        row["expected_move_pct"] = compute_expected_move(row["ticker"], row["next_earnings_date"])
        time.sleep(REQUEST_DELAY_SEC)

    df = rank_by_quietness(pd.DataFrame(results))
    df.to_csv(OUTPUT_CSV, index=False)

    print(f"\n[DONE] {len(df)} candidates saved to {OUTPUT_CSV}\n")
    print(f"Top {min(TOP_N_TO_PRINT, len(df))} quietest (least price movement so far):\n")
    print(df.head(TOP_N_TO_PRINT).to_string(index=False))
    print(
        "\n[!] REMINDER: This is a screener, not a recommendation. Each candidate still "
        "needs manual research -- read recent news, check why it's quiet, check the "
        "actual earnings estimate trend, before considering any position."
    )


if __name__ == "__main__":
    run_screener()
