"""
Module 6 classifier training: beat vs not_beat (binary), time-based evaluation.
'meet' (5.4%) is folded into 'not_beat' since it's too rare to model separately.

Model A (core) : trailing_4q_beat_rate + pre_earnings_30d_momentum
Model B (rich) : + net_analyst_rating_change_90d + sector_momentum

Evaluation:
  1. Holdout: train on earnings before TEST_START, test on or after it.
  2. Walk-forward: for each year, train on all earlier years, test on that year.

A and B are compared on the SAME rows (those where all four features exist).
A reference score, each ticker's beat rate in the training period, shows how
much of the AUC is available from ticker identity alone.
Confidence intervals resample whole tickers, since rows within one are correlated.
"""

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

INPUT_CSV    = "earnings_history.csv"
FEATURES_A   = ["trailing_4q_beat_rate", "pre_earnings_30d_momentum"]
FEATURES_B   = ["trailing_4q_beat_rate", "pre_earnings_30d_momentum",
                 "net_analyst_rating_change_90d", "sector_momentum"]
RANDOM_STATE = 42
TEST_SIZE    = 0.20
N_CAL_BINS   = 4
TEST_START   = "2022-01-01"
FIRST_WALK_YEAR = 2018
N_BOOT       = 1000


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, features: list[str]) -> tuple:
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(train[features], train["y"])
    return model.predict_proba(test[features])[:, 1], model[-1].coef_[0]


def ticker_prior(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Each ticker's training-period beat rate (overall rate if unseen)."""
    rates = train.groupby("ticker")["y"].mean()
    return test["ticker"].map(rates).fillna(train["y"].mean()).to_numpy()


def bootstrap(test: pd.DataFrame, scores: dict) -> pd.DataFrame:
    """AUC of every score on the same ticker-level resamples."""
    rng    = np.random.default_rng(RANDOM_STATE)
    y      = test["y"].to_numpy()
    groups = list(test.groupby("ticker").indices.values())
    draws  = []
    for _ in range(N_BOOT):
        idx = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        if y[idx].min() == y[idx].max():
            continue
        draws.append({k: roc_auc_score(y[idx], v[idx]) for k, v in scores.items()})
    return pd.DataFrame(draws)


def ci(values: pd.Series) -> str:
    lo, hi = np.percentile(values, [2.5, 97.5])
    return f"[{lo:+.3f}, {hi:+.3f}]"


def report_holdout(df: pd.DataFrame, models: dict, title: str):
    train = df[df["earnings_date"] < TEST_START]
    test  = df[df["earnings_date"] >= TEST_START]
    y     = test["y"].to_numpy()

    print(f"\n{'='*70}\n  {title}\n{'='*70}")
    print(f"  Train: {len(train)} rows, {train['earnings_date'].min():%Y-%m-%d} to "
          f"{train['earnings_date'].max():%Y-%m-%d}, beat rate {train['y'].mean():.1%}")
    print(f"  Test : {len(test)} rows, {test['earnings_date'].min():%Y-%m-%d} to "
          f"{test['earnings_date'].max():%Y-%m-%d}, beat rate {test['y'].mean():.1%}")

    scores, coefs = {}, {}
    for name, features in models.items():
        scores[name], coefs[name] = fit_predict(train, test, features)
    scores["Ticker prior"] = ticker_prior(train, test)
    boot = bootstrap(test, scores)

    majority = int(train["y"].mean() >= 0.5)
    print(f"\n  Majority-class accuracy on test: {accuracy_score(y, np.full(len(y), majority)):.3f}")
    print(f"\n  {'Score':<14}{'AUC':>7}  {'95% CI':<18}{'Accuracy':>9}")
    for name, p in scores.items():
        print(f"  {name:<14}{roc_auc_score(y, p):>7.3f}  {ci(boot[name]):<18}"
              f"{accuracy_score(y, p >= 0.5):>9.3f}")

    names = list(models)
    pairs = [(b, a) for a, b in zip(names, names[1:])] + [(n, "Ticker prior") for n in names]
    print("\n  AUC differences:")
    for hi, lo in pairs:
        diff = roc_auc_score(y, scores[hi]) - roc_auc_score(y, scores[lo])
        print(f"    {hi} - {lo:<14}{diff:>+7.3f}  {ci(boot[hi] - boot[lo])}")

    for name, features in models.items():
        actual, pred = calibration_curve(y, scores[name], n_bins=N_CAL_BINS, strategy="quantile")
        print(f"\n  {name} calibration (predicted -> actual): "
              + ", ".join(f"{p:.2f}->{a:.2f}" for p, a in zip(pred, actual)))
        print("  Standardised coefficients: "
              + ", ".join(f"{f} {c:+.3f}" for f, c in zip(features, coefs[name])))


def report_walk_forward(df: pd.DataFrame, models: dict):
    print(f"\n{'='*70}\n  WALK-FORWARD (train on all earlier years; A and B on same rows)\n{'='*70}")
    year = df["earnings_date"].dt.year
    out  = []
    for test_year in range(FIRST_WALK_YEAR, year.max() + 1):
        train, test = df[year < test_year], df[year == test_year]
        if test["y"].nunique() < 2:
            continue
        rec = {"year": str(test_year), "n": len(test), "not_beat": int((test["y"] == 0).sum())}
        for name, features in models.items():
            rec[name] = roc_auc_score(test["y"], fit_predict(train, test, features)[0])
        rec["Ticker prior"] = roc_auc_score(test["y"], ticker_prior(train, test))
        out.append(rec)
    res = pd.DataFrame(out)
    print(res.to_string(index=False, float_format="%.3f"))
    cols = list(models) + ["Ticker prior"]
    print("  Mean AUC: " + ", ".join(f"{c} {res[c].mean():.3f}" for c in cols))


def report_random_reference(df: pd.DataFrame, models: dict):
    train, test = train_test_split(df, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df["y"])
    aucs = ", ".join(f"{n} {roc_auc_score(test['y'], fit_predict(train, test, f)[0]):.3f}"
                     for n, f in models.items())
    print(f"\n  Old random split, same rows, for reference only: {aucs}")


def main():
    df = pd.read_csv(INPUT_CSV, parse_dates=["earnings_date"])
    df["y"] = (df["beat_miss_meet"] == "beat").astype(int)
    complete = df.dropna(subset=FEATURES_B)
    both     = {"Model A": FEATURES_A, "Model B": FEATURES_B}

    report_holdout(df.dropna(subset=FEATURES_A), {"Model A": FEATURES_A}, "HOLDOUT: Model A, full dataset")
    report_holdout(complete, both, "HOLDOUT: Model A vs B, same rows")
    report_walk_forward(complete, both)
    report_random_reference(complete, both)


if __name__ == "__main__":
    main()
