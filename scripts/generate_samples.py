"""Generate realistic Spotify-style streaming subscription datasets in data/samples/.

Creates:
- data/samples/spotify_churn_historical.csv (1,500 labeled rows, including an ID column
  and a post-event 'exit_survey_submitted' leakage column to showcase automatic auditing)
- data/samples/spotify_batch_test.csv       (25 active subscriber profiles for batch scoring)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"

PLAN_PRICES = {
    "Student": 5.99,
    "Individual": 11.99,
    "Duo": 16.99,
    "Family": 19.99,
}


def _simulate_spotify_rows(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    plans = rng.choice(
        ["Individual", "Family", "Duo", "Student"],
        size=n,
        p=[0.46, 0.24, 0.16, 0.14],
    )
    countries = rng.choice(
        ["US", "UK", "Germany", "France", "Brazil"],
        size=n,
        p=[0.34, 0.20, 0.18, 0.15, 0.13],
    )
    monthly_fee = np.array([PLAN_PRICES[p] for p in plans], dtype=float)
    months_subscribed = rng.integers(1, 61, size=n)
    days_since_last_play = np.clip(rng.exponential(scale=5.8, size=n).astype(int), 0, 29)
    minutes_streamed_30d = np.clip(
        (2100 - days_since_last_play * 62 + rng.normal(0, 520, size=n)).astype(int),
        0,
        4800,
    )
    skip_rate = np.clip(rng.beta(2.4, 5.5, size=n) + (days_since_last_play > 14) * 0.08, 0.03, 0.78).round(3)
    playlists_created = np.clip(
        (months_subscribed * 0.32 + rng.poisson(3.5, size=n)).astype(int),
        0,
        45,
    )
    payment_failures_90d = rng.choice([0, 1, 2, 3], size=n, p=[0.81, 0.12, 0.05, 0.02])
    offline_downloads = np.where(
        rng.uniform(0, 1, size=n) < (0.62 - 0.012 * days_since_last_play),
        "Yes",
        "No",
    )

    # Realistic streaming attrition log-odds (~22% overall churn rate)
    logit = (
        -0.85
        + 0.135 * days_since_last_play
        + 2.45 * (skip_rate - 0.30)
        + 1.05 * payment_failures_90d
        - 0.00055 * minutes_streamed_30d
        - 0.065 * playlists_created
        - 0.45 * (offline_downloads == "Yes")
        + 0.65 * (months_subscribed <= 3)
        - 0.55 * np.isin(plans, ["Family", "Duo"])
        + 0.25 * (countries == "Brazil")
    )
    probs = 1.0 / (1.0 + np.exp(-logit))
    cancelled_bin = (rng.uniform(0, 1, size=n) < probs).astype(int)

    # Post-event leakage column (only filled out during/after cancellation flow ~99.2% match)
    flip = rng.uniform(0, 1, size=n) < 0.008
    leak_bin = np.where(flip, 1 - cancelled_bin, cancelled_bin)

    return pd.DataFrame(
        {
            "subscriber_id": [f"SPT-{100001 + i}" for i in range(n)],
            "subscription_plan": plans,
            "country": countries,
            "monthly_fee": monthly_fee,
            "months_subscribed": months_subscribed,
            "minutes_streamed_30d": minutes_streamed_30d,
            "days_since_last_play": days_since_last_play,
            "skip_rate": skip_rate,
            "playlists_created": playlists_created,
            "payment_failures_90d": payment_failures_90d,
            "offline_downloads": offline_downloads,
            "exit_survey_submitted": np.where(leak_bin == 1, "Yes", "No"),
            "cancelled": np.where(cancelled_bin == 1, "Yes", "No"),
        }
    )


def generate_spotify_datasets(output_dir: Path = SAMPLES_DIR) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    hist_df = _simulate_spotify_rows(1500, seed=42)
    hist_path = output_dir / "spotify_churn_historical.csv"
    hist_df.to_csv(hist_path, index=False)

    batch_full = _simulate_spotify_rows(25, seed=99)
    batch_df = batch_full.drop(columns=["exit_survey_submitted", "cancelled"])
    batch_df["subscriber_id"] = [f"SPT-200{i+1:02d}" for i in range(len(batch_df))]
    batch_path = output_dir / "spotify_batch_test.csv"
    batch_df.to_csv(batch_path, index=False)

    churn_pct = (hist_df["cancelled"] == "Yes").mean() * 100
    print(f"Saved {hist_path} ({len(hist_df):,} rows, {churn_pct:.1f}% churn)")
    print(f"Saved {batch_path} ({len(batch_df):,} active subscriber rows)")
    return hist_path, batch_path


if __name__ == "__main__":
    generate_spotify_datasets()
