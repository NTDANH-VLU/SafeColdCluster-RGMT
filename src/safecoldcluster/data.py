"""Dataset contract, leakage-aware RFM snapshots and illustrative synthetic transactions."""
from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED = ("store_id", "customer_id", "timestamp", "amount")


def validate_transactions(frame: pd.DataFrame) -> pd.DataFrame:
    missing = set(REQUIRED).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if frame[list(REQUIRED)].isna().any().any():
        raise ValueError("Required transaction fields must not contain nulls")
    data = frame.loc[:, REQUIRED].copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True, errors="raise")
    data["amount"] = pd.to_numeric(data["amount"], errors="raise")
    if not np.isfinite(data["amount"].to_numpy()).all() or (data["amount"] < 0).any():
        raise ValueError("Transaction amounts must be finite and nonnegative")
    return data.sort_values("timestamp").reset_index(drop=True)


def make_rfm_snapshot(
    transactions: pd.DataFrame,
    store_id: str,
    cutoff: str | pd.Timestamp,
    lookback_days: int = 90,
) -> pd.DataFrame:
    """RFM at cutoff from past events only: [cutoff-lookback, cutoff).

    Returns one row per currently active customer. Missing/inactive customers are
    not silently imputed with zero transactions; this induces survivor selection
    and must be assessed in a scientific study.
    """
    if lookback_days < 1:
        raise ValueError("lookback_days must be positive")
    data = validate_transactions(transactions)
    end = pd.Timestamp(cutoff)
    end = end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC")
    start = end - pd.Timedelta(days=lookback_days)
    window = data.loc[
        (data["store_id"].astype(str) == str(store_id))
        & (data["timestamp"] >= start)
        & (data["timestamp"] < end)
    ]
    if window.empty:
        return pd.DataFrame(columns=["store_id", "customer_id", "recency", "frequency", "monetary"])
    agg = window.groupby("customer_id", sort=True).agg(
        last_purchase=("timestamp", "max"),
        frequency=("timestamp", "size"),
        monetary=("amount", "sum"),
    )
    agg["recency"] = ((end - agg["last_purchase"]).dt.total_seconds() / 86400).astype(float)
    out = agg[["recency", "frequency", "monetary"]].reset_index()
    out.insert(0, "store_id", str(store_id))
    return out


def synthetic_transactions(
    seed: int = 42,
    n_days: int = 510,
    customers_per_store: tuple[int, int, int] = (170, 155, 105),
    opening_offsets: tuple[int, int, int] = (0, 0, 300),
) -> pd.DataFrame:
    """Illustrative events; not a calibrated simulator of real businesses."""
    rng = np.random.default_rng(seed)
    origin = pd.Timestamp("2025-01-01", tz="UTC")
    rows = []
    for idx, (count, start) in enumerate(zip(customers_per_store, opening_offsets), 1):
        if start >= n_days:
            continue
        # Each customer has a persistent latent activity and spending propensity.
        habits = rng.choice(3, size=count, p=([0.55, 0.30, 0.15] if idx == 3 else [0.40, 0.40, 0.20]))
        rate = np.array([0.018, 0.045, 0.090])[habits]
        spend = np.array([42.0, 75.0, 128.0])[habits] * (1.12 if idx == 2 else 1.0)
        for customer in range(count):
            days = np.arange(start, n_days)
            active = rng.random(len(days)) < rate[customer]
            for day in days[active]:
                rows.append((
                    f"store_{idx}",
                    f"s{idx}_customer_{customer:04d}",
                    origin + pd.Timedelta(days=int(day)),
                    float(rng.lognormal(np.log(spend[customer]), 0.3)),
                ))
    return validate_transactions(pd.DataFrame(rows, columns=REQUIRED))
