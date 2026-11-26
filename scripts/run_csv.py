"""Run one leakage-aware experiment on a private local CSV.

This command reads sensitive transactions locally and saves aggregate metrics
only. Never commit the input file or use it on an untrusted runner.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from safecoldcluster.data import validate_transactions
from safecoldcluster.experiment import evaluate_target


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate a target store against donor stores")
    p.add_argument("--input", type=Path, required=True, help="Private transaction CSV path")
    p.add_argument("--store-col", default="store_id")
    p.add_argument("--customer-col", default="customer_id")
    p.add_argument("--time-col", default="timestamp")
    p.add_argument("--amount-col", default="amount")
    p.add_argument("--target", required=True)
    p.add_argument("--donors", nargs="+", required=True)
    p.add_argument("--train-cutoff", required=True, help="ISO timestamp")
    p.add_argument("--validation-cutoff", required=True, help="ISO timestamp")
    p.add_argument("--test-cutoff", required=True, help="ISO timestamp")
    p.add_argument("--lookback-days", type=int, default=90)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 52, 62, 72, 82])
    p.add_argument("--output", type=Path, default=Path("results/private"))
    args = p.parse_args()
    raw = pd.read_csv(args.input)
    mapping = {
        args.store_col: "store_id",
        args.customer_col: "customer_id",
        args.time_col: "timestamp",
        args.amount_col: "amount",
    }
    if len(mapping) != 4:
        raise ValueError("CSV source columns must be distinct")
    tx = validate_transactions(raw.rename(columns=mapping))
    records = []
    for seed in args.seeds:
        result = evaluate_target(
            tx,
            target_store=args.target,
            source_stores=args.donors,
            train_cutoff=args.train_cutoff,
            validation_cutoff=args.validation_cutoff,
            test_cutoff=args.test_cutoff,
            lookback_days=args.lookback_days,
            k=args.k,
            seed=seed,
        )
        result["seed"] = seed
        records.append(result)
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(args.output / "evaluation.csv", index=False)
    meta = {
        "input_name": args.input.name,
        "target": args.target,
        "donors": args.donors,
        "train_cutoff": args.train_cutoff,
        "validation_cutoff": args.validation_cutoff,
        "test_cutoff": args.test_cutoff,
        "seeds": args.seeds,
        "notice": "Local exploratory evaluation; no customer-level data in output.",
    }
    (args.output / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(pd.DataFrame(records)[["seed", "selected", "selection_reason", "test_gain_over_local"]].to_string(index=False))
    print(f"Aggregate outputs saved to: {args.output}")


if __name__ == "__main__":
    main()
