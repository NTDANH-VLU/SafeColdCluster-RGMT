"""Run the documented all-synthetic example, storing only aggregate outputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from safecoldcluster.experiment import run_chronological_demo


def main() -> None:
    parser = argparse.ArgumentParser(description="SafeColdCluster synthetic experiment")
    parser.add_argument("--output", type=Path, default=Path("results/demo"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    data = run_chronological_demo(seed=args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    csv_file = args.output / "evaluation.csv"
    data.to_csv(csv_file, index=False)
    metadata = {
        "dataset": "synthetic",
        "seed": args.seed,
        "rows": len(data),
        "experimental_status": "software smoke test; not a peer-reviewed performance claim",
        "metrics": ["test_selected_silhouette", "test_local_silhouette", "test_gain_over_local"],
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(data[["store_age_days_at_train", "n_target_train", "selected", "selection_reason", "test_selected_silhouette", "test_gain_over_local"]].to_string(index=False))
    print(f"Saved: {csv_file}")


if __name__ == "__main__":
    main()
