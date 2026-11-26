"""Reproducible research prototype for cold-start cross-store clustering."""
from .data import make_rfm_snapshot, synthetic_transactions
from .experiment import evaluate_target, run_chronological_demo
from .transfer import select_source

__all__ = ["make_rfm_snapshot", "synthetic_transactions", "evaluate_target", "run_chronological_demo", "select_source"]
__version__ = "0.1.0"
