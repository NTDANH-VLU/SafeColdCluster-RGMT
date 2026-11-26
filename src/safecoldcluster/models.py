"""Common-space preprocessing and simple clustering candidates."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

FEATURES = ("recency", "frequency", "monetary")


def feature_matrix(snapshot) -> np.ndarray:
    missing = set(FEATURES) - set(snapshot.columns)
    if missing:
        raise ValueError(f"Missing RFM features: {sorted(missing)}")
    x = snapshot.loc[:, FEATURES].to_numpy(dtype=float)
    if x.ndim != 2 or x.shape[1] != 3:
        raise ValueError("Expected an (n, 3) RFM matrix")
    if not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("RFM values must be finite and nonnegative")
    return np.log1p(x)


@dataclass
class Candidate:
    name: str
    model: KMeans
    scaler: StandardScaler

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict(self.scaler.transform(x))


def fit_candidate(name: str, x: np.ndarray, scaler: StandardScaler, k: int, seed: int) -> Candidate:
    if len(x) < k:
        raise ValueError(f"Not enough observations for k={k}: {len(x)}")
    km = KMeans(n_clusters=k, n_init=10, random_state=seed)
    km.fit(scaler.transform(x))
    return Candidate(name=name, model=km, scaler=scaler)


def shared_scaler(source_matrices: dict[str, np.ndarray], target_train: np.ndarray) -> StandardScaler:
    """Fit one common feature space using donor plus target TRAIN observations only."""
    matrices = [x for x in source_matrices.values() if len(x)]
    if len(target_train):
        matrices.append(target_train)
    if not matrices:
        raise ValueError("No historical observations for scaling")
    return StandardScaler().fit(np.vstack(matrices))


def fit_candidates(
    source_matrices: dict[str, np.ndarray],
    target_train: np.ndarray,
    k: int = 3,
    seed: int = 42,
) -> dict[str, Candidate]:
    scaler = shared_scaler(source_matrices, target_train)
    result = {}
    if len(target_train) >= k:
        result["local"] = fit_candidate("local", target_train, scaler, k, seed)
    for name, x in sorted(source_matrices.items()):
        if len(x) >= k:
            result[f"donor:{name}"] = fit_candidate(f"donor:{name}", x, scaler, k, seed)
    nonempty = [v for v in source_matrices.values() if len(v)]
    if nonempty and sum(len(x) for x in nonempty) >= k:
        result["pooled_donor"] = fit_candidate("pooled_donor", np.vstack(nonempty), scaler, k, seed)
    if not result:
        raise ValueError("No candidate has enough training samples")
    return result
