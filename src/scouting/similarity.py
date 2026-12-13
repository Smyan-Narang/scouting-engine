"""Nearest-neighbour search over the standardised feature space, with an
explanation of WHY two players are alike (per-feature contribution)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def score_matrix(x: np.ndarray, metric: str = "cosine") -> np.ndarray:
    """Pairwise similarity (higher = more alike) for all rows of x."""
    if metric == "cosine":
        z = x / np.linalg.norm(x, axis=1, keepdims=True)
        return z @ z.T
    if metric == "pearson":  # cosine after removing each player's own average level = pure shape
        xc = x - x.mean(axis=1, keepdims=True)
        z = xc / np.linalg.norm(xc, axis=1, keepdims=True)
        return z @ z.T
    if metric == "euclidean":
        d = np.sqrt(((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=2))
        return 1.0 / (1.0 + d)
    raise ValueError(metric)


def neighbours(x: np.ndarray, meta: pd.DataFrame, query: int, columns: list[str],
               n: int = 10, metric: str = "cosine", explain: int = 3) -> pd.DataFrame:
    """Top-n most similar players to row `query`, each with the features that
    most drive the match (largest positive product of z-scores for cosine)."""
    S = score_matrix(x, metric)[query].copy()
    S[query] = -np.inf
    order = np.argsort(-S)[:n]
    rows = []
    for j in order:
        contrib = pd.Series(x[query] * x[j], index=columns).sort_values(ascending=False)
        rows.append({**meta.iloc[j].to_dict(), "similarity": float(S[j]),
                     "why_alike": ", ".join(contrib.head(explain).index),
                     "biggest_gap": (pd.Series(x[j] - x[query], index=columns).abs().idxmax())})
    return pd.DataFrame(rows)
