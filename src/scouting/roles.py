"""Player roles: K-Means inside each position group, with k chosen on evidence."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score


def fit_kmeans(x: np.ndarray, k: int, seed: int = 0, n_init: int = 20) -> KMeans:
    return KMeans(n_clusters=k, init="k-means++", n_init=n_init, random_state=seed).fit(x)


def stability(x: np.ndarray, k: int, n_boot: int = 20, frac: float = 0.8, seed: int = 0) -> float:
    """Mean adjusted Rand index between the full-data clustering and clusterings
    fitted on random 80% subsamples (every player assigned to the nearest
    subsample centroid). 1 = identical roles every time, ~0 = arbitrary."""
    rng = np.random.default_rng(seed)
    ref = fit_kmeans(x, k, seed).labels_
    scores = []
    for b in range(n_boot):
        idx = rng.choice(len(x), size=int(frac * len(x)), replace=False)
        km = fit_kmeans(x[idx], k, seed + b + 1, n_init=5)
        scores.append(adjusted_rand_score(ref, km.predict(x)))
    return float(np.mean(scores))


def select_k(x: np.ndarray, ks=range(3, 11), n_boot: int = 20, seed: int = 0) -> pd.DataFrame:
    rows = []
    for k in ks:
        km = fit_kmeans(x, k, seed)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(x, km.labels_),
                     "stability_ari": stability(x, k, n_boot, seed=seed)})
    return pd.DataFrame(rows)


def describe_roles(x: np.ndarray, labels: np.ndarray, columns: list[str], top: int = 4) -> pd.DataFrame:
    """For each role: size and the features where its mean z-score is highest / lowest."""
    rows = []
    for lab in sorted(set(labels)):
        mean = pd.Series(x[labels == lab].mean(axis=0), index=columns).sort_values()
        rows.append({"role": int(lab), "size": int((labels == lab).sum()),
                     "high": ", ".join(f"{c} ({v:+.1f})" for c, v in mean.iloc[::-1].head(top).items()),
                     "low": ", ".join(f"{c} ({v:+.1f})" for c, v in mean.head(top).items())})
    return pd.DataFrame(rows)


def choose_k(table: pd.DataFrame, min_stability: float = 0.80) -> int:
    """Largest k whose bootstrap stability is still >= min_stability (finest roles
    that are reproducible). If none qualifies, the most stable k."""
    ok = table[table["stability_ari"] >= min_stability]
    return int(ok["k"].max()) if len(ok) else int(table.loc[table["stability_ari"].idxmax(), "k"])


def soft_membership(x: np.ndarray, centers: np.ndarray, m: float = 2.0) -> np.ndarray:
    """Fuzzy c-means membership of each row of x in each K-Means centre.

    u_ik = 1 / sum_j (d_ik / d_ij) ** (2 / (m - 1)); rows sum to 1. Uses the K-Means
    centres as they are, so hard labels (argmax) agree with K-Means. m > 1 controls
    softness (m -> 1 is hard assignment; the standard default is 2).
    """
    d = np.sqrt(((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2))
    d = np.maximum(d, 1e-12)                         # a point exactly on a centre
    inv = d ** (-2.0 / (m - 1.0))
    return inv / inv.sum(axis=1, keepdims=True)
