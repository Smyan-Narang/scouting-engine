"""End-to-end: matched player table -> role labels + similarity index.

Usage: python -m scouting.pipeline data/players_matched.csv data/players_roles.csv
(run with PYTHONPATH=src, or install the package)
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import features as F
from . import roles as R
from .similarity import neighbours

SEED = 0
CFG = {"basis": "p100t", "transform": "none", "scaler": "z", "corr_threshold": 0.90, "min_stability": 0.80}


@dataclass
class GroupModel:
    group: str
    players: pd.DataFrame
    space: F.FeatureSpace
    x: np.ndarray
    k: int
    labels: np.ndarray
    k_table: pd.DataFrame
    centers: np.ndarray
    soft: np.ndarray
    role_summary: pd.DataFrame = field(default_factory=pd.DataFrame)


def fit(df: pd.DataFrame, seed: int = SEED, n_boot: int = 15) -> dict[str, GroupModel]:
    """Fit one feature space and one role model per outfield position group."""
    df = df[F.eligible(df)].reset_index(drop=True)
    models = {}
    for g in F.OUTFIELD_GROUPS:
        d = df[df.pos_primary == g].reset_index(drop=True)
        raw = F.build_features(d, CFG["basis"])
        space, x = F.fit_space(raw, CFG["transform"], CFG["scaler"], CFG["corr_threshold"])
        table = R.select_k(x, range(3, 8), n_boot=n_boot, seed=seed)
        k = R.choose_k(table, CFG["min_stability"])
        km = R.fit_kmeans(x, k, seed)
        labels = km.labels_
        soft = R.soft_membership(x, km.cluster_centers_)
        models[g] = GroupModel(g, d, space, x, k, labels, table, km.cluster_centers_, soft,
                               R.describe_roles(x, labels, space.columns))
    return models


def find_similar(models: dict[str, GroupModel], player: str, n: int = 10, squad: str | None = None):
    """Players most similar to `player` (same position group). Euclidean distance in
    the standardised space; `why_alike` lists features where both are extreme in the
    same direction, `biggest_gap` the feature where they differ most."""
    for m in models.values():
        hit = m.players.index[m.players.Player.str.lower() == player.lower()]
        if squad is not None:
            hit = [i for i in hit if m.players.at[i, "main_squad"] == squad]
        if len(hit) > 1:
            raise ValueError(f"{player!r} is ambiguous, pass squad=: {m.players.loc[hit, 'main_squad'].tolist()}")
        if len(hit):
            meta = m.players[["Player", "main_squad", "Age", "Min"]].assign(role=m.labels)
            return neighbours(m.x, meta, hit[0], m.space.columns, n=n, metric="euclidean")
    raise KeyError(f"{player!r} not found among eligible outfield players")


def export(models: dict[str, GroupModel]) -> pd.DataFrame:
    parts = []
    for g, m in models.items():
        d = m.players[["player_key", "Player", "main_squad", "pos_primary", "Pos", "Min"]].copy()
        d["role_id"] = [f"{g}{lab}" for lab in m.labels]
        order = np.argsort(-m.soft, axis=1)
        d["role_2nd"] = [f"{g}{j}" for j in order[:, 1]]
        d["role_share"] = np.take_along_axis(m.soft, order[:, :1], axis=1).ravel().round(3)
        d["role_2nd_share"] = np.take_along_axis(m.soft, order[:, 1:2], axis=1).ravel().round(3)
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def main(src: str, dst: str) -> None:
    df = pd.read_csv(src)
    models = fit(df)
    out = export(models)
    out.to_csv(dst, index=False)
    for g, m in models.items():
        print(f"\n{g}: k={m.k}, {len(m.players)} players, {len(m.space.columns)} features")
        print(m.role_summary.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
