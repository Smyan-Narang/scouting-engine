"""Feasibility: how likely is it that THIS buyer signs THIS player in a summer window?

Learned from real Big-5 summer moves 2017+ (positives) against all other (player, buyer)
pairs (negatives, sampled and re-weighted so the base rate stays correct). Features use
only Transfermarkt data from before each window. Gradient boosting beat logistic
regression on a time split (AUC .80 vs .73, validated on the 2024 window), because
feasibility depends on interactions: a EUR 30m player is easy for one buyer and
impossible for another.

The output is a PROBABILITY of being signed by that club, not a score of fit: it is
tiny for every pair (base rate about 0.16%), and what matters is how it ranks players.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from . import transfers as T

PARAMS = {"max_depth": 3, "learning_rate": 0.05, "max_iter": 300, "min_samples_leaf": 50,
          "l2_regularization": 1.0, "random_state": 0}


def training_frame(v, p, t, last_year: int, first_year: int = 2017) -> pd.DataFrame:
    """Windows first_year..last_year (last_year = the most recent window that has finished)."""
    return pd.concat([T.build_year(v, p, t, y) for y in range(first_year, last_year + 1)], ignore_index=True)


def fit(train: pd.DataFrame, params: dict | None = None) -> HistGradientBoostingClassifier:
    m = HistGradientBoostingClassifier(**(params or PARAMS))
    return m.fit(train[T.FEATURES], train.y, sample_weight=train.w)


def score_pairs(model, pairs: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(pairs[T.FEATURES])[:, 1]


def pairs_for_buyer(v, p, year: int, buyer_id: int):
    """All candidate players (at Big-5 clubs, not the buyer's own) as pairs for one buyer."""
    s = T.snapshot(v, p, year)
    clubs = T.club_table(s, year)
    if buyer_id not in clubs.index:
        raise KeyError(f"club {buyer_id} is not a Big-5 club in {year}")
    c = T.candidates(s, clubs)
    f = T.pair_frame(c, clubs, np.arange(len(c)), np.full(len(c), buyer_id))
    return f, clubs
