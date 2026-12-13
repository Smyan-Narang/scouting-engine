"""Feature engineering for player roles and similarity.

Design (each choice was compared against alternatives on the 2024/25 data):

* Raw per-90 stats are dominated by ONE factor: how involved a player is in
  his team's play (touches, passes and carries correlate at about 0.96). So
  the style features are expressed per 100 touches and involvement is kept as
  a single `touches` feature. (Measured: this did not measurably reduce team
  clustering or change accuracy, so it is kept for interpretability only.)
* Defensive actions stay per 90 (we have no opponent-touch data to normalise by).
* Success rates are shrunk toward the league mean so a player with 10 take-ons
  cannot show an extreme 90% rate (empirical-Bayes shrinkage).
* Highly collinear features are pruned inside each position group so one family
  of stats (e.g. all passing volume) cannot dominate the distance.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer, RobustScaler, StandardScaler

MIN_MINUTES = 900
OUTFIELD_GROUPS = ("DF", "MF", "FW")

# name, raw columns that are summed, kind. kind: "style" = per 100 touches
# (per 90 if basis="p90"), "p90" = always per 90. Order = priority when pruning.
SPEC: list[tuple[str, list[str], str]] = [
    ("touches", ["touches"], "p90"),
    ("npxg", ["npxg"], "p90"),
    ("xag", ["xag"], "p90"),
    ("shots", ["shots"], "style"),
    ("key_passes", ["key_passes"], "style"),
    ("prog_passes", ["prog_passes"], "style"),
    ("passes_into_final_third", ["passes_into_final_third"], "style"),
    ("passes_into_box", ["passes_into_box"], "style"),
    ("through_balls", ["through_balls"], "style"),
    ("switches", ["switches"], "style"),
    ("crosses", ["crosses"], "style"),
    ("prog_carries", ["prog_carries"], "style"),
    ("carries_into_final_third", ["carries_into_final_third"], "style"),
    ("carries_into_box", ["carries_into_box"], "style"),
    ("takeons_att", ["takeons_att"], "style"),
    ("prog_received", ["prog_received"], "style"),
    ("ball_loss", ["miscontrols", "dispossessed"], "style"),
    ("touches_def3rd", ["touches_def3rd"], "style"),
    ("touches_att3rd", ["touches_att3rd"], "style"),
    ("touches_att_pen", ["touches_att_pen"], "style"),
    ("touches_def_pen", ["touches_def_pen"], "style"),
    ("tackles", ["tackles"], "p90"),
    ("interceptions", ["interceptions"], "p90"),
    ("blocks", ["blocks"], "p90"),
    ("clearances", ["clearances"], "p90"),
    ("recoveries", ["recoveries"], "p90"),
    ("aerials", ["aerials_won", "aerials_lost"], "p90"),
    ("tkl_att3rd", ["tkl_att3rd"], "p90"),
    ("fouls", ["fouls"], "p90"),
    ("fouls_drawn", ["fouls_drawn"], "p90"),
]

# name, successes, attempts-columns, prior strength k (pseudo-attempts)
RATES: list[tuple[str, list[str], list[str], float]] = [
    ("pass_cmp_pct", ["passes_cmp"], ["passes_att"], 100.0),
    ("takeon_win_pct", ["takeons_won"], ["takeons_att"], 15.0),
    ("aerial_win_pct", ["aerials_won"], ["aerials_won", "aerials_lost"], 15.0),
    ("tackle_win_pct", ["tackles_won"], ["tackles"], 10.0),
]


def eligible(df: pd.DataFrame, min_minutes: int = MIN_MINUTES) -> pd.Series:
    """Outfield players with enough minutes for per-90 rates to be meaningful."""
    return (df["Min"] >= min_minutes) & df["pos_primary"].isin(OUTFIELD_GROUPS)


def build_features(df: pd.DataFrame, basis: str = "p100t", rate_shrinkage: bool = True) -> pd.DataFrame:
    """Raw (untransformed) feature table, same index as `df`.

    basis="p100t": style features per 100 touches (default).
    basis="p90":   everything per 90 (used only as an experiment baseline).
    """
    if basis not in ("p100t", "p90"):
        raise ValueError(basis)
    n90 = df["Min"] / 90.0
    touches = df["touches"].replace(0, np.nan)
    out = {}
    for name, cols, kind in SPEC:
        num = df[cols].sum(axis=1)
        out[name] = num / (touches / 100.0) if (kind == "style" and basis == "p100t") else num / n90
    for name, succ, att, k in RATES:
        s, a = df[succ].sum(axis=1), df[att].sum(axis=1)
        if rate_shrinkage:
            prior = s.sum() / a.sum()
            out[name] = (s + k * prior) / (a + k)
        else:
            out[name] = s / a.replace(0, np.nan)
    return pd.DataFrame(out, index=df.index)


def _is_rate(col: str) -> bool:
    return col.endswith("_pct")


def prune_correlated(x: pd.DataFrame, threshold: float) -> list[str]:
    """Greedy: keep a feature unless it correlates above `threshold` with one
    already kept. SPEC order decides who survives."""
    corr = x.corr().abs()
    kept: list[str] = []
    for c in x.columns:
        if all(corr.loc[c, k] <= threshold for k in kept):
            kept.append(c)
    return kept


def _make_scaler(name: str):
    if name == "z":
        return StandardScaler()
    if name == "robust":
        return RobustScaler()
    if name == "rank":
        return QuantileTransformer(output_distribution="normal", n_quantiles=200, random_state=0)
    raise ValueError(name)


@dataclass
class FeatureSpace:
    """Fitted transform for one set of players (usually one position group)."""
    columns: list[str]
    transform: str
    scaler_name: str
    scaler: object

    def _pre(self, raw: pd.DataFrame) -> pd.DataFrame:
        x = raw[self.columns].copy()
        if self.transform == "log1p":
            for c in x.columns:
                if not _is_rate(c):
                    x[c] = np.log1p(x[c])
        return x

    def matrix(self, raw: pd.DataFrame) -> np.ndarray:
        return self.scaler.transform(self._pre(raw))


def fit_space(raw: pd.DataFrame, transform: str = "none", scaler: str = "z",
              corr_threshold: float = 0.90) -> tuple[FeatureSpace, np.ndarray]:
    """Fit transform + scaler on `raw` (one position group) and return (space, X)."""
    if transform not in ("none", "log1p"):
        raise ValueError(transform)
    x = raw.copy()
    if transform == "log1p":
        for c in x.columns:
            if not _is_rate(c):
                x[c] = np.log1p(x[c])
    cols = prune_correlated(x, corr_threshold) if corr_threshold < 1 else list(x.columns)
    sc = _make_scaler(scaler).fit(x[cols])
    space = FeatureSpace(cols, transform, scaler, sc)
    return space, sc.transform(x[cols])
