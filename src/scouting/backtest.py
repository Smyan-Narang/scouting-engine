"""Backtest on a finished transfer window.

A test case = a pool player D who LEFT buyer club B in the window, and the pool players
B SIGNED in the same position group. Query = D, buyer = B; we ask where B's real signing
ranks among all same-group candidates. The engine only sees data from before the window
(feasibility, fee and spend models are fit on earlier windows).

Limits: a club does not necessarily sign a like-for-like replacement, loans cannot be
told from permanent moves, and only players with 2024/25 Big-5 stats can appear.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import transfers as T


def build_cases(engine, t: pd.DataFrame, year: int) -> list[dict]:
    mv = T.moves(t, year).drop_duplicates(["player_id", "from_club_id", "to_club_id"])
    pool = {g: m.players for g, m in engine.models.items()}
    seller = engine.cand.set_index("player_id").club_id
    cases = []
    for g, pl in pool.items():
        pl = pl[pl.tm_player_id.isin(seller.index)].copy()
        pl["club_id"] = pl.tm_player_id.map(seller)
        gone = pl.merge(mv, left_on="tm_player_id", right_on="player_id")
        gone = gone[gone.from_club_id == gone.club_id]
        signed = pl.merge(mv, left_on="tm_player_id", right_on="player_id")
        for b in gone.from_club_id.unique():
            if b not in engine.clubs.index:
                continue
            targets = signed[(signed.to_club_id == b) & (signed.club_id != b)].player_key.tolist()
            if not targets:
                continue
            for _, d in gone[gone.from_club_id == b].iterrows():
                cases.append({"group": g, "query": d.player_key, "buyer": int(b), "targets": targets})
    return cases


def evaluate(engine, cases: list[dict], configs: dict[str, dict], ks=(5, 10, 20)) -> pd.DataFrame:
    """For each config: per-case rank of the best-ranked true signing (inf if absent)."""
    rows = []
    cache = {}
    for i, case in enumerate(cases):
        c = engine.candidates(case["query"], case["buyer"])
        cache[i] = c
    for name, cfg in configs.items():
        for i, case in enumerate(cases):
            c = cache[i]
            n_all = len(c)
            r = engine.score(c, **cfg)
            hit = np.where(r.player_key.isin(case["targets"]).to_numpy())[0]
            rank = hit[0] + 1 if len(hit) else np.inf
            s = int(c.player_key.isin(case["targets"]).sum())
            rows.append({"config": name, "case": i, "group": case["group"], "buyer": case["buyer"], "rank": rank,
                         "n_candidates": n_all, "n_targets": s})
    return pd.DataFrame(rows)


def random_hit(n: int, s: int, k: int) -> float:
    """Chance that at least one of s targets lands in a random top-k of n candidates."""
    if s <= 0 or n <= 0:
        return 0.0
    k = min(k, n)
    p = 1.0
    for j in range(s):
        p *= max(0.0, (n - k - j) / (n - j))
    return 1 - p


def summarise(res: pd.DataFrame, ks=(5, 10, 20), boots: int = 2000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = []
    cases = res["case"].unique()
    for name, g in res.groupby("config", sort=False):
        g = g.set_index("case").loc[cases]
        row = {"config": name, "cases": len(g)}
        for k in ks:
            hit = (g["rank"] <= k).to_numpy()
            rnd = np.array([random_hit(n, s, k) for n, s in zip(g.n_candidates, g.n_targets)])
            idx = rng.integers(0, len(g), (boots, len(g)))
            lo, hi = np.percentile(hit[idx].mean(1), [2.5, 97.5])
            row[f"hit@{k}"] = hit.mean()
            row[f"hit@{k} 95% CI"] = f"{lo:.2f}-{hi:.2f}"
            row[f"random@{k}"] = rnd.mean()
        out.append(row)
    return pd.DataFrame(out)


CONFIGS = {"random": None,
           "similarity only": {"a": 1, "cw": 0},
           "feasibility only": {"a": 0, "cw": 1},
           "similarity x feasibility": {"a": 1, "cw": 1}}


def main(matched_csv: str, tm_folder: str, year: int = 2025) -> None:
    """Reproduce the headline backtest table: python -m scouting.backtest data/players_matched.csv data/tm"""
    from .ranking import Engine
    df = pd.read_csv(matched_csv)
    v, t, p = T.load_tm(tm_folder)
    engine = Engine(df, v, p, t, year)
    cases = build_cases(engine, t, year)
    res = evaluate(engine, cases, {k: c for k, c in CONFIGS.items() if c})
    pd.set_option("display.width", 200)
    print(f"{len(cases)} cases, window {year}")
    print(summarise(res).round(3).to_string(index=False))


if __name__ == "__main__":
    import sys
    main(sys.argv[1], sys.argv[2])
