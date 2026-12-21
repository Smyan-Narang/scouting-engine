"""Final recommender: for a player a club is losing (the query) and the buying club, keep the
candidates the club can realistically sign, rank them by style similarity, and show
their price next to each name.

Similarity and feasibility are turned into percentiles among that query's candidates (1 = best),
because a similarity of 0.15-0.2 and a probability of about 0.001 have nothing in common. The
backtest also multiplies them (similarity^a x feasibility^c); an exponent of 0 leaves a factor out.

Hard rules (not weights): same position group as the query and not already at the buyer.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import feasibility as Fz
from . import pipeline as P
from . import transfers as T


class Engine:
    def __init__(self, df: pd.DataFrame, v, p, t, year: int, models=None, feas_model=None):
        self.year = year
        self.models = models or P.fit(df)
        train = Fz.training_frame(v, p, t, year - 1)
        self.feas_model = feas_model or Fz.fit(train)
        self.v, self.p = v, p
        s = T.snapshot(v, p, year)
        self.clubs = T.club_table(s, year)
        self.cand = T.candidates(s, self.clubs)
        self._feas: dict[int, pd.DataFrame] = {}

    def feasibility(self, buyer_id: int) -> pd.DataFrame:
        if buyer_id not in self._feas:
            if buyer_id not in self.clubs.index:
                raise KeyError(f"club {buyer_id} is not a Big-5 club in {self.year}")
            f = T.pair_frame(self.cand, self.clubs, np.arange(len(self.cand)),
                             np.full(len(self.cand), buyer_id))
            f["p_sign"] = Fz.score_pairs(self.feas_model, f)
            f["market_value"] = np.exp(f.logv)
            self._feas[buyer_id] = f.set_index("player_id")[["seller_id", "p_sign", "market_value"]]
        return self._feas[buyer_id]

    def locate(self, player_key: str):
        for g, m in self.models.items():
            hit = m.players.index[m.players.player_key == player_key]
            if len(hit):
                return g, m, int(hit[0])
        raise KeyError(player_key)

    def candidates(self, query_key: str, buyer_id: int) -> pd.DataFrame:
        """All same-group candidates with similarity and feasibility percentiles, and price."""
        _, m, qi = self.locate(query_key)
        d = np.sqrt(((m.x - m.x[qi]) ** 2).sum(axis=1))
        c = m.players[["player_key", "Player", "main_squad", "tm_player_id", "Age", "Min"]].copy()
        c["distance"] = d
        c["sim_pct"] = pd.Series(-d).rank(pct=True).to_numpy()
        c = c.drop(index=qi).merge(self.feasibility(buyer_id), left_on="tm_player_id", right_index=True, how="inner")
        c["feas_pct"] = c.p_sign.rank(pct=True)
        return c.reset_index(drop=True)

    @staticmethod
    def score(c: pd.DataFrame, a: float = 1.0, cw: float = 0.0, gate: float | None = None) -> pd.DataFrame:
        """gate=0.25 keeps only the 25% most feasible candidates before ranking."""
        if gate is not None:
            c = c[c.feas_pct >= 1 - gate]
        s = a * np.log(c.sim_pct.clip(lower=0.01)) + cw * np.log(c.feas_pct.clip(lower=0.01))
        out = c.assign(score=np.exp(s))
        return out.sort_values("score", ascending=False).reset_index(drop=True)

    def departed_value(self, query_key: str) -> float:
        """Transfermarkt value (EUR) of the player being replaced, from the same pre-window snapshot."""
        _, m, qi = self.locate(query_key)
        row = self.cand[self.cand.player_id == m.players.tm_player_id.iat[qi]]
        return float(np.exp(row.logv.iat[0])) if len(row) else float("nan")

    MODES = ("similar", "likely", "balanced")

    def recommend(self, query_key: str, buyer_id: int, n: int = 10, mode: str = "similar",
                  gate: float | None = 0.3, max_value_ratio: float | None = None) -> pd.DataFrame:
        """Ranked replacements for `query_key` at club `buyer_id`.

        mode="similar"  (default) keep the `gate` share (30%) most feasible, rank by style similarity.
        mode="likely"   rank by feasibility only: the most probable real signing (backtest hit@10 35%).
        mode="balanced" rank by similarity x feasibility, no gate.
        Price is shown, never scored. max_value_ratio=1.0 keeps only players valued at or below the
        departing player."""
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}")
        c = self.candidates(query_key, buyer_id)
        c["value_vs_departed"] = c.market_value / self.departed_value(query_key)
        if max_value_ratio is not None:
            c = c[c.value_vs_departed <= max_value_ratio]
        if mode == "similar":
            r = self.score(c, a=1.0, cw=0.0, gate=gate)
        elif mode == "likely":
            r = self.score(c, a=0.0, cw=1.0)
        else:
            r = self.score(c, a=1.0, cw=1.0)
        return r.head(n)[["player_key", "Player", "main_squad", "Age", "score", "sim_pct", "feas_pct",
                          "market_value", "value_vs_departed"]].reset_index(drop=True)

    def club_names(self) -> pd.DataFrame:
        """Big-5 clubs available as buyers: club_id, name, league code (GB1, ES1, IT1, L1, FR1)."""
        v = self.v
        nm = (v[v.current_club_id.isin(self.clubs.index)].sort_values("date")
              .drop_duplicates("current_club_id", keep="last").set_index("current_club_id").current_club_name)
        out = pd.DataFrame({"club_id": self.clubs.index, "name": nm.reindex(self.clubs.index).to_numpy(),
                            "league": self.clubs.comp.to_numpy()})
        return out.sort_values("name").reset_index(drop=True)

    def players(self) -> pd.DataFrame:
        """Players that can be used as the query (eligible outfield players): player_key (unique id),
        name, squad, position group, age."""
        parts = [m.players[["player_key", "Player", "main_squad", "pos_primary", "Age"]] for m in self.models.values()]
        return pd.concat(parts, ignore_index=True).sort_values("Player").reset_index(drop=True)


def club_id(engine: Engine, name: str) -> int:
    """Transfermarkt id of a Big-5 club from part of its name (e.g. 'Tottenham')."""
    cl = engine.club_names()
    hits = cl[cl.name.str.contains(name, case=False, regex=False)]
    if len(hits) != 1:
        raise ValueError(f"{name!r} matches {hits.name.tolist()}: be more specific")
    return int(hits.club_id.iat[0])


def main(matched_csv: str, tm_folder: str, player_key: str, club: str, year: int = 2025) -> None:
    """python -m scouting.ranking data/players_matched.csv data/tm "Cristian Romero|1998" Tottenham"""
    df = pd.read_csv(matched_csv)
    v, t, p = T.load_tm(tm_folder)
    engine = Engine(df, v, p, t, year)
    pd.set_option("display.width", 200)
    print(engine.recommend(player_key, club_id(engine, club), max_value_ratio=1.0).round(3).to_string(index=False))


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:5])
