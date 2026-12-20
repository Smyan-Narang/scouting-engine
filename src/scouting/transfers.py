"""Transfer history -> (player, buying club) pairs, built ONLY from information that
existed before each summer window (no look-ahead).

Snapshot = every player's latest Transfermarkt valuation in the ~200 days up to 31 May.
Big-5 clubs that year = the N clubs with the most snapshot players in each league (N = number of teams
in the league that season). A cut-off like 'at least 12 players' let in 140-160 clubs, because
relegated clubs and clubs of loaned players linger in the snapshot.
A pair is positive if that player moved from his snapshot club to that buyer between
1 Jun and 15 Sep of the year. Loans cannot be told apart from permanent moves in this
dataset (there is no loan flag), so loan returns and loan moves count as moves.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BIG5 = ("GB1", "ES1", "IT1", "L1", "FR1")
POS_MAP = {"Defender": "DF", "Midfield": "MF", "Attack": "FW", "Goalkeeper": "GK"}
MAX_SNAPSHOT_AGE_DAYS = 270   # 200 days left 2023 with half the usual players (valuation update dates shift)
TOP_N = 15          # squad strength = mean log value of a club's 15 most valuable players
MIN_VALUE = 500_000

FEATURES = ["logv", "age", "age2", "seller_rank_pct", "seller_strength", "buyer_strength",
            "tier_gap", "rel_buyer", "rel_buyer_pos", "same_league"]


def load_tm(folder: str):
    v = pd.read_csv(f"{folder}/player_valuations.csv", parse_dates=["date"])
    t = pd.read_csv(f"{folder}/transfers.csv", parse_dates=["transfer_date"])
    p = pd.read_csv(f"{folder}/players.csv", usecols=["player_id", "date_of_birth", "position"])
    return v, t, p


def snapshot(v: pd.DataFrame, p: pd.DataFrame, year: int) -> pd.DataFrame:
    cut = pd.Timestamp(f"{year}-05-31")
    s = (v[(v.date <= cut) & (v.date > cut - pd.Timedelta(days=MAX_SNAPSHOT_AGE_DAYS))]
         .sort_values("date").groupby("player_id").tail(1))
    s = s[s.market_value_in_eur > 0].merge(p, on="player_id", how="left")
    s["age"] = (pd.Timestamp(f"{year}-06-30") - pd.to_datetime(s.date_of_birth)).dt.days / 365.25
    s["pos"] = s.position.map(POS_MAP)
    s["logv"] = np.log(s.market_value_in_eur)
    return s.rename(columns={"current_club_id": "club_id", "player_club_domestic_competition_id": "comp"})


def league_size(comp: str, year: int) -> int:
    if comp in ("GB1", "ES1", "IT1"):
        return 20
    if comp == "L1":
        return 18
    return 20 if year <= 2023 else 18      # Ligue 1 went from 20 to 18 teams in 2023/24


def club_table(s: pd.DataFrame, year: int) -> pd.DataFrame:
    b5 = s[s.comp.isin(BIG5)]
    n = b5.groupby(["comp", "club_id"]).size().reset_index(name="n")
    keep = pd.concat([g.nlargest(league_size(k, year), "n") for k, g in n.groupby("comp")]).club_id
    b5 = b5[b5.club_id.isin(keep)]
    g = b5.groupby("club_id")
    out = pd.DataFrame({"strength": g.logv.apply(lambda x: x.nlargest(TOP_N).mean()),
                        "comp": g.comp.agg(lambda x: x.mode().iat[0])})
    for pos in ("DF", "MF", "FW"):
        out[f"best_{pos}"] = b5[b5.pos == pos].groupby("club_id").logv.max()
    return out.fillna(out.min(numeric_only=True))


def candidates(s: pd.DataFrame, clubs: pd.DataFrame) -> pd.DataFrame:
    """Outfield players at a Big-5 club worth at least MIN_VALUE."""
    c = s[s.club_id.isin(clubs.index) & s.pos.isin(["DF", "MF", "FW"]) & (s.market_value_in_eur >= MIN_VALUE)
          & s.age.notna()].copy().reset_index(drop=True)
    c["seller_strength"] = c.club_id.map(clubs.strength)
    c["seller_rank_pct"] = c.groupby("club_id").logv.rank(pct=True)
    return c


def pair_frame(c: pd.DataFrame, clubs: pd.DataFrame, pi: np.ndarray, bj: np.ndarray) -> pd.DataFrame:
    """Features for pairs (candidate row pi[k], buyer club id bj[k])."""
    p = c.iloc[pi].reset_index(drop=True)
    b = clubs.loc[bj].reset_index(drop=True)
    f = pd.DataFrame({"player_id": p.player_id, "seller_id": p.club_id, "buyer_id": np.asarray(bj),
                      "pos": p.pos, "logv": p.logv, "age": p.age, "age2": p.age ** 2,
                      "seller_rank_pct": p.seller_rank_pct, "seller_strength": p.seller_strength,
                      "buyer_strength": b.strength, "same_league": (p.comp.values == b.comp.values).astype(float)})
    f["tier_gap"] = f.buyer_strength - f.seller_strength
    f["rel_buyer"] = f.logv - f.buyer_strength
    best = np.select([f.pos == "DF", f.pos == "MF"], [b.best_DF.values, b.best_MF.values], b.best_FW.values)
    f["rel_buyer_pos"] = f.logv - best
    return f[f.seller_id != f.buyer_id].reset_index(drop=True)


def moves(t: pd.DataFrame, year: int) -> pd.DataFrame:
    w = t[(t.transfer_date >= f"{year}-06-01") & (t.transfer_date <= f"{year}-09-15")]
    return w[["player_id", "from_club_id", "to_club_id", "transfer_fee"]]


def label(f: pd.DataFrame, t: pd.DataFrame, year: int) -> np.ndarray:
    m = moves(t, year).drop_duplicates(["player_id", "from_club_id", "to_club_id"])
    key = set(zip(m.player_id, m.from_club_id, m.to_club_id))
    return np.fromiter(((a, b, c) in key for a, b, c in zip(f.player_id, f.seller_id, f.buyer_id)),
                       dtype=bool, count=len(f))


def build_year(v, p, t, year: int, neg_rate: float = 0.05, seed: int = 0) -> pd.DataFrame:
    """All positives plus a random `neg_rate` share of negatives, with sample weights
    (negatives weigh 1/neg_rate) so base rates stay correct."""
    s = snapshot(v, p, year)
    clubs = club_table(s, year)
    c = candidates(s, clubs)
    rng = np.random.default_rng(seed + year)
    pi = np.repeat(np.arange(len(c)), len(clubs))
    bj = np.tile(clubs.index.to_numpy(), len(c))
    f = pair_frame(c, clubs, pi, bj)
    y = label(f, t, year)
    keep = y | (rng.random(len(f)) < neg_rate)
    f = f[keep].copy()
    f["y"] = y[keep]
    f["w"] = np.where(f.y, 1.0, 1.0 / neg_rate)
    f["year"] = year
    return f
