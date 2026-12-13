"""Join the cleaned FBref 2024/25 table to Transfermarkt.

Rules (in order). A player is matched by the FIRST rule that fits:
  0. override   hand-checked rows in manual_overrides.csv (Player, Born, main_squad)
  1. exact   normalised name + birth year, unique candidate
  2. exact_big5   same, several candidates, exactly one was in a Big 5 club in Jun 2025
  3. fuzzy   same birth year AND same club as the FBref squad (club map learned from the
             exact matches), then name similarity inside that tiny pool
Anything else goes to the review file. Every match gets a sanity flag:
  big5_jun25   Transfermarkt had the player at a Big 5 club around June 2025
  no_val_jun25 matched, but no June-2025 valuation (cannot be used for value model)
  left_big5    right person, but he had left the Big 5 by June 2025 (loan out, transfer)

Usage:
    python match.py data/players_2425.csv data/tm data/players_matched.csv data/match_review.csv data/manual_overrides.csv
"""
import os
import re
import sys
import unicodedata

import numpy as np
import pandas as pd

BIG5 = {"GB1", "ES1", "IT1", "L1", "FR1"}
VAL_TARGET = pd.Timestamp("2025-06-30")
VAL_MAX_AGE_DAYS = 180
FUZZY_SINGLE_MIN = 60     # only one candidate left in that club + birth year
FUZZY_MULTI_MIN = 75      # several candidates: best must be this good ...
FUZZY_MARGIN = 10         # ... and beat the runner-up by this much


def norm(s):
    if pd.isna(s):
        return ""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-z ]", " ", s.lower())
    return " ".join(s.split())


def valuation_jun25(val):
    """Latest valuation on or before 2025-06-30 and not older than VAL_MAX_AGE_DAYS."""
    v = val.copy()
    v["d"] = pd.to_datetime(v["date"], errors="coerce")
    v = v[(v.d <= VAL_TARGET) & (v.d >= VAL_TARGET - pd.Timedelta(days=VAL_MAX_AGE_DAYS))]
    v = v.sort_values("d").groupby("player_id").tail(1)
    return v.rename(columns={
        "market_value_in_eur": "value_eur_jun25", "d": "val_date",
        "current_club_id": "club_id_jun25",
        "player_club_domestic_competition_id": "comp_jun25",
        "current_club_name": "club_name_jun25",
    })[["player_id", "value_eur_jun25", "val_date", "club_id_jun25",
        "comp_jun25", "club_name_jun25"]]


def prepare_tm(players, val):
    p = players.copy()
    p["_n"] = p["name"].map(norm)
    p["_y"] = pd.to_datetime(p["date_of_birth"], errors="coerce").dt.year
    p = p.merge(valuation_jun25(val), on="player_id", how="left")
    p["in_big5_jun25"] = p["comp_jun25"].isin(BIG5)
    return p


def squad_club_map(stats_exact, tm_idx):
    """FBref squad name -> Transfermarkt club id, by majority vote over exact matches."""
    rows = []
    for r in stats_exact.itertuples():
        if r.n_stints == 1 and r.tm_player_id in tm_idx.index:
            cid = tm_idx.at[r.tm_player_id, "club_id_jun25"]
            if pd.notna(cid):
                rows.append((r.main_squad, cid))
    df = pd.DataFrame(rows, columns=["squad", "cid"])
    return df.groupby("squad").cid.agg(lambda x: x.mode().iloc[0]).to_dict()


def match(stats, tm, overrides=None):
    from rapidfuzz import fuzz
    s = stats.copy()
    s["_n"] = s["Player"].map(norm)
    s["_y"] = s["Born"]
    s["tm_player_id"] = np.nan
    s["match_method"] = ""
    s["match_score"] = np.nan
    by_key = tm.groupby(["_n", "_y"])

    if overrides is not None:                       # phase 0: hand-checked overrides
        for o in overrides.itertuples():
            hit = s.index[(s.Player == o.Player) & (s.Born == o.Born)
                          & (s.main_squad == o.main_squad)]
            for i in hit:
                s.at[i, "tm_player_id"], s.at[i, "match_method"] = o.tm_player_id, "override"

    for i, r in s.iterrows():                       # phase 1: exact
        if s.at[i, "match_method"]:
            continue
        if pd.notna(r._y) and (r._n, r._y) in by_key.groups:
            c = by_key.get_group((r._n, r._y))
            if len(c) == 1:
                s.at[i, "tm_player_id"], s.at[i, "match_method"] = c.player_id.iloc[0], "exact"
            else:
                cb = c[c.in_big5_jun25]
                if len(cb) == 1:
                    s.at[i, "tm_player_id"], s.at[i, "match_method"] = cb.player_id.iloc[0], "exact_big5"

    tm_idx = tm.drop_duplicates("player_id").set_index("player_id")
    cmap = squad_club_map(s[s.match_method != ""], tm_idx)
    taken = set(s.tm_player_id.dropna())

    for i, r in s[s.match_method == ""].iterrows():  # phase 2: fuzzy inside club + year
        if pd.isna(r._y) or not r._n:
            continue
        clubs = {cmap[q] for q in str(r.all_squads).split(" | ") if q in cmap}
        if not clubs:
            continue
        cand = tm[(tm._y == r._y) & tm.club_id_jun25.isin(clubs)
                  & ~tm.player_id.isin(taken)]
        if cand.empty:
            continue
        sc = np.array([max(fuzz.token_set_ratio(r._n, x), fuzz.WRatio(r._n, x))
                       for x in cand["_n"]])
        order = np.argsort(-sc)
        best = sc[order[0]]
        second = sc[order[1]] if len(order) > 1 else -1e9
        ok = (len(cand) == 1 and best >= FUZZY_SINGLE_MIN) or \
             (len(cand) > 1 and best >= FUZZY_MULTI_MIN and best - second >= FUZZY_MARGIN)
        if ok:
            pid = cand.player_id.iloc[order[0]]
            s.at[i, "tm_player_id"], s.at[i, "match_method"] = pid, "fuzzy_club"
            s.at[i, "match_score"] = best
            taken.add(pid)
    return s


def attach_and_flag(s, tm):
    cols = ["player_id", "name", "position", "sub_position", "current_club_name",
            "value_eur_jun25", "val_date", "club_name_jun25", "comp_jun25",
            "in_big5_jun25"]
    m = s.merge(tm[cols].rename(columns={
        "player_id": "tm_player_id", "name": "tm_name",
        "position": "tm_position", "sub_position": "tm_sub_position",
        "current_club_name": "tm_current_club"}), on="tm_player_id", how="left")
    big5 = m["in_big5_jun25"].fillna(False).astype(bool)
    has_val = m["value_eur_jun25"].notna()
    matched = m["tm_player_id"].notna()
    m["in_big5_jun25"] = big5
    m["flag"] = np.select(
        [~matched, has_val & ~big5, ~has_val],
        ["unmatched", "left_big5", "no_val_jun25"], default="ok")
    return m


def run(stats_path, tm_dir, out_path, review_path, overrides_path=None):
    stats = pd.read_csv(stats_path)
    overrides = pd.read_csv(overrides_path) if overrides_path and os.path.exists(overrides_path) else None
    players = pd.read_csv(f"{tm_dir}/players.csv", low_memory=False)
    val = pd.read_csv(f"{tm_dir}/player_valuations.csv", low_memory=False)
    tm = prepare_tm(players, val)
    m = attach_and_flag(match(stats, tm, overrides), tm)
    m = m.drop(columns=["_n", "_y"])
    m.to_csv(out_path, index=False)
    review = m[(m.flag.isin(["unmatched", "no_val_jun25"])) | (m.match_method == "fuzzy_club")]
    review = review[review.eligible]
    review[["Player", "Born", "main_squad", "Min", "pos_primary", "match_method",
            "match_score", "tm_name", "club_name_jun25", "flag"]].to_csv(review_path, index=False)
    el = m[m.eligible]
    print(f"eligible players: {len(el)}")
    print(el.match_method.replace("", "none").value_counts().to_string())
    print("flags:", el.flag.value_counts().to_dict())
    usable = el[el.flag.isin(["ok", "left_big5"])]
    print(f"usable for value model (matched, has a Jun-2025 value): {len(usable)}")
    print("by position:", usable.pos_primary.value_counts().to_dict())
    return m


if __name__ == "__main__":
    run(*sys.argv[1:6])
