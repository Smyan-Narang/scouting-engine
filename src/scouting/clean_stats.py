"""Clean the Big 5 FBref 2024/25 player file into one row per player.

Why this exists (found by auditing the raw file):
  * 77 of the 267 columns are exact copies of another column (suffix _stats_*).
  * 41 more share a NAME with an unrelated stat (e.g. 'Def 3rd' is tackles in
    the defensive third, 'Def 3rd_stats_possession' is touches there). Using
    them blindly silently mixes stats, so every column we keep is renamed.
  * One row per player-squad stint: 147 players moved mid-season and appear
    twice. Counting stats are summed and per-90 is recomputed from totals.
  * Name is not a key (two different 'Rodri', born 1996 and 2000).

Usage:
    python clean_stats.py RAW.csv OUT.csv
"""
import sys

import numpy as np
import pandas as pd

# raw column -> clean name. Every kept stat is a COUNT (summable across stints).
OUTFIELD_COUNTS = {
    "Gls": "goals", "Ast": "assists", "xG": "xg", "npxG": "npxg", "xAG": "xag",
    "Sh": "shots", "SoT": "shots_on_target",
    "KP": "key_passes", "PPA": "passes_into_box", "1/3": "passes_into_final_third",
    "CrsPA": "crosses_into_box", "PrgP": "prog_passes", "PrgC": "prog_carries",
    "PrgR": "prog_received", "Cmp": "passes_cmp", "Att": "passes_att",
    "TotDist": "pass_dist_total", "PrgDist": "pass_dist_prog",
    "Sw": "switches", "Crs": "crosses", "TB": "through_balls",
    "SCA": "sca", "GCA": "gca",
    "Tkl": "tackles", "TklW": "tackles_won",
    "Def 3rd": "tkl_def3rd", "Mid 3rd": "tkl_mid3rd", "Att 3rd": "tkl_att3rd",
    "Blocks_stats_defense": "blocks", "Int": "interceptions", "Clr": "clearances",
    "Err": "errors",
    "Touches": "touches", "Def Pen": "touches_def_pen", "Att Pen": "touches_att_pen",
    "Def 3rd_stats_possession": "touches_def3rd",
    "Mid 3rd_stats_possession": "touches_mid3rd",
    "Att 3rd_stats_possession": "touches_att3rd",
    "Att_stats_possession": "takeons_att", "Succ": "takeons_won",
    "Carries": "carries", "TotDist_stats_possession": "carry_dist",
    "PrgDist_stats_possession": "carry_dist_prog",
    "1/3_stats_possession": "carries_into_final_third", "CPA": "carries_into_box",
    "Mis": "miscontrols", "Dis": "dispossessed", "Rec": "receptions",
    "Fls": "fouls", "Fld_stats_misc": "fouls_drawn",
    "Off_stats_misc": "offsides", "Recov": "recoveries",
    "Won": "aerials_won", "Lost_stats_misc": "aerials_lost",
}
KEEPER_COUNTS = {
    "GA": "gk_goals_against", "SoTA": "gk_shots_faced", "Saves": "gk_saves",
    "CS": "gk_clean_sheets", "PSxG": "gk_psxg", "PKA": "gk_pk_faced",
    "PKsv": "gk_pk_saved", "Opp": "gk_crosses_faced", "Stp": "gk_crosses_stopped",
    "#OPA": "gk_sweeper_actions", "Att (GK)": "gk_long_passes_att",
    "Cmp_stats_keeper_adv": "gk_pass_cmp", "Att_stats_keeper_adv": "gk_pass_att",
}
# rates built from counts after summing (never averaged across stints)
RATES = {
    "pass_cmp_pct": ("passes_cmp", "passes_att"),
    "takeon_win_pct": ("takeons_won", "takeons_att"),
    "tackle_win_pct": ("tackles_won", "tackles"),
    "aerial_win_pct": ("aerials_won", ("aerials_won", "aerials_lost")),
    "shot_on_target_pct": ("shots_on_target", "shots"),
}
KEY = ["Player", "Born"]
# Two DIFFERENT players share name and birth year. Never merge their rows.
# (found in the audit: Vitinha, PSG, and Vitinha, Genoa, both born 2000)
NO_MERGE = {("Vitinha", 2000)}


def load_raw(path):
    return pd.read_csv(path, low_memory=False)


def drop_duplicate_columns(df):
    """Drop *_stats_* columns that are exact copies of their base column."""
    drop = []
    for c in df.columns:
        if "_stats_" not in c:
            continue
        base = c.split("_stats_")[0]
        if base in df.columns and df[c].fillna(-9e9).equals(df[base].fillna(-9e9)):
            drop.append(c)
    return df.drop(columns=drop + (["Rk"] if "Rk" in df.columns else []))


def clean_labels(df):
    out = df.copy()
    out["Comp"] = out["Comp"].str.replace(r"^[a-z]{2,3}\s+", "", regex=True)
    out["Nation"] = out["Nation"].str.split().str[-1]
    out["pos_primary"] = out["Pos"].str.split(",").str[0]
    return out


def merge_stints(df):
    """One row per (Player, Born). Born missing -> key on Player+Squad."""
    d = df.copy()
    base = d["Player"] + "|" + d["Born"].fillna(0).astype(int).astype(str)
    split = [(p, int(b)) in NO_MERGE if pd.notna(b) else False
             for p, b in zip(d["Player"], d["Born"])]
    d["_k"] = np.where(d["Born"].isna() | pd.Series(split, index=d.index),
                       base + "|" + d["Squad"], base)
    # main stint = the one with the most minutes (order of moves is NOT in the data)
    d = d.sort_values(["_k", "Min"], ascending=[True, False])
    cols = {**OUTFIELD_COUNTS, **KEEPER_COUNTS}
    cols = {k: v for k, v in cols.items() if k in d.columns}
    d = d.rename(columns=cols)
    num = list(cols.values()) + ["Min", "MP", "Starts"]
    agg = {c: "sum" for c in num}
    summed = d.groupby("_k", sort=False).agg(agg)
    first = d.groupby("_k", sort=False).first()[
        ["Player", "Born", "Nation", "Age", "pos_primary", "Pos", "Squad", "Comp"]]
    squads = d.groupby("_k", sort=False)["Squad"].agg(lambda s: " | ".join(s))
    out = first.join(summed)
    out = out.rename(columns={"Squad": "main_squad", "Comp": "main_comp"})
    out["all_squads"] = squads
    out["n_stints"] = d.groupby("_k", sort=False).size()
    out = out.reset_index(drop=True)
    out["player_key"] = out["Player"] + "|" + out["Born"].fillna(0).astype(int).astype(str)
    dup = out["player_key"].duplicated(keep=False)
    out.loc[dup, "player_key"] += "|" + out.loc[dup, "main_squad"]
    return out


def add_features(df, min_minutes=900):
    out = df.copy()
    n90 = out["Min"] / 90.0
    out["n90"] = n90
    base = [v for v in OUTFIELD_COUNTS.values() if v in out.columns]
    gk = [v for v in KEEPER_COUNTS.values() if v in out.columns]
    per90 = {f"{c}_p90": out[c] / n90.replace(0, np.nan) for c in base + gk}
    out = pd.concat([out, pd.DataFrame(per90)], axis=1)
    for name, (num, den) in RATES.items():
        need = [num] + (list(den) if isinstance(den, tuple) else [den])
        if not all(c in out.columns for c in need):
            continue  # column absent in this input; do not invent a rate
        d = out[list(den)].sum(axis=1) if isinstance(den, tuple) else out[den]
        out[name] = out[num] / d.replace(0, np.nan)
    out["eligible"] = out["Min"] >= min_minutes
    return out


def validate(df):
    """Hard checks. Raise instead of silently producing bad data."""
    assert df["player_key"].is_unique, "duplicate player_key after merge"
    assert (df["Min"] > 0).all(), "player with zero minutes"
    p90 = [c for c in df.columns if c.endswith("_p90")]
    el = df[df["eligible"]]
    assert not np.isinf(el[p90].to_numpy(dtype=float)).any(), "inf per-90"
    outf = [c for c in p90 if not c.startswith("gk_")]
    assert (el[outf].fillna(0) >= 0).all().all(), "negative per-90 count"
    assert el["xg_p90"].max() < 3, "xG/90 implausibly high"
    assert set(df["pos_primary"]) <= {"GK", "DF", "MF", "FW"}, "unknown position"
    return True


def main(raw_path, out_path):
    raw = load_raw(raw_path)
    n_raw = len(raw)
    df = clean_labels(drop_duplicate_columns(raw))
    df = add_features(merge_stints(df))
    validate(df)
    df.to_csv(out_path, index=False)
    print(f"raw rows {n_raw} -> players {len(df)} "
          f"(merged {int((df.n_stints > 1).sum())} multi-club players)")
    print("eligible (>=900 min) by primary position:")
    print(df[df.eligible].pos_primary.value_counts().to_string())
    return df


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
