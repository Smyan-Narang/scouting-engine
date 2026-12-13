import numpy as np
import pandas as pd

from scouting import clean_stats as cs


def _raw():
    return pd.DataFrame({
        "Rk": [1, 2, 3, 4],
        "Player": ["A", "A", "Rodri", "Rodri"],
        "Nation": ["eng ENG"] * 4,
        "Pos": ["FW", "MF,FW", "MF", "DF"],
        "Squad": ["X", "Y", "City", "Betis"],
        "Comp": ["eng Premier League", "fr Ligue 1", "eng Premier League", "es La Liga"],
        "Age": [24, 24, 28, 24],
        "Born": [2000.0, 2000.0, 1996.0, 2000.0],
        "MP": [10, 10, 5, 5], "Starts": [8, 8, 3, 3],
        "Min": [900, 450, 90, 90],
        "xG": [4.0, 2.0, 0.0, 0.0], "Gls": [3, 1, 0, 0], "Sh": [20, 10, 0, 0],
        "Sh_stats_gca": [5, 5, 0, 0],  # same name, different stat: must NOT be kept
    })


def test_labels_cleaned():
    d = cs.clean_labels(_raw())
    assert d.Comp.iloc[0] == "Premier League"
    assert d.Nation.iloc[0] == "ENG"
    assert d.pos_primary.iloc[1] == "MF"


def test_merge_sums_and_recomputes_per90():
    m = cs.merge_stints(cs.clean_labels(_raw()))
    a = m[m.Player == "A"].iloc[0]
    assert a.Min == 1350 and a.goals == 4 and a.shots == 30
    assert a.n_stints == 2 and a.main_squad == "X"          # most minutes
    f = cs.add_features(m)
    a = f[f.Player == "A"].iloc[0]
    assert np.isclose(a.xg_p90, 6.0 / (1350 / 90))          # from totals, not averaged


def test_same_name_different_birth_year_stay_separate():
    m = cs.merge_stints(cs.clean_labels(_raw()))
    assert (m.Player == "Rodri").sum() == 2
    assert m.player_key.is_unique


def test_missing_born_does_not_crash_or_merge_wrongly():
    r = _raw()
    r.loc[2, "Born"] = np.nan
    m = cs.merge_stints(cs.clean_labels(r))
    assert (m.Player == "Rodri").sum() == 2


def test_duplicate_columns_dropped_but_collisions_kept():
    r = _raw()
    r["Gls_stats_shooting"] = r["Gls"]                      # exact copy -> drop
    d = cs.drop_duplicate_columns(r)
    assert "Gls_stats_shooting" not in d.columns
    assert "Sh_stats_gca" in d.columns                      # different stat -> keep


def test_namesakes_on_no_merge_list_stay_separate():
    r = _raw().iloc[:2].copy()
    r["Player"] = "Vitinha"
    r["Born"] = 2000.0
    r["Squad"] = ["Genoa", "Paris S-G"]
    m = cs.merge_stints(cs.clean_labels(r))
    assert len(m) == 2 and m.player_key.is_unique
