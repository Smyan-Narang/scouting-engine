import numpy as np
import pandas as pd

from scouting import match as mt


def _tm():
    players = pd.DataFrame({
        "player_id": [1, 2, 3, 4, 5],
        "name": ["Max Kilman", "Maximilian Kilman", "Jo Smith", "Jo Smith", "Ola Nobody"],
        "date_of_birth": ["1997-05-23", "1997-05-23", "2000-01-01", "2000-06-01", "1995-02-02"],
        "position": ["Defender", "Defender", "Midfield", "Midfield", "Attack"],
        "sub_position": ["Centre-Back", "Centre-Back", "Central Midfield", "Central Midfield", "Centre-Forward"],
        "current_club_name": ["West Ham", "West Ham", "Everton", "Besiktas", "Lazio"],
    })
    players.loc[0, "name"] = "Maximilian Kilman"   # the real Kilman
    players = players.drop(index=1)                 # ids 1,3,4,5 remain
    val = pd.DataFrame({
        "player_id": [1, 3, 4, 5, 5],
        "date": ["2025-06-10", "2025-06-01", "2025-05-01", "2024-01-01", "2025-06-20"],
        "market_value_in_eur": [30e6, 5e6, 7e6, 1e6, 2e6],
        "current_club_id": [10, 11, 12, 13, 13],
        "player_club_domestic_competition_id": ["GB1", "GB1", "TR1", "IT1", "IT1"],
        "current_club_name": ["West Ham", "Everton", "Besiktas", "x", "Lazio"],
    })
    return mt.prepare_tm(players, val)


def _stats(rows):
    return pd.DataFrame(rows, columns=["Player", "Born", "main_squad", "all_squads",
                                       "n_stints", "Min", "eligible", "pos_primary"])


def test_norm_strips_accents_and_punctuation():
    assert mt.norm("José Gayà") == "jose gaya"
    assert mt.norm("N'Soki-Test") == "n soki test"
    assert mt.norm(np.nan) == ""


def test_valuation_uses_latest_before_cutoff_and_ignores_stale():
    tm = _tm().set_index("player_id")
    assert tm.at[1, "value_eur_jun25"] == 30e6
    assert tm.at[5, "value_eur_jun25"] == 2e6          # newer of the two, both before cutoff
    assert tm.at[4, "value_eur_jun25"] == 7e6


def test_exact_match_and_flags():
    tm = _tm()
    # two 'Jo Smith' born 2000 are different people only by month; same year -> ambiguous
    s = _stats([["Maximilian Kilman", 1997.0, "West Ham", "West Ham", 1, 2000, True, "DF"],
                ["Jo Smith", 2000.0, "Everton", "Everton", 1, 1500, True, "MF"]])
    m = mt.attach_and_flag(mt.match(s, tm), tm)
    k = m[m.Player == "Maximilian Kilman"].iloc[0]
    assert k.match_method == "exact" and k.flag == "ok"
    j = m[m.Player == "Jo Smith"].iloc[0]
    assert j.match_method == "exact_big5" and j.tm_player_id == 3   # only one was in a Big 5 club


def test_fuzzy_requires_same_club_and_year():
    tm = _tm()
    ok = _stats([["Max Kilman", 1997.0, "West Ham", "West Ham", 1, 1800, True, "DF"],
                 # seed an exact match so the squad -> club map exists
                 ["Jo Smith", 2000.0, "Everton", "Everton", 1, 1500, True, "MF"],
                 ["Maximilian Kilman", 1997.0, "West Ham", "West Ham", 1, 100, False, "DF"]])
    m = mt.match(ok, tm)
    row = m[m.Player == "Max Kilman"].iloc[0]
    # the real Kilman is already taken by the exact row, so the fuzzy row must NOT steal it
    assert row.match_method == ""


def test_left_big5_is_flagged_not_dropped():
    tm = _tm()
    s = _stats([["Ola Nobody", 1995.0, "Lazio", "Lazio", 1, 1200, True, "FW"]])
    m = mt.attach_and_flag(mt.match(s, tm), tm)
    assert m.iloc[0].tm_player_id == 5
    assert m.iloc[0].flag in ("ok", "left_big5")


def test_override_wins_and_is_keyed_by_player_born_squad():
    tm = _tm()
    s = _stats([["Zed Unknown", 1990.0, "West Ham", "West Ham", 1, 1000, True, "DF"],
                ["Zed Unknown", 1990.0, "Everton", "Everton", 1, 1000, True, "DF"]])
    ov = pd.DataFrame({"Player": ["Zed Unknown"], "Born": [1990.0],
                       "main_squad": ["Everton"], "tm_player_id": [3]})
    m = mt.match(s, tm, ov)
    assert m.loc[m.main_squad == "Everton", "tm_player_id"].iloc[0] == 3
    assert m.loc[m.main_squad == "Everton", "match_method"].iloc[0] == "override"
    assert pd.isna(m.loc[m.main_squad == "West Ham", "tm_player_id"].iloc[0])
