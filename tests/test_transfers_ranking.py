import pandas as pd

from scouting import backtest as BT
from scouting import ranking as R
from scouting import transfers as T


def _val(rows):
    return pd.DataFrame(rows, columns=["player_id", "date", "market_value_in_eur", "current_club_id",
                                       "player_club_domestic_competition_id"]).assign(
        date=lambda d: pd.to_datetime(d.date))


def _p(ids):
    return pd.DataFrame({"player_id": ids, "date_of_birth": "2000-01-01", "position": "Midfield"})


def test_snapshot_ignores_future_valuations_and_stale_ones():
    v = _val([(1, "2024-01-10", 5e6, 10, "GB1"), (1, "2024-06-20", 9e6, 11, "GB1"),   # after the cut-off: ignored
              (2, "2020-01-01", 5e6, 10, "GB1")])                                     # far too old: ignored
    s = T.snapshot(v, _p([1, 2]), 2024)
    assert list(s.player_id) == [1] and s.market_value_in_eur.iat[0] == 5e6 and s.club_id.iat[0] == 10


def test_club_table_keeps_only_as_many_clubs_as_the_league_has_teams():
    rows = [(i * 100 + j, "2024-02-01", 1e6, i, "GB1") for i in range(25) for j in range(15 + (i % 3))]
    s = T.snapshot(_val(rows), _p([r[0] for r in rows]), 2024)
    assert len(T.club_table(s, 2024)) == 20
    assert T.league_size("FR1", 2023) == 20 and T.league_size("FR1", 2024) == 18


def test_label_uses_summer_window_and_exact_seller_buyer_pair():
    t = pd.DataFrame({"player_id": [1, 1, 2], "from_club_id": [10, 10, 10], "to_club_id": [20, 30, 20],
                      "transfer_date": pd.to_datetime(["2024-07-01", "2024-12-01", "2023-07-01"]), "transfer_fee": 0})
    f = pd.DataFrame({"player_id": [1, 1, 2], "seller_id": [10, 10, 10], "buyer_id": [20, 30, 20]})
    assert list(T.label(f, t, 2024)) == [True, False, False]       # winter move and wrong-year move are not positives


def _cands():
    return pd.DataFrame({"player_key": list("abcde"), "sim_pct": [1.0, 0.8, 0.6, 0.4, 0.2],
                         "feas_pct": [0.2, 0.4, 1.0, 0.8, 0.6]})


def test_score_weights_switch_factors_on_and_off():
    c = _cands()
    assert list(R.Engine.score(c, a=1, cw=0, ).player_key)[:2] == ["a", "b"]
    assert R.Engine.score(c, a=0, cw=1, ).player_key.iat[0] == "c"


def test_gate_is_a_hard_filter():
    c = _cands()
    assert set(R.Engine.score(c, a=1, cw=0, gate=0.3).player_key) == {"c", "d"}   # feasibility percentile >= 0.7


def test_random_hit_matches_hand_calculation():
    assert BT.random_hit(10, 1, 5) == 0.5
    assert abs(BT.random_hit(10, 2, 5) - (1 - (5 / 10) * (4 / 9))) < 1e-12
    assert BT.random_hit(10, 0, 5) == 0.0
