import pandas as pd
import pytest
from test_features_roles import _players

from scouting import pipeline as P


def _df():
    parts = []
    for g, seed in (("DF", 1), ("MF", 2), ("FW", 3)):
        d = _players(80, seed); d["pos_primary"] = g; d["Pos"] = g
        d["Player"] = [f"{g}{i}" for i in range(len(d))]; d["main_squad"] = "X"
        d["Age"] = 25; d["player_key"] = d.Player; parts.append(d)
    return pd.concat(parts, ignore_index=True)


def test_fit_and_export_cover_every_eligible_player_once():
    m = P.fit(_df(), n_boot=3)
    out = P.export(m)
    assert len(out) == 240 and out.player_key.is_unique and out.role_id.notna().all()


def test_find_similar_and_errors():
    m = P.fit(_df(), n_boot=3)
    r = P.find_similar(m, "mf3", n=5)
    assert len(r) == 5 and "mf3" not in r.Player.str.lower().tolist()
    with pytest.raises(KeyError):
        P.find_similar(m, "nobody")
