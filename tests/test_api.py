"""API tests. Most need the real data files and skip without them; the stub tests at the end always run."""
import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from scouting_api import app as A

ROMERO = "Cristian Romero|1998"


@pytest.fixture(scope="session")
def client():
    folder = A.data_dir()
    if missing := A.missing_files(folder):
        pytest.skip(f"data files missing in {folder}/: {', '.join(missing)} (get them from Smyan)")
    with TestClient(A.app) as c:          # entering the context runs startup, so the engine loads once
        yield c


@pytest.fixture(scope="session")
def spurs(client):
    return next(c["club_id"] for c in client.get("/clubs").json() if "Tottenham" in c["name"])


def _rec(client, club_id, **kw):
    return client.get("/recommend", params={"player_key": ROMERO, "club_id": club_id, **kw})


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "players": 1458, "clubs": 96}


def test_clubs(client):
    clubs = client.get("/clubs").json()
    assert len(clubs) == 96 and len({c["club_id"] for c in clubs}) == 96
    assert all(set(c) == {"club_id", "name", "league"} for c in clubs)
    assert {c["league"] for c in clubs} == {"GB1", "ES1", "IT1", "L1", "FR1"}


def test_search_romero_returns_three_different_keys(client):
    # the data has four Romeros, but Luka Romero played under 900 minutes, so he cannot be the query
    hits = client.get("/players/search", params={"q": "ROMERO"}).json()
    assert len({h["player_key"] for h in hits}) == len(hits) == 3
    assert ROMERO in {h["player_key"] for h in hits}
    assert set(hits[0]) == {"player_key", "name", "squad", "position", "age"}

def test_search_limit_and_no_match(client):
    assert len(client.get("/players/search", params={"q": "a", "limit": 3}).json()) == 3
    assert client.get("/players/search", params={"q": "zzzzzz"}).json() == []


def test_recommend_default(client, spurs):
    r = _rec(client, spurs)
    body = r.json()
    res = body["results"]
    assert r.status_code == 200 and body["mode"] == "similar"
    assert body["query"] == {"player_key": ROMERO, "name": "Cristian Romero", "position": "DF"}
    assert body["buyer"]["club_id"] == spurs
    assert [x["rank"] for x in res] == list(range(1, 11))
    assert all(0 <= x[k] <= 1 for x in res for k in ("similarity_percentile", "feasibility_percentile"))
    sims = [x["similarity_percentile"] for x in res]
    assert sims == sorted(sims, reverse=True)
    assert all(isinstance(x["market_value_eur"], int) and "score" not in x for x in res)


@pytest.mark.parametrize("mode", ["similar", "likely", "balanced"])
def test_every_mode_returns_data(client, spurs, mode):
    body = _rec(client, spurs, mode=mode).json()
    assert body["mode"] == mode and len(body["results"]) == 10


def test_max_value_ratio_removes_more_expensive_players(client, spurs):
    free = _rec(client, spurs, mode="likely", n=50).json()["results"]
    capped = _rec(client, spurs, mode="likely", n=50, max_value_ratio=1.0).json()["results"]
    assert capped and all(x["value_vs_departed"] <= 1.0 for x in capped)
    assert any(x["value_vs_departed"] > 1.0 for x in free)      # the filter had something to remove


def test_unknown_player_and_club_are_404(client, spurs):
    r = client.get("/recommend", params={"player_key": "Nobody|1900", "club_id": spurs})
    assert r.status_code == 404 and "not found" in r.json()["detail"]
    r = _rec(client, 999999999)
    assert r.status_code == 404 and "big-five" in r.json()["detail"]


def test_ineligible_players_are_404_with_the_reason(client, spurs):
    everyone = client.app.state.all_players
    keeper = everyone.index[everyone.pos_primary == "GK"][0]
    bench = everyone.index[(everyone.pos_primary != "GK") & (everyone.Min < 900)][0]
    for key, reason in ((keeper, "goalkeeper"), (bench, "minutes")):
        r = client.get("/recommend", params={"player_key": key, "club_id": spurs})
        assert r.status_code == 404 and "eligible pool" in r.json()["detail"] and reason in r.json()["detail"]


# --- stub engine: no data files needed, so these also run in CI ---

class StubEngine:
    """Same interface as ranking.Engine, with a departing player who has no market value."""

    def players(self):
        return pd.DataFrame({"player_key": ["José Gómez|1999", "B|2000"], "Player": ["José Gómez", "B"],
                             "main_squad": "X", "pos_primary": "DF", "Age": [25, np.nan]})

    def club_names(self):
        return pd.DataFrame({"club_id": [1], "name": ["Club"], "league": ["GB1"]})

    def departed_value(self, key):
        return float("nan")

    def recommend(self, key, club_id, n, mode, gate, max_value_ratio):
        r = pd.DataFrame({"player_key": ["B|2000"], "Player": ["B"], "main_squad": ["X"], "Age": [np.nan],
                          "score": [1.0], "sim_pct": [0.9], "feas_pct": [0.8], "market_value": [27999999.9999],
                          "value_vs_departed": [np.nan]})
        return r if max_value_ratio is None else r.iloc[:0]


@pytest.fixture
def stub():
    app = FastAPI()
    app.router.routes.extend(A.app.router.routes)
    df = pd.DataFrame({"player_key": ["José Gómez|1999", "B|2000", "Keeper|1990", "Bench|2004"],
                       "pos_primary": ["DF", "DF", "GK", "MF"], "Min": [2000, 2000, 3000, 120]})
    A.set_state(app, StubEngine(), df)
    return TestClient(app)


def test_stub_missing_values_become_null_with_a_note(stub):
    q = {"player_key": "José Gómez|1999", "club_id": 1}
    body = stub.get("/recommend", params=q).json()
    assert body["results"] == [{"rank": 1, "player_key": "B|2000", "name": "B", "squad": "X", "age": None,
                                "similarity_percentile": 0.9, "feasibility_percentile": 0.8,
                                "market_value_eur": 28000000, "value_vs_departed": None}]
    assert body["notes"] == [A.NOTE_PERCENTILES, A.NOTE_NO_VALUE]
    body = stub.get("/recommend", params={**q, "max_value_ratio": 1}).json()
    assert body["results"] == [] and A.NOTE_NO_VALUE_FILTER in body["notes"]


def test_stub_search_ignores_case_and_accents(stub):
    assert [h["name"] for h in stub.get("/players/search", params={"q": "GOMEZ"}).json()] == ["José Gómez"]


@pytest.mark.parametrize("key, club, text", [("Nobody|1900", 1, "not found"), ("Keeper|1990", 1, "goalkeeper"),
                                             ("Bench|2004", 1, "120 minutes"), ("B|2000", 2, "big-five")])
def test_stub_404s(stub, key, club, text):
    r = stub.get("/recommend", params={"player_key": key, "club_id": club})
    assert r.status_code == 404 and text in r.json()["detail"]


@pytest.mark.parametrize("bad", [{"mode": "best"}, {"n": 0}, {"n": 51}, {"gate": 0.01}, {"gate": 1.5},
                                 {"max_value_ratio": 0}, {"max_value_ratio": -1}, {"club_id": "abc"}])
def test_stub_out_of_range_params_are_422(stub, bad):
    r = stub.get("/recommend", params={"player_key": "B|2000", "club_id": 1, **bad})
    assert r.status_code == 422
