"""HTTP layer over the scouting engine. It only wraps scouting.ranking: no ranking logic lives here.

Run: PYTHONPATH=src uvicorn scouting_api.app:app --reload
Env: SCOUTING_DATA_DIR (default data), SCOUTING_YEAR (default 2025),
     CORS_ORIGINS (comma separated, default *)
"""
from __future__ import annotations

import os
import unicodedata
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware

from scouting import ranking as R
from scouting import transfers as T
from scouting.features import MIN_MINUTES

from . import schemas as S

DATA_FILES = ("players_matched.csv", "tm/players.csv", "tm/player_valuations.csv", "tm/transfers.csv")
NOTE_PERCENTILES = "Percentiles are within this query's candidates, not absolute scores."
NOTE_NO_VALUE = "The departing player has no recent market value, so value_vs_departed is null."
NOTE_NO_VALUE_FILTER = ("The departing player has no recent market value, so max_value_ratio cannot be "
                        "applied and nobody passes it. Remove max_value_ratio to see results.")


def data_dir() -> Path:
    return Path(os.getenv("SCOUTING_DATA_DIR", "data"))


def missing_files(folder: Path) -> list[str]:
    return [f for f in DATA_FILES if not (folder / f).is_file()]


def fold(text: str) -> str:
    """Lower case without accents, so 'martinez' finds 'Martínez'."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()


def set_state(app: FastAPI, engine, df: pd.DataFrame) -> None:
    """Keep the engine, plus lookup tables that never change after startup."""
    players = engine.players()
    app.state.engine = engine
    app.state.all_players = df.drop_duplicates("player_key").set_index("player_key")[["pos_primary", "Min"]]
    app.state.players = players.set_index("player_key", drop=False)
    app.state.search_names = players.Player.map(fold).to_numpy()
    app.state.clubs = engine.club_names().set_index("club_id", drop=False)


@asynccontextmanager
async def lifespan(app: FastAPI):
    folder = data_dir()
    if missing := missing_files(folder):
        raise RuntimeError(f"Missing in {folder.resolve()}: {', '.join(missing)}. "
                           "Get the data files from Smyan or set SCOUTING_DATA_DIR.")
    df = pd.read_csv(folder / "players_matched.csv")
    v, t, p = T.load_tm(str(folder / "tm"))
    set_state(app, R.Engine(df, v, p, t, year=int(os.getenv("SCOUTING_YEAR", "2025"))), df)
    yield


app = FastAPI(title="Scouting API", version="1.0.0", lifespan=lifespan,
              description="Ranks realistic, stylistically similar replacements for a departing player. "
                          "It does not claim to pick the single best replacement.")
app.add_middleware(CORSMiddleware, allow_methods=["GET"], allow_headers=["*"],
                   allow_origins=[o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()])


def _int_or_none(x) -> int | None:
    return None if pd.isna(x) else int(x)


def _find_player(state, key: str):
    """Row of an eligible player, or a 404 that says why there is none."""
    if key in state.players.index:
        return state.players.loc[key]
    if key not in state.all_players.index:
        raise HTTPException(404, f"player_key not found: {key!r}")
    row = state.all_players.loc[key]
    if row.pos_primary == "GK":
        why = "goalkeepers are not supported"
    elif row.Min < MIN_MINUTES:
        why = f"played {int(row.Min)} minutes, at least {MIN_MINUTES} are needed"
    else:
        why = "not enough data"
    raise HTTPException(404, f"player not in the eligible pool: {key!r} ({why})")


@app.get("/health")
def health(request: Request) -> S.Health:
    state = request.app.state
    return S.Health(players=len(state.players), clubs=len(state.clubs))


@app.get("/clubs")
def clubs(request: Request) -> list[S.Club]:
    """Every club that can be the buyer."""
    return [S.Club(club_id=c.club_id, name=c.name, league=c.league)
            for c in request.app.state.clubs.itertuples(index=False)]


@app.get("/players/search")
def search_players(
    request: Request,
    q: Annotated[str, Query(min_length=1, description="Part of the name; case and accents are ignored.",
                            examples=["romero"])],
    limit: Annotated[int, Query(ge=1, le=50, examples=[10])] = 10,
) -> list[S.Player]:
    """Eligible players by name. Names repeat, so let the user pick and send back `player_key`."""
    state = request.app.state
    needle = fold(q.strip())
    hits = state.players[[needle in name for name in state.search_names]].head(limit)
    return [S.Player(player_key=p.player_key, name=p.Player, squad=p.main_squad, position=p.pos_primary,
                     age=_int_or_none(p.Age)) for p in hits.itertuples(index=False)]


@app.get("/recommend", responses={404: {"model": S.Error, "description": "Unknown or ineligible player, or club"}})
def recommend(request: Request, params: Annotated[S.RecommendParams, Query()]) -> S.RecommendResponse:
    """Ranked replacements for a departing player at the buying club."""
    state = request.app.state
    player = _find_player(state, params.player_key)
    if params.club_id not in state.clubs.index:
        raise HTTPException(404, f"club_id {params.club_id} is not a big-five club")

    table = state.engine.recommend(params.player_key, params.club_id, n=params.n, mode=params.mode,
                                   gate=params.gate, max_value_ratio=params.max_value_ratio)
    notes = [NOTE_PERCENTILES]
    if pd.isna(state.engine.departed_value(params.player_key)):
        notes.append(NOTE_NO_VALUE if params.max_value_ratio is None else NOTE_NO_VALUE_FILTER)

    results = [
        S.Recommendation(
            rank=i, player_key=r.player_key, name=r.Player, squad=r.main_squad, age=_int_or_none(r.Age),
            similarity_percentile=r.sim_pct, feasibility_percentile=r.feas_pct,
            market_value_eur=round(r.market_value),
            value_vs_departed=None if pd.isna(r.value_vs_departed) else r.value_vs_departed)
        for i, r in enumerate(table.itertuples(index=False), start=1)
    ]
    return S.RecommendResponse(
        query=S.QueryPlayer(player_key=params.player_key, name=player.Player, position=player.pos_primary),
        buyer=S.Buyer(club_id=params.club_id, name=state.clubs.at[params.club_id, "name"]),
        mode=params.mode, results=results, notes=notes)
