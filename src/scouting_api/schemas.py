"""Request and response models for the scouting API. The examples show up in /docs."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Mode = Literal["similar", "likely", "balanced"]


class RecommendParams(BaseModel):
    """Query parameters of GET /recommend."""

    player_key: str = Field(
        min_length=1,
        description="Departing player, from /players/search. Opaque string: URL-encode it (it contains `|`).",
        examples=["Cristian Romero|1998"])
    club_id: int = Field(description="Buying club, from /clubs.", examples=[148])
    mode: Mode = Field(
        "similar",
        description="similar = top feasible share, sorted by style similarity; "
                    "likely = sorted by feasibility only; balanced = similarity x feasibility.",
        examples=["similar"])
    n: int = Field(10, ge=1, le=50, description="Maximum number of results.", examples=[10])
    max_value_ratio: float | None = Field(
        None, gt=0, allow_inf_nan=False,
        description="Keep players worth at most this many times the departing player's value "
                    "(1.0 = nobody more expensive).",
        examples=[1.0])
    gate: float = Field(
        0.3, ge=0.05, le=1.0,
        description="Share of most feasible candidates kept. Only used when mode is `similar`.",
        examples=[0.3])


class Health(BaseModel):
    status: Literal["ok"] = "ok"
    players: int = Field(examples=[1458])
    clubs: int = Field(examples=[96])


class Club(BaseModel):
    club_id: int = Field(examples=[281])
    name: str = Field(examples=["Manchester City"])
    league: str = Field(description="GB1 Premier League, ES1 La Liga, IT1 Serie A, L1 Bundesliga, FR1 Ligue 1",
                        examples=["GB1"])


class Player(BaseModel):
    player_key: str = Field(examples=["Cristian Romero|1998"])
    name: str = Field(examples=["Cristian Romero"])
    squad: str = Field(examples=["Tottenham"])
    position: str = Field(examples=["DF"])
    age: int | None = Field(examples=[27])


class QueryPlayer(BaseModel):
    player_key: str = Field(examples=["Cristian Romero|1998"])
    name: str = Field(examples=["Cristian Romero"])
    position: str = Field(examples=["DF"])


class Buyer(BaseModel):
    club_id: int = Field(examples=[148])
    name: str = Field(examples=["Tottenham Hotspur"])


class Recommendation(BaseModel):
    rank: int = Field(examples=[1])
    player_key: str = Field(examples=["Mario Gila|2000"])
    name: str = Field(examples=["Mario Gila"])
    squad: str = Field(examples=["Lazio"])
    age: int | None = Field(examples=[23])
    similarity_percentile: float = Field(description="0.995 = more similar than 99.5% of this query's candidates",
                                         examples=[0.995])
    feasibility_percentile: float = Field(description="0.962 = more signable than 96.2% of this query's candidates",
                                          examples=[0.962])
    market_value_eur: int = Field(description="Transfermarkt estimate, not a transfer fee", examples=[28000000])
    value_vs_departed: float | None = Field(
        description="His value / the departing player's value. null if the departing player has no value.",
        examples=[0.56])


class RecommendResponse(BaseModel):
    query: QueryPlayer
    buyer: Buyer
    mode: Mode = Field(examples=["similar"])
    results: list[Recommendation]
    notes: list[str] = Field(examples=[["Percentiles are within this query's candidates, not absolute scores."]])


class Error(BaseModel):
    detail: str = Field(examples=["player_key not found: 'Nobody|1900'"])
