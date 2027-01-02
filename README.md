# Scouting engine: ranking transfer replacements

Given a player a club is losing and the buying club, the engine ranks players from Europe's
big-five leagues who (1) play in a similar style, (2) are realistic for that club to sign and
afford, and (3) are priced low for what they produce. Every ranking comes with the three
scores behind it.

    make demo     # Tottenham replacing Cristian Romero (EUR 50m)

| Player | Squad | Age | similarity | feasibility | market value | vs departed |
|---|---|---|---|---|---|---|
| Mario Gila | Lazio | 23 | 1.00 | .96 | EUR 28m | 0.56x |
| Lucas Beraldo | Paris S-G | 20 | .99 | .91 | EUR 25m | 0.50x |
| Facundo Medina | Lens | 25 | .99 | .84 | EUR 25m | 0.50x |

(similarity and feasibility are percentiles among that query's candidates; value filter: at most the departed player's value)

## Pipeline
1. **clean_stats / match**: FBref 2024/25 stats joined to Transfermarkt (exact name + birth year,
   then fuzzy match gated by club and year, plus 13 reviewed manual fixes).
2. **features / roles**: per-100-touches and per-90 stats, rates shrunk toward the league mean,
   correlated features pruned, z-scored. K-Means roles inside DF/MF/FW, k chosen by bootstrap
   stability, with soft membership for hybrid players.
3. **similarity**: Euclidean distance in that space, with the features that drive each match.
4. **transfers / feasibility**: every (player, buyer) pair in each summer window since 2017;
   gradient boosting predicts which pairs really happened, using only pre-window information.
5. **ranking**: keep the 30% most feasible candidates, rank by style similarity.
   Price is shown, not scored (Transfermarkt market value and its ratio to the departed player), and
   `max_value_ratio=1` keeps only players valued at or below him.
6. **backtest**: summer 2025, 287 real cases, models trained on earlier windows only.

## Backtest: where a club's real signing ranks (top 10 of ~400 candidates)
| ranking | hit@10 | 95% CI |
|---|---|---|
| random | 4.5% | |
| similarity only | 6.6% | 4-10 |
| **feasibility only** | **34.8%** | 29-41 |
| similarity x feasibility | 18.1% | 14-23 |

**Reading it honestly.** Feasibility predicts real signings far above chance. Style similarity
carries a small real signal (the signing is among the departed player's 20% most similar 42% of the
time vs 33% by chance). Clubs rarely sign like-for-like
replacements, so this test cannot say whether the recommended players are the *best*
replacements, only whether they are realistic. The default ranking therefore gates on feasibility
(validated) and orders by similarity, with price shown for the user to judge.

## Limits
One test window; only players with 2024/25 big-five stats; loans cannot be separated from permanent
moves; no wages, squad needs or point-in-time contract length.

## Run
    python -m pip install -r requirements.txt
    make test        # unit tests
    make backtest    # reproduces the table above
Data: put FBref `players_data-2024_2025.csv` and the Transfermarkt files
(`players.csv`, `player_valuations.csv`, `transfers.csv`) in `data/` and `data/tm/`. They are not
redistributed; download them yourself.

## Run the API
    python -m pip install -r requirements.txt -r requirements-api.txt
    PYTHONPATH=src uvicorn scouting_api.app:app --reload

Windows PowerShell: `$env:PYTHONPATH="src"; uvicorn scouting_api.app:app --reload`

Interactive docs: http://localhost:8000/docs. Find the club id in `/clubs` and the player key in
`/players/search` (URL-encode it: `|` is `%7C`), then:

    curl "localhost:8000/players/search?q=romero"
    curl "localhost:8000/recommend?player_key=Cristian%20Romero%7C1998&club_id=148"

Env vars: `SCOUTING_DATA_DIR` (default `data`), `SCOUTING_YEAR` (default `2025`), `CORS_ORIGINS`
(comma separated, default `*`). API tests that need the data files are skipped when they are missing.
