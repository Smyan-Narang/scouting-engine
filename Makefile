.PHONY: test lint data roles
test:        ; pytest -q
lint:        ; ruff check src tests
data:        ; PYTHONPATH=src python -m scouting.clean_stats data/players_data-2024_2025.csv data/players_2425.csv && PYTHONPATH=src python -m scouting.match data/players_2425.csv data/tm data/players_matched.csv data/match_review.csv data/manual_overrides.csv
roles:       ; PYTHONPATH=src python -m scouting.pipeline data/players_matched.csv data/players_roles.csv
backtest:   ; PYTHONPATH=src python -m scouting.backtest data/players_matched.csv data/tm
demo:       ; PYTHONPATH=src python -m scouting.ranking data/players_matched.csv data/tm "Cristian Romero|1998" Tottenham
