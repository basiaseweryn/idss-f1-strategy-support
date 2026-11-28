"""Emplacements des fichiers du module dqn_sim (un seul endroit a modifier)."""
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MODELS = REPO / "app" / "models"               # tout ce dont la page Streamlit a besoin
RACES = MODELS / "races.pkl"                    # courses nettoyees, rejouables (genere par simdata.py)
EXPERIMENTS = Path(__file__).resolve().parent / "experiments"
RUNS = EXPERIMENTS / "runs"                     # un dossier par entrainement DQN (best_model.zip, history.json)
RESULTS = EXPERIMENTS / "results"
LOGS = EXPERIMENTS / "logs"
for _p in (MODELS, RUNS, RESULTS, LOGS):
    _p.mkdir(parents=True, exist_ok=True)
