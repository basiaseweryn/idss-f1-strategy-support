"""
Chargement des modeles pour la page Streamlit (ou un script) : un seul point d'entree.

Les fichiers lus sont dans app/models/ :
  races.pkl                  courses nettoyees rejouables (simdata.py)
  pace_nn.npz, pace_rf.pkl   les DEUX simulateurs de rythme (reseau de neurones / Random Forest)
  pace_report.json           ages de pneu maximaux vus a l'entrainement
  dqn_nn.zip, dqn_rf.zip     le DQN entraine avec chacun des deux simulateurs (voir promote_models.py)
  model_card.json            quel entrainement a ete retenu, avec quels scores
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))      # les modules de dqn_sim s'importent par leur nom

import joblib                                                  # noqa: E402
from stable_baselines3 import DQN                              # noqa: E402

import env_v2 as ev                                            # noqa: E402
import pace_models as pm                                       # noqa: E402
from paths import MODELS, RACES                                # noqa: E402

SIM_LABELS = {"nn": "Neural network", "rf": "Random forest"}


def load_races() -> list[dict]:
    with open(RACES, "rb") as f:
        return pickle.load(f)


def load_pace(sim: str):
    return pm.NumpyMLP.load(MODELS / "pace_nn.npz") if sim == "nn" else _load_rf()


def _load_rf():
    rf = joblib.load(MODELS / "pace_rf.pkl")
    rf.n_jobs = 1
    return rf


def load_dqn(sim: str) -> DQN:
    path = MODELS / f"dqn_{sim}.zip"
    if not path.exists():
        raise FileNotFoundError(f"{path} manquant : lancer promote_models.py apres l'entrainement")
    return DQN.load(path, device="cpu")


def load_card() -> dict:
    p = MODELS / "model_card.json"
    return json.loads(p.read_text()) if p.exists() else {}


def make_env(sim: str, split: str, races: list[dict] | None = None, seed: int = 0) -> ev.F1StrategyEnvV2:
    return ev.F1StrategyEnvV2(races or load_races(), load_pace(sim), split=split, seed=seed)
