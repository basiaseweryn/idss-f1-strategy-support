"""
Model loading for the Streamlit page (or a script): a single entry point.

The files read are in app/models/:
  races.pkl                  cleaned replayable races (simdata.py)
  pace_nn.npz, pace_rf.pkl   the TWO pace simulators (neural network / Random Forest)
  pace_report.json           maximum tyre ages seen during training
  dqn_nn.zip, dqn_rf.zip     the DQN trained with each of the two simulators (see promote_models.py)
  dqn_<sim>_seed<k>.zip      all the seeds (vote for the confidence estimate); confidence_card.json (explain.py)
  model_card.json            which training run was selected, and its scores
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))      # dqn_sim modules are imported by name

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
        raise FileNotFoundError(f"{path} missing: run promote_models.py after training")
    return DQN.load(path, device="cpu")


def load_seeds(sim: str) -> list[DQN]:
    """All the DQN seeds of a simulator (they vote in the confidence estimate); [] if none were promoted."""
    return [DQN.load(p, device="cpu") for p in sorted(MODELS.glob(f"dqn_{sim}_seed*.zip"))]


def load_confidence_card() -> dict:
    p = MODELS / "confidence_card.json"
    return json.loads(p.read_text()) if p.exists() else {}


def load_card() -> dict:
    p = MODELS / "model_card.json"
    return json.loads(p.read_text()) if p.exists() else {}


def make_env(sim: str, split: str, races: list[dict] | None = None, seed: int = 0) -> ev.F1StrategyEnvV2:
    return ev.F1StrategyEnvV2(races or load_races(), load_pace(sim), split=split, seed=seed)
