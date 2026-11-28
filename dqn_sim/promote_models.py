"""
Copie dans app/models/ les DEUX DQN retenus (un par simulateur) et ecrit model_card.json.

    python promote_models.py --nn dqn_nn_rj_s1_s1 --rf dqn_rf_rj_s0_s0

La carte garde la trace de ce qui est charge par l'app : entrainement d'origine, hyperparametres, score de validation
du meilleur point (choisi sur la validation : legerement optimiste, le jeu de test sert a part, une seule fois).
"""
import argparse
import datetime
import json
import shutil

from paths import MODELS, RUNS


def card_for(run: str) -> dict:
    h = json.loads((RUNS / run / "history.json").read_text())
    best = min(h["history"], key=lambda m: m["final_pos"] + 50.0 * m["d_violations"] / m["n"])
    return dict(run=run, args=h["args"], temps_entrainement_s=h["elapsed_s"], meilleur_point_validation=best)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nn", required=True)
    ap.add_argument("--rf", required=True)
    a = ap.parse_args()
    card = {"date": datetime.date.today().isoformat()}
    for sim, run in (("nn", a.nn), ("rf", a.rf)):
        shutil.copy(RUNS / run / "best_model.zip", MODELS / f"dqn_{sim}.zip")
        card[sim] = card_for(run)
    (MODELS / "model_card.json").write_text(json.dumps(card, indent=1, ensure_ascii=False))
    print(json.dumps(card, indent=1, ensure_ascii=False))
