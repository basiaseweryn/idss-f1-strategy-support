"""
Copies the selected DQNs into app/models/ and writes model_card.json.

    python promote_models.py --nn dqn_nn_rj_s0_s0 dqn_nn_rj_s1_s1 ... --rf dqn_rf_rj_s0_s0 dqn_rf_rj_s1_s1

For each simulator, all the given runs (seeds) are copied as dqn_<sim>_seed<k>.zip (they vote in the confidence
estimate, see explain.py) and the run with the best validation score is also copied as dqn_<sim>.zip: it is the
model that gives the recommendation.

The card records what the app loads: source training runs, hyperparameters, and the validation score of the best
checkpoint (selected on validation, so slightly optimistic; the test set is used separately, only once).
"""
import argparse
import datetime
import json
import shutil

from paths import MODELS, RUNS


def card_for(run: str) -> dict:
    h = json.loads((RUNS / run / "history.json").read_text())
    best = min(h["history"], key=lambda m: m["final_pos"] + 50.0 * m["d_violations"] / m["n"])
    score = best["final_pos"] + 50.0 * best["d_violations"] / best["n"]
    return dict(run=run, args=h["args"], temps_entrainement_s=h["elapsed_s"], meilleur_point_validation=best, score=score)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nn", nargs="+", required=True)
    ap.add_argument("--rf", nargs="+", required=True)
    a = ap.parse_args()
    card = {"date": datetime.date.today().isoformat()}
    for sim, runs in (("nn", a.nn), ("rf", a.rf)):
        cards = [card_for(r) for r in runs]
        best = min(range(len(runs)), key=lambda k: cards[k]["score"])
        for k, r in enumerate(runs):
            shutil.copy(RUNS / r / "best_model.zip", MODELS / f"dqn_{sim}_seed{k}.zip")
        shutil.copy(RUNS / runs[best] / "best_model.zip", MODELS / f"dqn_{sim}.zip")
        card[sim] = dict(cards[best], primary_seed=best, all_runs=runs,
                         all_scores=[round(c["score"], 3) for c in cards])
    (MODELS / "model_card.json").write_text(json.dumps(card, indent=1, ensure_ascii=False))
    print(json.dumps(card, indent=1, ensure_ascii=False))
