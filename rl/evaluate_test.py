"""
Final Holdout TEST-Split Evaluation (`18` Completely Untouched Races, 2021-2026).

Computes:
1) Overall Holdout TEST benchmark across all 6 strategies (with 95% Bootstrap CIs)
2) Paired two-sided permutation significance tests (p-values vs. Real F1 & Heuristic)
3) Slice Analysis: SC/VSC Races vs. Clean Green Races
4) Regulation Era-Transfer Breakdown: 2021-2025 (20-car era) vs. 2026 (22-car active-aero reset)
5) Deterministic Reproducibility Check (verifies 0.0000 variance across repeated runs)
6) Publication-ready comparison figure (`rl/artifacts/test_benchmark_comparison.png`)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from env import F1StrategyEnv, prepack_historical_episodes
from models import (
    BehavioralCloningNet,
    DuelingDQNNet,
    MaskableActorCriticNet,
    StrategyPolicySuite,
    make_fixed_heuristic_policy,
)
from simulator import (
    F1_POINTS,
    RL_CSV,
    SPLITS_CSV,
    STATE_FEATURES,
    EmpiricalSimulatorParams,
    calibrate_and_save_simulator_params,
)

RL_DIR = Path(__file__).resolve().parent
MODELS_DIR = RL_DIR / "models"
ARTIFACTS_DIR = RL_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


def run_per_trajectory_eval(
    sim: EmpiricalSimulatorParams,
    episodes: list[dict],
    policy_fn=None,
    replay_real_pits: bool = False,
) -> pd.DataFrame:
    """Runs deterministic historical replay and returns 1 row per (Year, GrandPrix, Driver) finisher."""
    env = F1StrategyEnv(sim, episodes, mode="historical", seed=12345)
    comp_to_act = {"SOFT": 1, "MEDIUM": 2, "HARD": 3, "INTERMEDIATE": 4, "WET": 5}
    rows = []

    for ep in episodes:
        has_sc_vsc = int(np.any((ep["inc_seq"] == 2) | (ep["inc_seq"] == 3)))
        has_rain = int(np.any(ep["rain_seq"] == 1))
        for drv in ep["finishers"]:
            obs, info = env.reset(options={"episode": ep, "driver": drv})
            real_pit_map = ep["drv_info"][drv].get("RealPitMap", {})
            real_finish_t = float(ep["drv_info"][drv]["RealFinishCumTime"])

            sc_pits = 0
            tot_pits = 0
            while True:
                mask = info["action_mask"]
                inc_now = int(env.inc_seq[env.lap])
                if replay_real_pits:
                    if env.lap in real_pit_map:
                        cand = comp_to_act.get(str(real_pit_map[env.lap]), 3)
                        a = cand if mask[cand] else (0 if mask[0] else int(np.flatnonzero(mask)[0]))
                    else:
                        a = 0 if mask[0] else int(np.flatnonzero(mask)[0])
                else:
                    a = int(policy_fn(obs, mask))
                    if not mask[a]:
                        a = 0 if mask[0] else int(np.flatnonzero(mask)[0])

                if a > 0:
                    tot_pits += 1
                    if inc_now in (2, 3):
                        sc_pits += 1

                obs, _, done, _, info = env.step(a)
                if done:
                    break

            fp = int(info["position"])
            pts = 0.0 if info["disqualified"] else F1_POINTS.get(fp, 0.0)
            rows.append(
                {
                    "Year": int(ep["meta"]["Year"]),
                    "GrandPrix": str(ep["meta"]["GrandPrix"]),
                    "Driver": str(drv),
                    "HasSCorVSC": has_sc_vsc,
                    "HasRain": has_rain,
                    "FinalPosition": fp,
                    "PositionsGained": int(info["positions_gained"]),
                    "Points": float(pts),
                    "CumTime": float(info["ego_cum_time"]),
                    "RealCumTime": real_finish_t,
                    "Stops": int(info["stops_done"]),
                    "SC_VSC_Pits": sc_pits,
                    "TotalPits": tot_pits,
                    "Disqualified": int(info["disqualified"]),
                }
            )
    return pd.DataFrame(rows)


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[i] = np.mean(values[idx])
    return float(np.mean(values)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_permutation_pvalue(diff_arr: np.ndarray, n_perm: int = 10000, seed: int = 42) -> float:
    """Exact two-sided paired sign-flip permutation test (zero scipy dependency)."""
    rng = np.random.default_rng(seed)
    obs_stat = abs(float(np.mean(diff_arr)))
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diff_arr)))
    perm_means = np.abs((signs * diff_arr[None, :]).mean(axis=1))
    return float((np.sum(perm_means >= obs_stat) + 1) / (n_perm + 1))


def summarize_table(per_model_dfs: dict[str, pd.DataFrame], real_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    real_pos = real_df["FinalPosition"].to_numpy(dtype=float)
    real_time = real_df["CumTime"].to_numpy(dtype=float)

    for name, mdf in per_model_dfs.items():
        pos_arr = mdf["FinalPosition"].to_numpy(dtype=float)
        pts_arr = mdf["Points"].to_numpy(dtype=float)
        dt_arr = mdf["CumTime"].to_numpy(dtype=float) - real_time

        p_mean, p_lo, p_hi = bootstrap_ci(pos_arr)
        pt_mean, pt_lo, pt_hi = bootstrap_ci(pts_arr)
        t_mean, t_lo, t_hi = bootstrap_ci(dt_arr)

        p_val_vs_real = paired_permutation_pvalue(pos_arr - real_pos) if name != "Real F1 Team Strategy (Replay)" else 1.0
        sc_share = 100.0 * mdf["SC_VSC_Pits"].sum() / max(1, mdf["TotalPits"].sum())

        rows.append(
            {
                "StrategyModel": name,
                "N": len(mdf),
                "MeanFinalPos": round(p_mean, 3),
                "Pos_CI95": f"[{p_lo:.2f}, {p_hi:.2f}]",
                "MeanPosGained": round(float(mdf["PositionsGained"].mean()), 3),
                "MeanPoints": round(pt_mean, 3),
                "Pts_CI95": f"[{pt_lo:.2f}, {pt_hi:.2f}]",
                "NetTimeVsReal_s": round(t_mean, 2),
                "Time_CI95": f"[{t_lo:+.1f}, {t_hi:+.1f}]",
                "MeanStops": round(float(mdf["Stops"].mean()), 2),
                "SC_VSC_PitShare_pct": round(sc_share, 1),
                "RuleD_pct": round(100.0 * (1.0 - mdf["Disqualified"].mean()), 1),
                "p_val_Pos_vs_Real": round(p_val_vs_real, 5),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True, warn_only=True)

    sim = calibrate_and_save_simulator_params(force_recompute=False)
    df = pd.read_csv(RL_CSV, low_memory=False)
    splits = pd.read_csv(SPLITS_CSV)

    test_episodes = prepack_historical_episodes(df, splits, "test", sim_params=sim)
    print(f"Loaded {len(test_episodes)} COMPLETELY UNTOUCHED Holdout TEST races.")

    bc = BehavioralCloningNet(len(STATE_FEATURES), 6, 128)
    bc.load_state_dict(torch.load(MODELS_DIR / "bc_policy.pt", weights_only=True))
    dqn = DuelingDQNNet(len(STATE_FEATURES), 6, 128)
    dqn.load_state_dict(torch.load(MODELS_DIR / "dueling_dqn.pt", weights_only=True))
    ppo = MaskableActorCriticNet(len(STATE_FEATURES), 6, 128)
    ppo.load_state_dict(torch.load(MODELS_DIR / "maskable_ppo.pt", weights_only=True))

    suite = StrategyPolicySuite(bc, dqn, ppo, bc_pit_threshold=0.28, ensemble_weights=(0.60, 0.30, 0.10))
    heuristic_fn = make_fixed_heuristic_policy(sim.feature_mean, sim.feature_std)

    model_specs = [
        ("Real F1 Team Strategy (Replay)", None, True),
        ("Fixed 1-Stop Heuristic (44% Lap)", heuristic_fn, False),
        ("Historical Behavioral Cloning (BC)", suite.bc_action, False),
        ("Masked Dueling Double-DQN", suite.dqn_action, False),
        ("Maskable PPO", suite.ppo_action, False),
        ("IDSS Multi-Model Consensus (DQN+PPO+BC)", suite.ensemble_action, False),
    ]

    per_model_dfs: dict[str, pd.DataFrame] = {}
    for lbl, fn, is_real in model_specs:
        per_model_dfs[lbl] = run_per_trajectory_eval(sim, test_episodes, policy_fn=fn, replay_real_pits=is_real)

    # Determinism check: re-run Maskable PPO a second time and verify bit-exact 0.0 difference
    ppo_check = run_per_trajectory_eval(sim, test_episodes, policy_fn=suite.ppo_action, replay_real_pits=False)
    max_diff = float(np.max(np.abs(per_model_dfs["Maskable PPO"]["CumTime"].to_numpy() - ppo_check["CumTime"].to_numpy())))
    assert max_diff == 0.0, f"Non-deterministic evaluation detected! max_diff={max_diff}"
    print(f"[Reproducibility Check] Bit-exact determinism verified across repeated TEST runs (max time diff = {max_diff:.6f}s).")

    real_df = per_model_dfs["Real F1 Team Strategy (Replay)"]
    overall_df = summarize_table(per_model_dfs, real_df)
    overall_df.to_csv(ARTIFACTS_DIR / "test_benchmark_results.csv", index=False)

    print("\n=== FINAL HOLDOUT TEST BENCHMARK (18 UNTOUCHED RACES) ===")
    print(overall_df.to_string(index=False))

    # Pairwise p-values: PPO & IDSS Consensus vs Fixed 1-Stop Heuristic
    heur_pos = per_model_dfs["Fixed 1-Stop Heuristic (44% Lap)"]["FinalPosition"].to_numpy(dtype=float)
    for m_name in ["Maskable PPO", "IDSS Multi-Model Consensus (DQN+PPO+BC)"]:
        m_pos = per_model_dfs[m_name]["FinalPosition"].to_numpy(dtype=float)
        p_h = paired_permutation_pvalue(m_pos - heur_pos)
        delta_h = float(np.mean(heur_pos - m_pos))
        print(f"  Paired test ({m_name} vs Fixed 1-Stop Heuristic): mean gain = {delta_h:+.3f} positions, p = {p_h:.5f}")

    # Slice & Era Breakdown
    slice_records = []
    slice_defs = [
        ("SC/VSC Races", lambda d: d["HasSCorVSC"] == 1),
        ("Clean Green Races", lambda d: d["HasSCorVSC"] == 0),
        ("Era 2021-2025 (20 Cars)", lambda d: d["Year"] <= 2025),
        ("Era 2026 (22 Cars Reset)", lambda d: d["Year"] == 2026),
    ]
    for s_name, mask_fn in slice_defs:
        sub_real = real_df[mask_fn(real_df)].reset_index(drop=True)
        if sub_real.empty:
            continue
        sub_dict = {k: v[mask_fn(v)].reset_index(drop=True) for k, v in per_model_dfs.items()}
        sdf = summarize_table(sub_dict, sub_real)
        sdf.insert(0, "Slice", s_name)
        slice_records.append(sdf)
        print(f"\n=== TEST SLICE: {s_name} (N={len(sub_real)}) ===")
        print(sdf[["StrategyModel", "MeanFinalPos", "MeanPoints", "NetTimeVsReal_s", "MeanStops", "SC_VSC_PitShare_pct", "p_val_Pos_vs_Real"]].to_string(index=False))

    all_slices_df = pd.concat(slice_records, ignore_index=True)
    all_slices_df.to_csv(ARTIFACTS_DIR / "test_era_slice_results.csv", index=False)

    # Publication-ready Holdout Test Plot (Mean Final Position with 95% Bootstrap CI + Net Race Time)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.0))
    short_names = ["Real F1\n(Replay)", "Fixed 1-Stop\nHeuristic", "Behavioral\nCloning (BC)", "Masked\nDueling DDQN", "Maskable\nPPO", "IDSS Consensus\n(PPO+DQN+BC)"]
    colors = ["#7f7f7f", "#ff7f0e", "#9467bd", "#1f77b4", "#2ca02c", "#d62728"]

    pos_means, pos_errs = [], []
    time_means, time_errs = [], []
    for name in [s[0] for s in model_specs]:
        mdf = per_model_dfs[name]
        pm, plo, phi = bootstrap_ci(mdf["FinalPosition"].to_numpy(dtype=float))
        pos_means.append(pm)
        pos_errs.append([[pm - plo], [phi - pm]])
        tm, tlo, thi = bootstrap_ci(mdf["CumTime"].to_numpy(dtype=float) - real_df["CumTime"].to_numpy(dtype=float))
        time_means.append(tm)
        time_errs.append([[tm - tlo], [thi - tm]])

    pos_err_arr = np.hstack(pos_errs)
    time_err_arr = np.hstack(time_errs)

    x_pos = np.arange(len(short_names))
    axes[0].bar(x_pos, pos_means, yerr=pos_err_arr, capsize=5, color=colors, alpha=0.88)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(short_names, fontsize=9)
    axes[0].set_ylabel("Mean Final Race Position (lower is better)")
    axes[0].set_title(f"Holdout TEST Set (18 Races, N={len(real_df)}): Final Position ± 95% CI", fontweight="bold")
    axes[0].set_ylim(7.0, 11.2)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    axes[1].bar(x_pos, time_means, yerr=time_err_arr, capsize=5, color=colors, alpha=0.88)
    axes[1].axhline(0.0, color="black", linewidth=1.0)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(short_names, fontsize=9)
    axes[1].set_ylabel("Net Race Time vs. Real F1 Strategy (s, negative = faster)")
    axes[1].set_title("Holdout TEST Set: Net Time Advantage vs. Real F1 ± 95% CI", fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "test_benchmark_comparison.png", dpi=180)
    plt.close(fig)
    print(f"\nSaved Holdout TEST plots & CSVs in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
