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


def race_cluster_bootstrap_ci(
    values: np.ndarray,
    race_keys: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Cluster bootstrap resampling entire races (Year, GrandPrix) as independent units."""
    rng = np.random.default_rng(seed)
    unique_races = np.unique(race_keys)
    clusters = [values[race_keys == rk] for rk in unique_races]
    n_c = len(clusters)
    if n_c <= 1:
        m = float(np.mean(values))
        return m, m, m
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n_c, size=n_c)
        sample = np.concatenate([clusters[j] for j in idx])
        means[i] = float(np.mean(sample))
    return float(np.mean(values)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def race_cluster_permutation_pvalue(
    diff_arr: np.ndarray,
    race_keys: np.ndarray,
    n_perm: int = 10000,
    seed: int = 42,
) -> float:
    """Exact two-sided race-level cluster sign-flip permutation test."""
    rng = np.random.default_rng(seed)
    unique_races = np.unique(race_keys)
    race_means = np.array([float(np.mean(diff_arr[race_keys == rk])) for rk in unique_races], dtype=np.float64)
    if len(race_means) <= 1:
        return 1.0
    obs_stat = abs(float(np.mean(race_means)))
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(race_means)))
    perm_means = np.abs((signs * race_means[None, :]).mean(axis=1))
    return float((np.sum(perm_means >= obs_stat) + 1) / (n_perm + 1))


def fit_surrogate_policy_tree(
    sim: EmpiricalSimulatorParams,
    episodes: list[dict],
    policy_fn,
    max_depth: int = 4,
) -> tuple[float, float, str]:
    """
    Distills the RL policy into an interpretable depth-4 binary decision tree (Pit vs. Stay Out)
    using pure NumPy CART (zero DLL risk) and returns (overall_fidelity, pit_recall, readable_rules).
    """
    env = F1StrategyEnv(sim, episodes, mode="historical", seed=777)
    X_list, y_list = [], []
    for ep in episodes:
        for drv in ep["finishers"][:8]:
            obs, info = env.reset(options={"episode": ep, "driver": drv})
            while True:
                mask = info["action_mask"]
                raw = info["raw_state"]
                a = int(policy_fn(obs, mask))
                if not mask[a]:
                    a = 0 if mask[0] else int(np.flatnonzero(mask)[0])
                X_list.append(raw.copy())
                y_list.append(1 if a > 0 else 0)
                obs, _, done, _, info = env.step(a)
                if done:
                    break

    X = np.asarray(X_list, dtype=np.float64)
    y = np.asarray(y_list, dtype=int)
    n_pos = max(1, int(y.sum()))
    n_neg = max(1, len(y) - n_pos)
    weights = np.where(y == 1, len(y) / (2.0 * n_pos), len(y) / (2.0 * n_neg))

    def _build(idx: np.ndarray, depth: int):
        y_n = y[idx]
        p_pit = float(np.mean(y_n))
        pred = 1 if p_pit >= 0.5 else 0
        if depth >= max_depth or len(idx) < 40 or p_pit <= 0.01 or p_pit >= 0.99:
            return {"leaf": True, "pred": pred, "p_pit": p_pit, "n": len(idx)}

        w_n = weights[idx]
        w_tot = float(w_n.sum())
        p1 = float(w_n[y_n == 1].sum()) / w_tot
        parent_imp = 2.0 * p1 * (1.0 - p1)
        best = (0.0, -1, 0.0)
        for f in range(X.shape[1]):
            col = X[idx, f]
            qs = np.unique(np.quantile(col, [0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9]))
            for thr in qs:
                lm = col <= thr
                nl = int(lm.sum())
                nr = len(idx) - nl
                if nl < 20 or nr < 20:
                    continue
                wl = float(w_n[lm].sum())
                wr = w_tot - wl
                if wl <= 0 or wr <= 0:
                    continue
                p1l = float(w_n[lm & (y_n == 1)].sum()) / wl
                p1r = float(w_n[(~lm) & (y_n == 1)].sum()) / wr
                gain = w_tot * parent_imp - (wl * 2.0 * p1l * (1.0 - p1l) + wr * 2.0 * p1r * (1.0 - p1r))
                if gain > best[0]:
                    best = (gain, f, float(thr))

        if best[1] < 0 or best[0] <= 1e-6:
            return {"leaf": True, "pred": pred, "p_pit": p_pit, "n": len(idx)}
        _, f_best, thr_best = best
        lm = X[idx, f_best] <= thr_best
        return {
            "leaf": False,
            "feat": f_best,
            "thr": thr_best,
            "left": _build(idx[lm], depth + 1),
            "right": _build(idx[~lm], depth + 1),
        }

    tree = _build(np.arange(len(y)), 0)

    def _predict_one(node, row):
        while not node["leaf"]:
            node = node["left"] if row[node["feat"]] <= node["thr"] else node["right"]
        return node["pred"]

    preds = np.array([_predict_one(tree, X[i]) for i in range(len(X))], dtype=int)
    fidelity = float(np.mean(preds == y))
    pit_recall = float(np.mean(preds[y == 1] == 1)) if (y == 1).any() else 1.0

    lines: list[str] = []
    def _fmt(node, indent: str = ""):
        if node["leaf"]:
            lbl = "PIT" if node["pred"] == 1 else "STAY_OUT"
            lines.append(f"{indent}-> {lbl} (p_pit={node['p_pit']:.2f}, n={node['n']})")
            return
        fname = STATE_FEATURES[node["feat"]]
        lines.append(f"{indent}IF {fname} <= {node['thr']:.2f}:")
        _fmt(node["left"], indent + "  ")
        lines.append(f"{indent}ELSE ({fname} > {node['thr']:.2f}):")
        _fmt(node["right"], indent + "  ")

    _fmt(tree)
    return fidelity, pit_recall, "\n".join(lines)


def summarize_table(per_model_dfs: dict[str, pd.DataFrame], real_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    real_pos = real_df["FinalPosition"].to_numpy(dtype=float)
    real_time = real_df["CumTime"].to_numpy(dtype=float)
    race_keys = (real_df["Year"].astype(str) + "_" + real_df["GrandPrix"].astype(str)).to_numpy()

    for name, mdf in per_model_dfs.items():
        pos_arr = mdf["FinalPosition"].to_numpy(dtype=float)
        pts_arr = mdf["Points"].to_numpy(dtype=float)
        dt_arr = mdf["CumTime"].to_numpy(dtype=float) - real_time

        p_mean, p_lo, p_hi = race_cluster_bootstrap_ci(pos_arr, race_keys)
        pt_mean, pt_lo, pt_hi = race_cluster_bootstrap_ci(pts_arr, race_keys)
        t_mean, t_lo, t_hi = race_cluster_bootstrap_ci(dt_arr, race_keys)

        p_val_driver = paired_permutation_pvalue(pos_arr - real_pos) if name != "Real F1 Team Strategy (Replay)" else 1.0
        p_val_cluster = race_cluster_permutation_pvalue(pos_arr - real_pos, race_keys) if name != "Real F1 Team Strategy (Replay)" else 1.0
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
                "p_val_Cluster_vs_Real": round(p_val_cluster, 5),
                "p_val_Driver_vs_Real": round(p_val_driver, 5),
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

    # Pairwise cluster & driver p-values: DDQN, PPO & Consensus vs Fixed 1-Stop Heuristic
    heur_pos = per_model_dfs["Fixed 1-Stop Heuristic (44% Lap)"]["FinalPosition"].to_numpy(dtype=float)
    race_keys_all = (real_df["Year"].astype(str) + "_" + real_df["GrandPrix"].astype(str)).to_numpy()
    for m_name in ["Masked Dueling Double-DQN", "Maskable PPO", "IDSS Multi-Model Consensus (DQN+PPO+BC)"]:
        m_pos = per_model_dfs[m_name]["FinalPosition"].to_numpy(dtype=float)
        p_c = race_cluster_permutation_pvalue(m_pos - heur_pos, race_keys_all)
        p_d = paired_permutation_pvalue(m_pos - heur_pos)
        delta_h = float(np.mean(heur_pos - m_pos))
        print(f"  Paired test ({m_name} vs Fixed 1-Stop): mean gain = {delta_h:+.3f} pos | cluster p = {p_c:.5f} | driver p = {p_d:.5f}")

    # Multi-Seed Holdout TEST Stability (all 3 seeds for DDQN & PPO)
    ms_test_rows = []
    for sd in [42, 101, 202]:
        dqn_p = MODELS_DIR / f"dueling_dqn_s{sd}.pt"
        if dqn_p.exists():
            net_d = DuelingDQNNet(len(STATE_FEATURES), 6, 128)
            net_d.load_state_dict(torch.load(dqn_p, weights_only=True))
            net_d.eval()
            df_d = run_per_trajectory_eval(sim, test_episodes, policy_fn=lambda o, m, n=net_d: int(np.argmax(n.predict_q(o, m))))
            ms_test_rows.append({
                "Model": "Masked Dueling Double-DQN",
                "Seed": sd,
                "MeanFinalPos": round(float(df_d["FinalPosition"].mean()), 3),
                "MeanPoints": round(float(df_d["Points"].mean()), 3),
                "NetTimeVsReal_s": round(float((df_d["CumTime"] - real_df["CumTime"]).mean()), 2),
                "MeanStops": round(float(df_d["Stops"].mean()), 2),
            })
        ppo_p = MODELS_DIR / f"maskable_ppo_s{sd}.pt"
        if ppo_p.exists():
            net_p = MaskableActorCriticNet(len(STATE_FEATURES), 6, 128)
            net_p.load_state_dict(torch.load(ppo_p, weights_only=True))
            net_p.eval()
            df_p = run_per_trajectory_eval(sim, test_episodes, policy_fn=lambda o, m, n=net_p: int(np.argmax(n.predict_probs_and_value(o, m)[0])))
            ms_test_rows.append({
                "Model": "Maskable PPO",
                "Seed": sd,
                "MeanFinalPos": round(float(df_p["FinalPosition"].mean()), 3),
                "MeanPoints": round(float(df_p["Points"].mean()), 3),
                "NetTimeVsReal_s": round(float((df_p["CumTime"] - real_df["CumTime"]).mean()), 2),
                "MeanStops": round(float(df_p["Stops"].mean()), 2),
            })
    if ms_test_rows:
        ms_test_df = pd.DataFrame(ms_test_rows)
        ms_test_df.to_csv(ARTIFACTS_DIR / "multiseed_test_summary.csv", index=False)
        print("\n=== MULTI-SEED HOLDOUT TEST STABILITY (3 SEEDS) ===")
        print(ms_test_df.to_string(index=False))
        for mdl, grp in ms_test_df.groupby("Model"):
            print(
                f"  {mdl}: Pos = {grp['MeanFinalPos'].mean():.3f} ± {grp['MeanFinalPos'].std():.3f} | "
                f"Pts = {grp['MeanPoints'].mean():.3f} ± {grp['MeanPoints'].std():.3f}"
            )

    # Global Surrogate Decision Tree Distillation for Masked Dueling DDQN
    fidelity, pit_rec, tree_txt = fit_surrogate_policy_tree(sim, test_episodes, suite.dqn_action, max_depth=4)
    surrogate_report = (
        f"Global Depth-4 Surrogate Decision Tree for Masked Dueling Double-DQN (18 Holdout Test Races)\n"
        f"Overall Action Fidelity (Pit vs. Stay Out): {fidelity * 100:.2f}% | Pit Recall: {pit_rec * 100:.2f}%\n"
        f"{'-' * 78}\n{tree_txt}\n"
    )
    (ARTIFACTS_DIR / "surrogate_tree_rules.txt").write_text(surrogate_report, encoding="utf-8")
    print(f"\n[Global XRL] Depth-4 Surrogate Decision Tree Fidelity = {fidelity * 100:.2f}% (saved to surrogate_tree_rules.txt)")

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
        print(sdf[["StrategyModel", "MeanFinalPos", "MeanPoints", "NetTimeVsReal_s", "MeanStops", "SC_VSC_PitShare_pct", "p_val_Cluster_vs_Real"]].to_string(index=False))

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
