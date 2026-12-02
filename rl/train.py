"""
End-to-End Pilot Training, Validation Benchmark & SHAP Explainability Pipeline for F1 RL IDSS.

Strict ML Best Practices:
- Trains ALL models (Behavioral Cloning, Masked Dueling Double-DQN, Maskable PPO) strictly
  on the chronological `train` split (103 races).
- Uses 1-lap lagged pace features in Behavioral Cloning to eliminate In-Lap slowdown leakage.
- Benchmarks all models + baselines on ALL non-DNF driver trajectories across the 12 unseen
  `val` races (`rl/artifacts/val_benchmark_results.csv`).
- Computes Global & Local exact-efficiency Shapley explanations (`rl/artifacts/shap_*.png`).
- Saves trained weights & SHAP background in `rl/models/` for Streamlit & final test evaluation.
"""

from __future__ import annotations

import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from env import F1StrategyEnv, prepack_historical_episodes
from models import (
    BatchedShapleyExplainer,
    BehavioralCloningNet,
    DuelingDQNNet,
    MaskableActorCriticNet,
    StrategyPolicySuite,
    make_fixed_heuristic_policy,
)
from simulator import (
    INCIDENT_TO_CODE,
    RL_CSV,
    SPLITS_CSV,
    STATE_FEATURES,
    EmpiricalSimulatorParams,
    calibrate_and_save_simulator_params,
)

RL_DIR = Path(__file__).resolve().parent
MODELS_DIR = RL_DIR / "models"
ARTIFACTS_DIR = RL_DIR / "artifacts"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


def set_all_seeds(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


# ---------------------------------------------------------------------------
# 1. Train Leak-Free Behavioral Cloning (Historical F1 Policy) on TRAIN
# ---------------------------------------------------------------------------
def build_offline_train_tensors(
    df: pd.DataFrame,
    splits_df: pd.DataFrame,
    sim: EmpiricalSimulatorParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    merged = df.merge(splits_df, on=["Year", "GrandPrix"], how="left")
    tr = merged[(merged["Split"] == "train") & (merged["IsDNF"] == 0)].copy()
    tr["IncidentStatus_Code"] = tr["IncidentStatus"].map(INCIDENT_TO_CODE).fillna(0).astype(int)
    tr = tr.sort_values(["Year", "GrandPrix", "Driver", "LapNumber"]).reset_index(drop=True)

    # CRITICAL: Shift pace features by 1 lap so In-Lap pit-entry slowdown never leaks into X!
    g = tr.groupby(["Year", "GrandPrix", "Driver"], sort=False)
    tr["CleanGreenPaceDelta"] = g["CleanGreenPaceDelta"].shift(1).fillna(0.0).clip(-5.0, 10.0)
    tr["LapTimeTrendStint"] = g["LapTimeTrendStint"].shift(1).fillna(0.0).clip(0.0, 12.0)

    # Train BC on solid real-world executions (top-12 finishers or positive position gain, >= 2022 free tire era)
    good = tr[(tr["Year"] >= 2022) & ((tr["PositionsGained"] >= 0) | (tr["FinalPosition"] <= 10)) & (tr["LapsRemaining"] >= 1)].copy()
    raw_X = good[STATE_FEATURES].to_numpy(dtype=np.float32)
    X_norm = sim.normalize_obs(raw_X)
    y_act = good["ActionCode"].to_numpy(dtype=np.int64)

    # Build valid action masks for offline rows
    masks = np.ones((len(good), 6), dtype=bool)
    rain_arr = good["Rainfall"].to_numpy(dtype=int)
    tl_arr = good["TyreLife"].to_numpy(dtype=int)
    masks[rain_arr == 0, 4:6] = False
    masks[rain_arr == 1, 1:4] = False
    stay_only = (tl_arr <= 1) & (y_act == 0)
    masks[stay_only, 1:] = False
    # Always ensure ground-truth action is unmasked
    masks[np.arange(len(good)), y_act] = True
    return X_norm, y_act, masks


def train_behavioral_cloning(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    m_tr: np.ndarray,
    epochs: int = 22,
    batch_size: int = 512,
) -> BehavioralCloningNet:
    print("\n=== [1/3] Training Leak-Free Historical Behavioral Cloning Policy (TRAIN Split) ===")
    net = BehavioralCloningNet(state_dim=len(STATE_FEATURES), n_actions=6, hidden_dim=128)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-4)

    # Mild class weight so pit probabilities are calibrated without over-pitting
    class_weights = torch.tensor([1.0, 2.2, 2.2, 2.2, 2.5, 2.5], dtype=torch.float32)
    X_t = torch.as_tensor(X_tr, dtype=torch.float32)
    y_t = torch.as_tensor(y_tr, dtype=torch.long)
    m_t = torch.as_tensor(m_tr, dtype=torch.bool)

    n = len(X_t)
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(n)
        tot_loss = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            logits = net(X_t[idx], m_t[idx])
            loss = F.cross_entropy(logits, y_t[idx], weight=class_weights)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_loss += float(loss.item()) * len(idx)
        if ep in (1, 10, epochs):
            print(f"  BC Epoch {ep:2d}/{epochs} | Weighted CE Loss: {tot_loss / n:.4f}")

    net.eval()
    torch.save(net.state_dict(), MODELS_DIR / "bc_policy.pt")
    return net


# ---------------------------------------------------------------------------
# 2. Train Masked Dueling Double-DQN on F1StrategyEnv (TRAIN Episodes + Stochastic)
# ---------------------------------------------------------------------------
class MaskedReplayBuffer:
    def __init__(self, capacity: int = 90_000, state_dim: int = 18):
        self.capacity = capacity
        self.obs = np.zeros((capacity, state_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.next_masks = np.ones((capacity, 6), dtype=bool)
        self.masks = np.ones((capacity, 6), dtype=bool)
        self.ptr = 0
        self.size = 0

    def add(self, s, m, a, r, s_next, m_next, done) -> None:
        i = self.ptr
        self.obs[i] = s
        self.masks[i] = m
        self.actions[i] = a
        self.rewards[i] = r
        self.next_obs[i] = s_next
        self.next_masks[i] = m_next
        self.dones[i] = float(done)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator):
        idx = rng.integers(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.obs[idx]),
            torch.as_tensor(self.masks[idx]),
            torch.as_tensor(self.actions[idx]),
            torch.as_tensor(self.rewards[idx]),
            torch.as_tensor(self.next_obs[idx]),
            torch.as_tensor(self.next_masks[idx]),
            torch.as_tensor(self.dones[idx]),
        )


def sample_horizon_aware_random_action(mask: np.ndarray, rng: np.random.Generator) -> int:
    """
    Domain-aware epsilon exploration:
    Uniform random over 4 actions would pit 75% of laps (~42 stops/race!).
    Instead, if STAY_OUT is valid, explore STAY_OUT with p=0.93 and a random valid PIT with p=0.07,
    generating realistic 10-25 lap exploration stints!
    """
    valid_pits = np.flatnonzero(mask[1:]) + 1
    if not mask[0]:
        return int(rng.choice(valid_pits)) if len(valid_pits) > 0 else 0
    if len(valid_pits) == 0 or rng.random() < 0.93:
        return 0
    return int(rng.choice(valid_pits))


def prefill_buffer_with_historical_rollouts(
    buf: MaskedReplayBuffer,
    env: F1StrategyEnv,
    train_episodes: list[dict],
    n_trajectories: int = 320,
    seed: int = 42,
) -> None:
    """Warm-starts replay buffer with real historical pit schedules (exact compounds) via F1StrategyEnv."""
    rng = np.random.default_rng(seed)
    comp_to_act = {"SOFT": 1, "MEDIUM": 2, "HARD": 3, "INTERMEDIATE": 4, "WET": 5}
    for _ in range(n_trajectories):
        ep = train_episodes[int(rng.integers(0, len(train_episodes)))]
        if not ep["finishers"]:
            continue
        drv = str(rng.choice(ep["finishers"]))
        obs, info = env.reset(options={"episode": ep, "driver": drv})
        pit_map = ep["drv_info"][drv].get("RealPitMap", {})
        while True:
            mask = info["action_mask"]
            if env.lap in pit_map:
                cand = comp_to_act.get(str(pit_map[env.lap]), 3)
                a = cand if mask[cand] else sample_horizon_aware_random_action(mask, rng)
            else:
                a = 0 if mask[0] else int(np.flatnonzero(mask)[0])
            next_obs, r, done, _, next_info = env.step(a)
            buf.add(obs, mask, a, r, next_obs, next_info["action_mask"], done)
            obs, info = next_obs, next_info
            if done:
                break


def train_masked_dueling_dqn(
    sim: EmpiricalSimulatorParams,
    train_episodes: list[dict],
    val_episodes: list[dict],
    n_episodes: int = 1800,
    gamma: float = 0.992,
    seed: int = 101,
    save_path: Path | None = None,
    feature_keep_mask: np.ndarray | None = None,
    tag: str = "",
) -> tuple[DuelingDQNNet, list[float], dict]:
    set_all_seeds(seed)
    label_suffix = f" [{tag}]" if tag else ""
    print(f"\n=== Training Masked Dueling Double-DQN (seed={seed}{label_suffix}) ===")
    env = F1StrategyEnv(sim, train_episodes, mode="mixed", seed=seed)
    rng = np.random.default_rng(seed)

    f_mask = np.ones(len(STATE_FEATURES), dtype=np.float32) if feature_keep_mask is None else feature_keep_mask.astype(np.float32)

    q_net = DuelingDQNNet(state_dim=len(STATE_FEATURES), n_actions=6, hidden_dim=128)
    target_net = DuelingDQNNet(state_dim=len(STATE_FEATURES), n_actions=6, hidden_dim=128)
    target_net.load_state_dict(q_net.state_dict())
    target_net.eval()

    opt = torch.optim.AdamW(q_net.parameters(), lr=3.5e-4, weight_decay=2e-5)
    buf = MaskedReplayBuffer(capacity=95_000, state_dim=len(STATE_FEATURES))
    prefill_buffer_with_historical_rollouts(buf, env, train_episodes, n_trajectories=380, seed=seed)
    if feature_keep_mask is not None:
        buf.obs[: buf.size] *= f_mask
        buf.next_obs[: buf.size] *= f_mask
    print(f"  Replay buffer warm-started with {buf.size:,} real-strategy transitions.")

    ep_rewards: list[float] = []
    best_val_gain = -999.0
    best_val_metrics: dict = {}
    best_state = {k: v.clone() for k, v in q_net.state_dict().items()}
    total_steps = 0
    eval_points = {max(200, n_episodes // 4), max(400, n_episodes // 2), max(600, (3 * n_episodes) // 4), n_episodes}

    for ep_idx in range(1, n_episodes + 1):
        eps = max(0.03, 0.55 - 0.52 * (ep_idx / (0.75 * n_episodes)))
        obs, info = env.reset()
        obs = obs * f_mask
        ep_r = 0.0

        while True:
            mask = info["action_mask"]
            if rng.random() < eps:
                action = sample_horizon_aware_random_action(mask, rng)
            else:
                q_vals = q_net.predict_q(obs, mask)
                action = int(np.argmax(q_vals))

            next_obs, r, done, _, next_info = env.step(action)
            next_obs = next_obs * f_mask
            buf.add(obs, mask, action, r, next_obs, next_info["action_mask"], done)
            obs, info = next_obs, next_info
            ep_r += r
            total_steps += 1

            if total_steps % 20 == 0 and buf.size >= 2048:
                q_net.train()
                s_b, m_b, a_b, r_b, sn_b, mn_b, d_b = buf.sample(256, rng)
                q_pred = q_net(s_b, m_b).gather(1, a_b.unsqueeze(1)).squeeze(1)

                with torch.no_grad():
                    next_q_online = q_net(sn_b, mn_b)
                    best_next_a = next_q_online.argmax(dim=1, keepdim=True)
                    next_q_targ = target_net(sn_b, mn_b).gather(1, best_next_a).squeeze(1)
                    next_q_targ = torch.clamp(next_q_targ, -40.0, 40.0)
                    y_targ = r_b + gamma * (1.0 - d_b) * next_q_targ

                loss = F.smooth_l1_loss(q_pred, y_targ)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(q_net.parameters(), 2.0)
                opt.step()

                with torch.no_grad():
                    for p, tp in zip(q_net.parameters(), target_net.parameters()):
                        tp.data.mul_(0.992).add_(p.data, alpha=0.008)
                q_net.eval()

            if done:
                break

        ep_rewards.append(ep_r)

        if ep_idx in eval_points:
            val_metrics = evaluate_policy_on_episodes(
                sim,
                val_episodes,
                policy_fn=lambda o, m: int(np.argmax(q_net.predict_q(o * f_mask, m))),
                max_drivers_per_race=8,
            )
            vg = val_metrics["MeanPositionsGained"]
            print(
                f"  DDQN(s={seed}) Ep {ep_idx:4d}/{n_episodes} | eps={eps:.2f} | TrainR(100)={np.mean(ep_rewards[-100:]):+.2f} "
                f"| Val PosGained={vg:+.2f} | Val Stops={val_metrics['MeanStops']:.2f}"
            )
            if vg >= best_val_gain:
                best_val_gain = vg
                best_val_metrics = val_metrics
                best_state = {k: v.clone() for k, v in q_net.state_dict().items()}

    q_net.load_state_dict(best_state)
    q_net.eval()
    if save_path is not None:
        torch.save(q_net.state_dict(), save_path)
    return q_net, ep_rewards, best_val_metrics


# ---------------------------------------------------------------------------
# 3. Train Maskable PPO on F1StrategyEnv (TRAIN Split)
# ---------------------------------------------------------------------------
def train_maskable_ppo(
    sim: EmpiricalSimulatorParams,
    train_episodes: list[dict],
    val_episodes: list[dict],
    X_bc: np.ndarray,
    y_bc: np.ndarray,
    m_bc: np.ndarray,
    n_updates: int = 100,
    rollout_steps: int = 1024,
    gamma: float = 0.994,
    gae_lambda: float = 0.95,
    seed: int = 202,
    save_path: Path | None = None,
) -> tuple[MaskableActorCriticNet, list[float], dict]:
    set_all_seeds(seed)
    print(f"\n=== Training Maskable PPO Actor-Critic (seed={seed}) ===")
    env = F1StrategyEnv(sim, train_episodes, mode="mixed", seed=seed)
    ac_net = MaskableActorCriticNet(state_dim=len(STATE_FEATURES), n_actions=6, hidden_dim=128)

    # Set initial STAY_OUT logit bias (+2.5) + brief BC warm-start so initial stints are realistic (~15-25 laps)
    with torch.no_grad():
        ac_net.actor_head.bias[0] = 2.5

    warm_opt = torch.optim.AdamW(ac_net.parameters(), lr=1.2e-3)
    X_t = torch.as_tensor(X_bc, dtype=torch.float32)
    y_t = torch.as_tensor(y_bc, dtype=torch.long)
    m_t = torch.as_tensor(m_bc, dtype=torch.bool)
    cw = torch.tensor([1.0, 1.8, 1.8, 1.8, 2.0, 2.0], dtype=torch.float32)
    for _ in range(4):
        perm = torch.randperm(len(X_t))[:8192]
        for s in range(0, len(perm), 512):
            idx = perm[s : s + 512]
            logits, _ = ac_net(X_t[idx], m_t[idx])
            loss_w = F.cross_entropy(logits, y_t[idx], weight=cw)
            warm_opt.zero_grad()
            loss_w.backward()
            warm_opt.step()

    opt = torch.optim.AdamW(ac_net.parameters(), lr=3.5e-4, eps=1e-5)

    obs_buf = np.zeros((rollout_steps, len(STATE_FEATURES)), dtype=np.float32)
    mask_buf = np.ones((rollout_steps, 6), dtype=bool)
    act_buf = np.zeros(rollout_steps, dtype=np.int64)
    logp_buf = np.zeros(rollout_steps, dtype=np.float32)
    rew_buf = np.zeros(rollout_steps, dtype=np.float32)
    done_buf = np.zeros(rollout_steps, dtype=np.float32)
    val_buf = np.zeros(rollout_steps, dtype=np.float32)

    obs, info = env.reset()
    cur_ep_r = 0.0
    ppo_ep_rewards: list[float] = []
    best_val_gain = -999.0
    best_val_metrics: dict = {}
    best_state = {k: v.clone() for k, v in ac_net.state_dict().items()}

    for upd in range(1, n_updates + 1):
        ac_net.eval()
        for t in range(rollout_steps):
            mask = info["action_mask"]
            obs_buf[t] = obs
            mask_buf[t] = mask

            with torch.no_grad():
                o_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                mk_t = torch.as_tensor(mask, dtype=torch.bool).unsqueeze(0)
                a_t, lp_t, _, v_t = ac_net.get_action_and_value(o_t, mk_t)

            a_int = int(a_t.item())
            act_buf[t] = a_int
            logp_buf[t] = float(lp_t.item())
            val_buf[t] = float(v_t.item())

            next_obs, r, done, _, next_info = env.step(a_int)
            rew_buf[t] = r
            done_buf[t] = float(done)
            cur_ep_r += r

            if done:
                ppo_ep_rewards.append(cur_ep_r)
                cur_ep_r = 0.0
                obs, info = env.reset()
            else:
                obs, info = next_obs, next_info

        with torch.no_grad():
            _, next_val_t = ac_net(
                torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0),
                torch.as_tensor(info["action_mask"], dtype=torch.bool).unsqueeze(0),
            )
            next_val = float(next_val_t.item())

        # Generalized Advantage Estimation (GAE)
        adv_buf = np.zeros(rollout_steps, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(rollout_steps)):
            non_term = 1.0 - done_buf[t]
            nv = next_val if t == rollout_steps - 1 else val_buf[t + 1]
            delta = rew_buf[t] + gamma * nv * non_term - val_buf[t]
            last_gae = delta + gamma * gae_lambda * non_term * last_gae
            adv_buf[t] = last_gae
        ret_buf = adv_buf + val_buf

        # PPO Minibatch Updates
        ac_net.train()
        b_obs = torch.as_tensor(obs_buf)
        b_mask = torch.as_tensor(mask_buf)
        b_act = torch.as_tensor(act_buf)
        b_logp = torch.as_tensor(logp_buf)
        b_adv = torch.as_tensor(adv_buf)
        b_ret = torch.as_tensor(ret_buf)

        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        for _ in range(4):
            perm = torch.randperm(rollout_steps)
            for s in range(0, rollout_steps, 256):
                mb = perm[s : s + 256]
                _, new_lp, entropy, new_v = ac_net.get_action_and_value(b_obs[mb], b_mask[mb], b_act[mb])
                ratio = (new_lp - b_logp[mb]).exp()
                pg1 = -b_adv[mb] * ratio
                pg2 = -b_adv[mb] * torch.clamp(ratio, 0.80, 1.20)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = 0.5 * F.smooth_l1_loss(new_v, b_ret[mb])
                loss = pg_loss + v_loss - 0.008 * entropy.mean()

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ac_net.parameters(), 0.8)
                opt.step()

        ac_net.eval()
        eval_upds = {max(20, n_updates // 4), max(40, n_updates // 2), max(60, (3 * n_updates) // 4), n_updates}
        if upd in eval_upds:
            val_metrics = evaluate_policy_on_episodes(
                sim,
                val_episodes,
                policy_fn=lambda o, m: int(np.argmax(ac_net.predict_probs_and_value(o, m)[0])),
                max_drivers_per_race=8,
            )
            vg = val_metrics["MeanPositionsGained"]
            recent_r = float(np.mean(ppo_ep_rewards[-80:])) if ppo_ep_rewards else 0.0
            print(
                f"  PPO(s={seed}) Upd {upd:3d}/{n_updates} | TrainR(80)={recent_r:+.2f} "
                f"| Val PosGained={vg:+.2f} | Val Stops={val_metrics['MeanStops']:.2f}"
            )
            if vg >= best_val_gain:
                best_val_gain = vg
                best_val_metrics = val_metrics
                best_state = {k: v.clone() for k, v in ac_net.state_dict().items()}

    ac_net.load_state_dict(best_state)
    ac_net.eval()
    if save_path is not None:
        torch.save(ac_net.state_dict(), save_path)
    return ac_net, ppo_ep_rewards, best_val_metrics


# ---------------------------------------------------------------------------
# 4. Head-to-Head Evaluation on Unseen Historical Episodes
# ---------------------------------------------------------------------------
def evaluate_policy_on_episodes(
    sim: EmpiricalSimulatorParams,
    episodes: list[dict],
    policy_fn,
    max_drivers_per_race: int | None = None,
    replay_real_pits: bool = False,
) -> dict[str, float]:
    env = F1StrategyEnv(sim, episodes, mode="historical", seed=999)
    final_positions = []
    pos_gains = []
    points_list = []
    time_deltas_vs_real = []
    stops_list = []
    sc_pit_hits = 0
    total_pits = 0
    rule_d_ok = 0

    for ep in episodes:
        finishers = ep["finishers"]
        if max_drivers_per_race is not None:
            finishers = finishers[:max_drivers_per_race]
        for drv in finishers:
            obs, info = env.reset(options={"episode": ep, "driver": drv})
            real_pit_map = ep["drv_info"][drv].get("RealPitMap", {})
            comp_to_act = {"SOFT": 1, "MEDIUM": 2, "HARD": 3, "INTERMEDIATE": 4, "WET": 5}
            real_finish_t = float(ep["drv_info"][drv]["RealFinishCumTime"])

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
                    total_pits += 1
                    if inc_now in (2, 3):
                        sc_pit_hits += 1

                obs, _, done, _, info = env.step(a)
                if done:
                    break

            fp = int(info["position"])
            final_positions.append(fp)
            pos_gains.append(int(info["positions_gained"]))
            points_list.append(0.0 if info["disqualified"] else {1: 25, 2: 18, 3: 15, 4: 12, 5: 10, 6: 8, 7: 6, 8: 4, 9: 2, 10: 1}.get(fp, 0.0))
            time_deltas_vs_real.append(float(info["ego_cum_time"] - real_finish_t))
            stops_list.append(int(info["stops_done"]))
            if not info["disqualified"]:
                rule_d_ok += 1

    n = max(1, len(final_positions))
    return {
        "N_DriverRaces": len(final_positions),
        "MeanFinalPosition": round(float(np.mean(final_positions)), 3),
        "MeanPositionsGained": round(float(np.mean(pos_gains)), 3),
        "MeanPoints": round(float(np.mean(points_list)), 3),
        "MeanRaceTimeDeltaVsReal_s": round(float(np.mean(time_deltas_vs_real)), 2),
        "MeanStops": round(float(np.mean(stops_list)), 2),
        "SC_VSC_PitShare_pct": round(100.0 * sc_pit_hits / max(1, total_pits), 1),
        "RuleD_Compliance_pct": round(100.0 * rule_d_ok / n, 1),
    }


# ---------------------------------------------------------------------------
# 5. Generate Global & Local SHAP Explainability Plots (PPO Primary + DDQN)
# ---------------------------------------------------------------------------
def generate_shap_plots(
    dqn_net: DuelingDQNNet,
    ppo_net: MaskableActorCriticNet,
    sim: EmpiricalSimulatorParams,
    X_train_norm: np.ndarray,
    df_full: pd.DataFrame,
    splits_df: pd.DataFrame,
) -> None:
    print("\n=== Generating Global & Local Exact-Efficiency SHAP Explanations (PPO & DDQN) ===")
    rng = np.random.default_rng(42)
    bg_idx = rng.choice(len(X_train_norm), size=min(160, len(X_train_norm)), replace=False)
    bg_obs = X_train_norm[bg_idx]
    np.save(MODELS_DIR / "shap_background.npy", bg_obs)

    # Weather-masked legal pit advantage (dry states compare dry pits 1..3 vs STAY_OUT; wet compare 4..5 vs STAY_OUT)
    rain_idx = STATE_FEATURES.index("Rainfall")
    rain_mean = float(sim.feature_mean[rain_idx])
    rain_std = float(sim.feature_std[rain_idx])

    def _weather_pit_mask(x_batch: torch.Tensor) -> torch.Tensor:
        raw_rain = x_batch[:, rain_idx] * rain_std + rain_mean
        is_wet = raw_rain >= 0.5
        m = torch.zeros((x_batch.shape[0], 6), dtype=torch.bool, device=x_batch.device)
        m[:, 0] = True
        m[~is_wet, 1:4] = True
        m[is_wet, 4:6] = True
        return m

    def ppo_pit_advantage_fn(x_batch: torch.Tensor) -> torch.Tensor:
        w_mask = _weather_pit_mask(x_batch)
        logits, _ = ppo_net(x_batch, w_mask)
        return logits[:, 1:6].max(dim=-1).values - logits[:, 0]

    def dqn_pit_advantage_fn(x_batch: torch.Tensor) -> torch.Tensor:
        w_mask = _weather_pit_mask(x_batch)
        q_all = dqn_net(x_batch, w_mask)
        return q_all[:, 1:6].max(dim=-1).values - q_all[:, 0]

    explainer_ppo = BatchedShapleyExplainer(ppo_pit_advantage_fn, bg_obs, seed=42)
    explainer_dqn = BatchedShapleyExplainer(dqn_pit_advantage_fn, bg_obs, seed=42)

    merged = df_full.merge(splits_df, on=["Year", "GrandPrix"], how="left")
    val = merged[(merged["Split"] == "val") & (merged["IsDNF"] == 0) & (merged["LapsRemaining"] >= 3)].copy()
    val["IncidentStatus_Code"] = val["IncidentStatus"].map(INCIDENT_TO_CODE).fillna(0).astype(int)
    val = val.sort_values(["Year", "GrandPrix", "Driver", "LapNumber"]).reset_index(drop=True)
    gv = val.groupby(["Year", "GrandPrix", "Driver"], sort=False)
    val["CleanGreenPaceDelta"] = gv["CleanGreenPaceDelta"].shift(1).fillna(0.0).clip(-5.0, 10.0)
    val["LapTimeTrendStint"] = gv["LapTimeTrendStint"].shift(1).fillna(0.0).clip(0.0, 12.0)

    sc_sub = val[val["IncidentStatus"].isin(["VSC", "Safety Car"])].sample(n=min(60, (val["IncidentStatus"].isin(["VSC", "Safety Car"])).sum()), random_state=42)
    pit_sub = val[val["ActionPit"] == 1].sample(n=min(70, (val["ActionPit"] == 1).sum()), random_state=42)
    norm_sub = val.sample(n=100, random_state=42)
    eval_sub = pd.concat([sc_sub, pit_sub, norm_sub], ignore_index=True).drop_duplicates().head(220)

    raw_val_X = eval_sub[STATE_FEATURES].to_numpy(dtype=np.float32)
    norm_val_X = sim.normalize_obs(raw_val_X)
    shap_ppo = explainer_ppo.explain_batch(norm_val_X, n_permutations=24)
    shap_dqn = explainer_dqn.explain_batch(norm_val_X, n_permutations=24)

    mean_abs_ppo = np.mean(np.abs(shap_ppo), axis=0)
    mean_abs_dqn = np.mean(np.abs(shap_dqn), axis=0)
    order = np.argsort(mean_abs_ppo)

    shap_df = pd.DataFrame(
        {
            "Feature": [STATE_FEATURES[i] for i in order[::-1]],
            "MeanAbsSHAP_PPO_LogOdds": [round(float(mean_abs_ppo[i]), 4) for i in order[::-1]],
            "MeanAbsSHAP_DDQN_DeltaQ": [round(float(mean_abs_dqn[i]), 4) for i in order[::-1]],
        }
    )
    shap_df.to_csv(ARTIFACTS_DIR / "shap_global_importance.csv", index=False)
    print("Top 10 Global SHAP Features driving Maskable PPO Pit Decision:")
    print(shap_df.head(10).to_string(index=False))

    # Plot 1: Dual-Panel Global SHAP Summary for Primary Model (Maskable PPO)
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.5))
    feat_ordered = [STATE_FEATURES[i] for i in order]
    axes[0].barh(feat_ordered, mean_abs_ppo[order], color="#1f77b4")
    axes[0].set_title("Global SHAP Importance: Maskable PPO Pit Advantage", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Mean |SHAP Value| (Impact on Pit Log-Odds Advantage)")
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)

    for y_pos, f_idx in enumerate(order):
        vals_clipped = np.clip(norm_val_X[:, f_idx], -2.2, 2.2)
        s_vals = shap_ppo[:, f_idx]
        jitter = rng.normal(0.0, 0.14, size=len(s_vals))
        sc = axes[1].scatter(
            s_vals,
            np.full_like(s_vals, y_pos) + jitter,
            c=vals_clipped,
            cmap="coolwarm",
            vmin=-2.2,
            vmax=2.2,
            s=16,
            alpha=0.78,
        )
    axes[1].axvline(0.0, color="black", linewidth=1.0, linestyle="--")
    axes[1].set_yticks(range(len(feat_ordered)))
    axes[1].set_yticklabels(feat_ordered)
    axes[1].set_title("Directional SHAP Summary (Red = High Feature Value, Blue = Low)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("SHAP Value  [ > 0 pushes toward PIT NOW | < 0 pushes toward STAY OUT ]")
    axes[1].grid(axis="x", linestyle="--", alpha=0.4)
    cbar = fig.colorbar(sc, ax=axes[1], fraction=0.046, pad=0.04)
    cbar.set_label("Standardized Feature Value")

    plt.suptitle("Explainable RL Strategy Advisor: Global Shapley Analysis (Maskable PPO, Validation Split)", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.0, 1, 0.95])
    plt.savefig(ARTIFACTS_DIR / "shap_global_summary.png", dpi=180)
    plt.close(fig)

    # Plot 2: Local SHAP Explanations on 2 Concrete Validation Race Scenarios (Maskable PPO)
    sc_case = eval_sub[(eval_sub["IncidentStatus"].isin(["Safety Car", "VSC"])) & (eval_sub["TyreLife"] >= 14)]
    undercut_case = eval_sub[(eval_sub["IncidentStatus"] == "Green") & (eval_sub["BehindPittedPrevLap"] == 1) & (eval_sub["TyreLife"] >= 14)]
    case_rows = [
        ("Scenario A: Opportunistic Stop under Safety Car / VSC", sc_case.iloc[0] if not sc_case.empty else eval_sub.iloc[0]),
        ("Scenario B: Green-Flag Undercut Defense & Worn Tires", undercut_case.iloc[0] if not undercut_case.empty else eval_sub.iloc[1]),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.8))
    for ax, (title_str, row_s) in zip(axes, case_rows):
        raw_x = row_s[STATE_FEATURES].to_numpy(dtype=np.float32)
        norm_x = sim.normalize_obs(raw_x)
        phi, base_v, pred_v = explainer_ppo.explain_single(norm_x, n_permutations=48)
        top_idx = np.argsort(np.abs(phi))[-10:]
        labels = [f"{STATE_FEATURES[i]} = {raw_x[i]:.2f}" for i in top_idx]
        vals = phi[top_idx]
        cols = ["#d62728" if v > 0 else "#1f77b4" for v in vals]
        ax.barh(labels, vals, color=cols)
        ax.axvline(0.0, color="black", linewidth=0.9)
        sub_info = f"{int(row_s['Year'])} {row_s['GrandPrix']} ({row_s['Driver']}, Lap {int(row_s['LapNumber'])}) | Pit Logit Adv = {pred_v:+.2f} (Base {base_v:+.2f})"
        ax.set_title(f"{title_str}\n{sub_info}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Local SHAP Contribution (+ = Pit Now, - = Stay Out)")
        ax.grid(axis="x", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "shap_local_examples.png", dpi=180)
    plt.close(fig)
    print(f"Saved SHAP plots to {ARTIFACTS_DIR / 'shap_global_summary.png'} and {ARTIFACTS_DIR / 'shap_local_examples.png'}")


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.time()
    set_all_seeds(42)

    sim = calibrate_and_save_simulator_params(force_recompute=True)
    df = pd.read_csv(RL_CSV, low_memory=False)
    splits = pd.read_csv(SPLITS_CSV)

    print("Pre-packing zero-bias calibrated historical train & validation episodes...")
    train_episodes = prepack_historical_episodes(df, splits, "train", sim_params=sim)
    val_episodes = prepack_historical_episodes(df, splits, "val", sim_params=sim)
    print(f"Loaded {len(train_episodes)} train races and {len(val_episodes)} unseen validation races.")

    # 1. Train Behavioral Cloning
    X_bc, y_bc, m_bc = build_offline_train_tensors(df, splits, sim)
    bc_net = train_behavioral_cloning(X_bc, y_bc, m_bc)

    # 2. Multi-Seed Training (3 independent seeds) for Masked Dueling Double-DQN & Maskable PPO
    SEEDS = [42, 101, 202]
    multiseed_rows = []

    best_dqn_net: DuelingDQNNet | None = None
    best_dqn_curve: list[float] = []
    best_dqn_val_pos = 999.0

    for sd in SEEDS:
        net_s, curve_s, _ = train_masked_dueling_dqn(
            sim,
            train_episodes,
            val_episodes,
            n_episodes=1600,
            seed=sd,
            save_path=MODELS_DIR / f"dueling_dqn_s{sd}.pt",
        )
        full_val = evaluate_policy_on_episodes(
            sim, val_episodes, policy_fn=lambda o, m, n=net_s: int(np.argmax(n.predict_q(o, m))), max_drivers_per_race=None
        )
        multiseed_rows.append({"Model": "Masked Dueling Double-DQN", "Seed": sd, **full_val})
        if full_val["MeanFinalPosition"] < best_dqn_val_pos:
            best_dqn_val_pos = full_val["MeanFinalPosition"]
            best_dqn_net = net_s
            best_dqn_curve = curve_s

    assert best_dqn_net is not None
    dqn_net, dqn_curve = best_dqn_net, best_dqn_curve
    torch.save(dqn_net.state_dict(), MODELS_DIR / "dueling_dqn.pt")

    best_ppo_net: MaskableActorCriticNet | None = None
    best_ppo_curve: list[float] = []
    best_ppo_val_pos = 999.0

    for sd in SEEDS:
        net_p, curve_p, _ = train_maskable_ppo(
            sim,
            train_episodes,
            val_episodes,
            X_bc,
            y_bc,
            m_bc,
            n_updates=100,
            rollout_steps=1024,
            seed=sd,
            save_path=MODELS_DIR / f"maskable_ppo_s{sd}.pt",
        )
        full_val = evaluate_policy_on_episodes(
            sim, val_episodes, policy_fn=lambda o, m, n=net_p: int(np.argmax(n.predict_probs_and_value(o, m)[0])), max_drivers_per_race=None
        )
        multiseed_rows.append({"Model": "Maskable PPO", "Seed": sd, **full_val})
        if full_val["MeanFinalPosition"] < best_ppo_val_pos:
            best_ppo_val_pos = full_val["MeanFinalPosition"]
            best_ppo_net = net_p
            best_ppo_curve = curve_p

    assert best_ppo_net is not None
    ppo_net, ppo_curve = best_ppo_net, best_ppo_curve
    torch.save(ppo_net.state_dict(), MODELS_DIR / "maskable_ppo.pt")

    ms_df = pd.DataFrame(multiseed_rows)
    ms_df.to_csv(ARTIFACTS_DIR / "multiseed_val_summary.csv", index=False)
    print("\n=== MULTI-SEED VALIDATION STABILITY (3 SEEDS) ===")
    print(ms_df[["Model", "Seed", "MeanFinalPosition", "MeanPositionsGained", "MeanPoints", "MeanStops"]].to_string(index=False))

    # 3. Genuine RL State Ablation Study on Validation Split (replaces supervised Boruta)
    print("\n=== Running RL State Ablation Study (TRAIN -> VAL, Masked Dueling DDQN) ===")
    ablation_configs = [
        (
            "Minimal MDP Core (8 features)",
            [
                "LapsRemaining", "NormalizedPosition", "CompoundHardnessC", "TyreLife",
                "Stint", "MandatoryCompoundSatisfied", "ExpectedPitTimeLoss", "IncidentStatus_Code",
            ],
        ),
        (
            "Core + Pace & Weather (13 features)",
            [
                "LapsRemaining", "NormalizedPosition", "CompoundHardnessC", "TyreLife",
                "Stint", "MandatoryCompoundSatisfied", "ExpectedPitTimeLoss", "IncidentStatus_Code",
                "CleanGreenPaceDelta", "LapTimeTrendStint", "TeamRollingPaceDelta", "Rainfall", "TrackTemp",
            ],
        ),
        (
            "Full MDP State (18 features: +Circuit & Traffic)",
            list(STATE_FEATURES),
        ),
    ]
    ablation_rows = []
    for abl_name, feat_subset in ablation_configs:
        keep_mask = np.array([1.0 if f in feat_subset else 0.0 for f in STATE_FEATURES], dtype=np.float32)
        if len(feat_subset) == len(STATE_FEATURES):
            # Reuse seed=42 full DDQN for exact apples-to-apples seed comparison
            abl_net = DuelingDQNNet(state_dim=len(STATE_FEATURES), n_actions=6, hidden_dim=128)
            abl_net.load_state_dict(torch.load(MODELS_DIR / "dueling_dqn_s42.pt", map_location="cpu", weights_only=True))
            abl_net.eval()
        else:
            abl_net, _, _ = train_masked_dueling_dqn(
                sim,
                train_episodes,
                val_episodes,
                n_episodes=1600,
                seed=42,
                save_path=None,
                feature_keep_mask=keep_mask,
                tag=abl_name,
            )
        abl_val = evaluate_policy_on_episodes(
            sim,
            val_episodes,
            policy_fn=lambda o, m, n=abl_net, km=keep_mask: int(np.argmax(n.predict_q(o * km, m))),
            max_drivers_per_race=None,
        )
        ablation_rows.append({"StateSubset": abl_name, "N_Features": len(feat_subset), **abl_val})

    abl_df = pd.DataFrame(ablation_rows)
    abl_df.to_csv(ARTIFACTS_DIR / "rl_state_ablation.csv", index=False)
    print("\n=== RL STATE ABLATION RESULTS (UNSEEN VALIDATION RACES) ===")
    print(abl_df[["StateSubset", "N_Features", "MeanFinalPosition", "MeanPositionsGained", "MeanPoints", "MeanStops"]].to_string(index=False))

    # Save training learning curves plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    dqn_smooth = pd.Series(dqn_curve).rolling(50, min_periods=5).mean()
    ppo_smooth = pd.Series(ppo_curve).rolling(50, min_periods=5).mean()
    axes[0].plot(dqn_smooth, color="#1f77b4", linewidth=2)
    axes[0].set_title("Masked Dueling Double-DQN Learning Curve (50-Ep Moving Avg)", fontweight="bold")
    axes[0].set_xlabel("Training Episode")
    axes[0].set_ylabel("Episode Return")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].plot(ppo_smooth, color="#2ca02c", linewidth=2)
    axes[1].set_title("Maskable PPO Learning Curve (50-Ep Moving Avg)", fontweight="bold")
    axes[1].set_xlabel("Training Episode")
    axes[1].set_ylabel("Episode Return")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "rl_training_curves.png", dpi=180)
    plt.close(fig)

    # 4. Full Head-to-Head Benchmark on ALL Finishers across the 12 Unseen Validation Races
    print("\n=== Running Full Validation Benchmark (All Non-DNF Drivers in 12 Unseen Val Races) ===")

    suite = StrategyPolicySuite(bc_net, dqn_net, ppo_net, bc_pit_threshold=0.28, ensemble_weights=(0.60, 0.30, 0.10))
    heuristic_fn = make_fixed_heuristic_policy(sim.feature_mean, sim.feature_std)

    bench_rows = []
    configs = [
        ("Real F1 Team Strategy (Replay)", None, True),
        ("Fixed 1-Stop Heuristic (44% Lap)", heuristic_fn, False),
        ("Historical Behavioral Cloning (BC)", suite.bc_action, False),
        ("Masked Dueling Double-DQN", suite.dqn_action, False),
        ("Maskable PPO", suite.ppo_action, False),
        ("IDSS Multi-Model Consensus (DQN+PPO+BC)", suite.ensemble_action, False),
    ]
    for label, fn, is_real in configs:
        res = evaluate_policy_on_episodes(sim, val_episodes, policy_fn=fn, max_drivers_per_race=None, replay_real_pits=is_real)
        res = {"StrategyModel": label, **res}
        bench_rows.append(res)

    bench_df = pd.DataFrame(bench_rows)
    real_base_t = bench_df.loc[0, "MeanRaceTimeDeltaVsReal_s"]
    bench_df["NetTimeVsRealReplay_s"] = (bench_df["MeanRaceTimeDeltaVsReal_s"] - real_base_t).round(2)
    bench_df.to_csv(ARTIFACTS_DIR / "val_benchmark_results.csv", index=False)
    print("\n=== VALIDATION SPLIT BENCHMARK (ALL 12 UNSEEN RACES) ===")
    print(
        bench_df[
            [
                "StrategyModel",
                "N_DriverRaces",
                "MeanFinalPosition",
                "MeanPositionsGained",
                "MeanPoints",
                "NetTimeVsRealReplay_s",
                "MeanStops",
                "SC_VSC_PitShare_pct",
                "RuleD_Compliance_pct",
            ]
        ].to_string(index=False)
    )

    # Slice analysis: SC/VSC races vs Clean Dry races
    sc_val_eps = [ep for ep in val_episodes if int(np.any((ep["inc_seq"] == 2) | (ep["inc_seq"] == 3)))]
    dry_val_eps = [ep for ep in val_episodes if not int(np.any((ep["inc_seq"] == 2) | (ep["inc_seq"] == 3)))]
    for slice_name, slice_eps in [("SC/VSC Races", sc_val_eps), ("Clean Green Races", dry_val_eps)]:
        if not slice_eps:
            continue
        s_rows = []
        for label, fn, is_real in configs:
            r = evaluate_policy_on_episodes(sim, slice_eps, policy_fn=fn, replay_real_pits=is_real)
            s_rows.append({"StrategyModel": label, **r})
        sdf = pd.DataFrame(s_rows)
        sdf["NetTimeVsRealReplay_s"] = (sdf["MeanRaceTimeDeltaVsReal_s"] - sdf.loc[0, "MeanRaceTimeDeltaVsReal_s"]).round(2)
        print(f"\n=== SLICE: {slice_name} ({len(slice_eps)} races) ===")
        print(sdf[["StrategyModel", "N_DriverRaces", "MeanFinalPosition", "MeanPoints", "NetTimeVsRealReplay_s", "MeanStops", "SC_VSC_PitShare_pct"]].to_string(index=False))

    # 5. Generate Global & Local SHAP Plots (Maskable PPO + DDQN)
    generate_shap_plots(dqn_net, ppo_net, sim, X_bc, df, splits)

    print(f"\nAll pilot models, benchmarks, and SHAP explanations completed in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
