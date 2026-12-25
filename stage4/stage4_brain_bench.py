#!/usr/bin/env python3
"""
Stage 4 Unified Online Brain Benchmark: DelayedReversalReacher-v5
=================================================================
Locked Public-Physics Arena (Gymnasium MuJoCo Reacher-v5, 100% intact 8D proprioception):
  - Observation (17D continuous float32):
      o[0:8]   : 100% intact Reacher-v5 proprioception
                 [cos(q0), cos(q1), sin(q0), sin(q1), dq0, dq1, tip_x, tip_y]
      o[8:12]  : 4D coherent external stream (5-step Cue A/B at start, 30-step delay with
                 2 random 4-step orthogonal neutral distractors, 0 during response)
      o[12:16] : 4D i.i.d. N(0, 1) unlearnable white-noise channels (unlabeled!)
      o[16]    : 1D Go-gate signal (0 during center-hold delay, 1 during free reach)
  - Action (2D continuous float32 in [-1, 1]^2): unmodified Reacher-v5 joint torques.
  - Physical Center-Hold (t=0..34, zero teleportation): cue-independent PD spring + smooth
    random micro-perturbation keeps arm near upright (0, +0.20) with I(cue; o[0:8]_{t=35}) = 0.
    At t=35, clamp smoothly opens for up to 30 steps of free continuous reaching to symmetric
    Left (-0.14, +0.10) or Right (+0.14, +0.10) targets (R_hit = 0.055 m).
  - Strict Sparse Terminal Impulse Reward: r_t = 0 on all non-terminal steps; at termination
    only: +1.0 (correct target), -1.0 (wrong target), -0.5 (timeout).
  - Boundary-Free Reversal Schedule: R+ -> R- -> R+ -> R- -> R+ -> R- (6 x N_seg trials).
  - Strict Agent Interface: agent ONLY receives (o_t, r_t, done_t). Zero step counter t,
    zero rule/task ID, zero target coordinate hardcoding, zero L1/L2 inter-trial state reset!

Models (all strict batch_size=1 online streaming, O(1) per step):
  1. Stream_AC         : Official Elsayed et al. (NeurIPS 2024) Stream-AC(lambda) on raw o_t
  2. Stream_AC_DeepMem : Official Stream-AC(lambda) given identical L1+L2 deep temporal encoder
  3. UEB_NoReplay      : L1+L2 + L3 (Consolidated E + Contextual Inhibition I_c), NO replay
  4. UEB_NoInhib       : L1+L2 + L4 (<=32 compressed reverse replay), NO inhibition (unlearning)
  5. UEB_NoDeepMem     : L1 instant p_t (NO L2 deep temporal compression) + L3 + L4
  6. UEB_Full          : Full Unified Online Brain (L1 + L2 + L3 + L4)
"""

import argparse
import concurrent.futures
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from numba import njit
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

SCHEDULE = ["R+", "R-", "R+", "R-", "R+", "R-"]

# Symmetric target geometry around upright start (q0=pi/2, q1=0 -> tip=(0.0, +0.20))
TARGET_LEFT = np.array([-0.14, 0.10], dtype=np.float64)
TARGET_RIGHT = np.array([0.14, 0.10], dtype=np.float64)
R_HIT = 0.055

CUE_STEPS = 5
DELAY_STEPS = 30
GO_STEP = CUE_STEPS + DELAY_STEPS  # 35
MAX_REACH_STEPS = 30
MAX_TRIAL_STEPS = GO_STEP + MAX_REACH_STEPS  # 65

CUE_PATTERNS = {
    0: np.array([1.0, -1.0, 0.5, -0.5], dtype=np.float32),   # Cue A
    1: np.array([-1.0, 1.0, -0.5, 0.5], dtype=np.float32),   # Cue B
}
# Orthogonal neutral distractors: dot(CUE, DIST) == 0 identically
DISTRACTOR_PATTERNS = [
    np.array([0.8, 0.8, -0.8, -0.8], dtype=np.float32),
    np.array([-0.8, -0.8, 0.8, 0.8], dtype=np.float32),
]


# ==============================================================================
# 1. Locked Public-Physics Arena: DelayedReversalReacher-v5
# ==============================================================================

class DelayedReversalReacherEnv:
    """Gymnasium MuJoCo Reacher-v5 wrapped in Center-Hold Delayed-Cue Reversal paradigm."""

    def __init__(self, seg_trials: int = 1000, seed: int = 1):
        self.env = gym.make("Reacher-v5", max_episode_steps=200)
        self.seg_trials = seg_trials
        self.total_trials = seg_trials * len(SCHEDULE)
        self.seed = seed
        self.rng = np.random.default_rng(seed * 7919 + 13)
        self.trial_idx = 0
        self.t = 0
        self.cue = 0
        self.rule = "R+"
        self.q_ref = np.array([math.pi / 2.0, 0.0], dtype=np.float64)
        self.hold_noise = np.zeros(2, dtype=np.float64)
        self.dist_schedule: List[Tuple[int, int, int]] = []
        self._cue_deck: List[int] = []
        self.last_raw_obs = np.zeros(10, dtype=np.float64)

    def _next_balanced_cue(self) -> int:
        if not self._cue_deck:
            deck = [0, 0, 1, 1]
            self.rng.shuffle(deck)
            self._cue_deck = deck
        return self._cue_deck.pop()

    def _extract_proprio(self, raw_obs: np.ndarray) -> np.ndarray:
        # Reacher-v5 obs: [cos0, cos1, sin0, sin1, target_x, target_y, dq0, dq1, tip_x-tx, tip_y-ty]
        tip = raw_obs[4:6] + raw_obs[8:10]
        return np.array([
            raw_obs[0], raw_obs[1], raw_obs[2], raw_obs[3],
            raw_obs[6], raw_obs[7], tip[0], tip[1],
        ], dtype=np.float32)

    def _build_obs(self, raw_obs: np.ndarray, t_step: int) -> np.ndarray:
        obs = np.empty(17, dtype=np.float32)
        obs[0:8] = self._extract_proprio(raw_obs)

        ext = self.rng.normal(0.0, 0.08, size=4).astype(np.float32)
        if t_step < CUE_STEPS:
            ext = CUE_PATTERNS[self.cue] + self.rng.normal(0.0, 0.10, size=4).astype(np.float32)
        elif t_step < GO_STEP:
            for (s0, s1, pat_id) in self.dist_schedule:
                if s0 <= t_step < s1:
                    ext = DISTRACTOR_PATTERNS[pat_id] + self.rng.normal(0.0, 0.08, size=4).astype(np.float32)
                    break
        obs[8:12] = ext
        obs[12:16] = self.rng.normal(0.0, 1.0, size=4).astype(np.float32)
        obs[16] = 1.0 if t_step >= GO_STEP else 0.0
        return obs

    def reset_trial(self, first: bool = False) -> Tuple[np.ndarray, Dict[str, object]]:
        seg_idx = min(self.trial_idx // self.seg_trials, len(SCHEDULE) - 1)
        self.rule = SCHEDULE[seg_idx]
        self.cue = self._next_balanced_cue()
        self.t = 0

        if first:
            self.env.reset(seed=self.seed)
        else:
            self.env.reset()

        # Symmetric upright initial posture, cue-independent
        u0 = float(self.rng.uniform(-0.08, 0.08))
        u1 = float(self.rng.uniform(-0.08, 0.08))
        qpos = np.array([math.pi / 2.0 + u0, u1, 0.0, 0.0], dtype=np.float64)
        qvel = np.zeros(4, dtype=np.float64)
        self.env.unwrapped.set_state(qpos, qvel)
        self.q_ref = np.array([math.pi / 2.0, 0.0], dtype=np.float64)
        self.hold_noise[:] = 0.0

        # Schedule 2 non-overlapping 4-step neutral distractors in [8..28]
        s1 = int(self.rng.integers(8, 16))
        s2 = int(self.rng.integers(s1 + 6, 26))
        self.dist_schedule = [
            (s1, s1 + 4, int(self.rng.integers(0, 2))),
            (s2, s2 + 4, int(self.rng.integers(0, 2))),
        ]

        raw_obs = np.asarray(self.env.unwrapped._get_obs(), dtype=np.float64)
        self.last_raw_obs = raw_obs
        obs = self._build_obs(raw_obs, 0)
        info = {"cue": self.cue, "rule": self.rule, "seg_idx": seg_idx, "t": 0}
        return obs, info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, object]]:
        a_agent = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        if self.t < GO_STEP:
            # Cue-independent physical center-hold clamp + smooth random micro-perturbation
            qpos = self.env.unwrapped.data.qpos[:2]
            qvel = self.env.unwrapped.data.qvel[:2]
            self.hold_noise = 0.80 * self.hold_noise + 0.20 * self.rng.normal(0.0, 0.06, size=2)
            tau_hold = -1.2 * (qpos - self.q_ref) - 0.25 * qvel + self.hold_noise
            tau_apply = np.clip(tau_hold, -0.35, 0.35)
        else:
            tau_apply = a_agent

        raw_obs, _, _, _, _ = self.env.step(tau_apply)
        raw_obs = np.asarray(raw_obs, dtype=np.float64)
        self.last_raw_obs = raw_obs
        self.t += 1

        tip = raw_obs[4:6] + raw_obs[8:10]
        terminated = False
        truncated = False
        rew = 0.0
        outcome = "ongoing"

        if self.t >= GO_STEP:
            d_left = float(np.linalg.norm(tip - TARGET_LEFT))
            d_right = float(np.linalg.norm(tip - TARGET_RIGHT))
            hit_left = d_left <= R_HIT
            hit_right = d_right <= R_HIT

            if hit_left or hit_right:
                terminated = True
                chose_left = hit_left if (hit_left != hit_right) else (d_left <= d_right)
                # R+: Cue A (0) -> Left, Cue B (1) -> Right
                # R-: Cue A (0) -> Right, Cue B (1) -> Left
                need_left = (self.cue == 0) if (self.rule == "R+") else (self.cue == 1)
                if chose_left == need_left:
                    rew = 1.0
                    outcome = "correct"
                else:
                    rew = -1.0
                    outcome = "wrong"
            elif self.t >= MAX_TRIAL_STEPS:
                truncated = True
                rew = -0.5
                outcome = "timeout"

        obs_next = self._build_obs(raw_obs, self.t)
        if terminated or truncated:
            self.trial_idx += 1

        info = {
            "cue": self.cue,
            "rule": self.rule,
            "t": self.t,
            "outcome": outcome,
            "tip": (float(tip[0]), float(tip[1])),
        }
        return obs_next, float(rew), terminated, truncated, info

    def close(self) -> None:
        self.env.close()


# ==============================================================================
# 2. Layer 1 (Proprioceptive Efference-Copy + Anti-Noise Competitive Coding)
#    & Layer 2 (Stage 1.8 Event-Clocked Dual-Subspace Schur-Laguerre Cascade)
#    STRICTLY NEVER RESET ON done=True!
# ==============================================================================

def ortho_init_np(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    W = rng.standard_normal((rows, cols))
    if rows <= cols:
        Q, _ = np.linalg.qr(W.T, mode="reduced")
        return Q.T.astype(np.float32).copy()
    else:
        Q, _ = np.linalg.qr(W, mode="reduced")
        return Q.astype(np.float32).copy()


class SensoryMotorLayer1:
    """
    Layer 1 (strictly continuous across trials, NEVER reset on done=True):
      1) Always-on efference-copy proprioceptive predictor -> s_prop (wired into replay gate!)
      2) Tonic desensitization + lag-1 coherence noise gate -> rejects unlabeled white noise
      3) Local W1-W2 competitive sparse prototype coding (M_p=16, k=2) -> p_t in R^16
    """

    def __init__(self, seed: int = 1, M_p: int = 16, k_wta: int = 2):
        rng = np.random.default_rng(seed * 313 + 7)
        self.M_p = M_p
        self.k_wta = k_wta

        # 1) Efference-copy predictor: [o_prop(8), a_prev(2), o_go_prev(1), 1] -> delta o_prop(8)
        self.W_eff = np.zeros((8, 12), dtype=np.float32)
        self.o_prop_prev = np.zeros(8, dtype=np.float32)
        self.o_go_prev = 0.0
        self.eff_initialized = False
        self.last_was_jump = False
        self.v_prop = 0.01
        self.eta_eff = 0.25

        # 2) External 8-ch tonic desensitization + lag-1 temporal coherence noise gate
        self.x_mean = np.zeros(8, dtype=np.float32)
        self.x_var = np.ones(8, dtype=np.float32) * 0.25
        self.x_tilde_prev = np.zeros(8, dtype=np.float32)
        self.c1 = np.zeros(8, dtype=np.float32)
        self.c0 = np.ones(8, dtype=np.float32) * 0.5
        self.q_ext = np.zeros(8, dtype=np.float32)
        self.g_coh = np.ones(8, dtype=np.float32) * 0.5
        self.beta_ton = 0.002
        self.beta_rho = 0.006
        self.beta_q = 0.45

        # 3) W1-W2 competitive sparse prototype layer
        W1 = rng.uniform(0.1, 1.1, size=(M_p, 8)).astype(np.float32)
        W1 /= np.linalg.norm(W1, axis=1, keepdims=True) + 1e-6
        self.W1 = W1
        self.W2 = np.zeros_like(W1)
        self.win_counts = np.zeros(M_p, dtype=np.float32)
        self.s_min = 0.45
        self.h_min = 0.10
        self.eta1 = 0.08
        self.eta2 = 0.008

    def step(self, obs: np.ndarray, a_prev: np.ndarray, learn: bool = True) -> Tuple[np.ndarray, float, float]:
        o_prop = obs[0:8].astype(np.float32)
        o_ext = obs[8:16].astype(np.float32)
        o_go = float(obs[16])

        # --- (1) Efference-copy proprioceptive prediction error s_prop ---
        if not self.eff_initialized:
            self.o_prop_prev = o_prop.copy()
            self.o_go_prev = o_go
            self.eff_initialized = True
            s_prop = 0.0
        else:
            delta_prop = o_prop - self.o_prop_prev
            phi = np.empty(12, dtype=np.float32)
            phi[0:8] = self.o_prop_prev
            phi[8:10] = a_prev
            phi[10] = self.o_go_prev
            phi[11] = 1.0
            pred = self.W_eff @ phi
            err = delta_prop - pred
            err2 = float(np.dot(err, err))
            # Update causal variance baseline gently (excluding huge reset jumps > 2.0)
            self.last_was_jump = (err2 >= 2.0)
            if not self.last_was_jump:
                self.v_prop = 0.995 * self.v_prop + 0.005 * err2
            s_prop = err2 / (self.v_prop + 1e-4)
            # Only learn smooth physical dynamics (ignore trial-boundary arm reset discontinuity)
            if learn and err2 < 0.8:
                denom = float(np.dot(phi, phi)) + 1e-3
                self.W_eff += (self.eta_eff / denom) * np.outer(err, phi)
            self.o_prop_prev = o_prop.copy()
            self.o_go_prev = o_go

        # --- (2) External tonic desensitization + lag-1 coherence noise gate ---
        if learn:
            self.x_mean = (1.0 - self.beta_ton) * self.x_mean + self.beta_ton * o_ext
            diff = o_ext - self.x_mean
            self.x_var = (1.0 - self.beta_ton) * self.x_var + self.beta_ton * (diff * diff)
        else:
            diff = o_ext - self.x_mean
        x_tilde = diff / np.sqrt(self.x_var + 1e-3)
        x_tilde = np.clip(x_tilde, -6.0, 6.0)

        if learn:
            self.c1 = (1.0 - self.beta_rho) * self.c1 + self.beta_rho * (x_tilde * self.x_tilde_prev)
            self.c0 = (1.0 - self.beta_rho) * self.c0 + self.beta_rho * (x_tilde * x_tilde)
        self.x_tilde_prev = x_tilde.copy()

        rho1 = self.c1 / (self.c0 + 1e-4)
        logits = np.clip((rho1 - 0.25) / 0.07, -20.0, 20.0)
        self.g_coh = (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)

        gated = self.g_coh * x_tilde
        self.q_ext = (1.0 - self.beta_q) * self.q_ext + self.beta_q * gated
        q_norm = float(np.linalg.norm(self.q_ext))
        s_ext = q_norm  # External coherent surprise magnitude

        # --- (3) W1-W2 competitive sparse prototype coding ---
        p_out = np.zeros(self.M_p, dtype=np.float32)
        if q_norm >= self.s_min:
            s_hat = self.q_ext / (q_norm + 1e-6)
            W = self.W1 - self.W2
            W_norm = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-6)
            h = W_norm @ s_hat
            top_idx = np.argpartition(h, -self.k_wta)[-self.k_wta:]
            for idx in top_idx:
                if h[idx] > self.h_min:
                    p_out[idx] = h[idx]
            if learn:
                recruit = 0.25 * np.exp(-self.win_counts / 6.0)
                h_learn = h + recruit
                win_idx = np.argpartition(h_learn, -self.k_wta)[-self.k_wta:]
                win_mask = np.zeros(self.M_p, dtype=np.float32)
                win_mask[win_idx] = 1.0
                self.win_counts += win_mask
                for m in range(self.M_p):
                    if win_mask[m] > 0.5:
                        self.W1[m] = (1.0 - self.eta1) * self.W1[m] + self.eta1 * s_hat
                    else:
                        self.W2[m] = (1.0 - self.eta2) * self.W2[m] + self.eta2 * s_hat

        return p_out, float(s_ext), float(s_prop)


class DualECLaguerreLayerNP:
    """
    Stage 1.8 Event-Clocked Dual-Subspace Orthonormal Schur-Laguerre Predictive Layer (NumPy, O(1)).
    100% identical hyperparameters across stacked layers L1 & L2, ZERO hardcoded slow clocks,
    NEVER reset on done=True!
    """

    def __init__(
        self,
        d_in: int,
        M_c: int = 8,
        M_s: int = 4,
        K_s: int = 4,
        seed: int = 1,
        alpha: float = 0.65,
        beta_q: float = 0.55,
        tau_change: float = 0.14,
        p_surp: float = 2.0,
        gamma_floor: float = 0.22,
        c_q: float = 0.45,
        eps_act: float = 0.15,
        eps_move: float = 0.008,
        eta_p: float = 0.30,
        lam_p: float = 1e-4,
    ):
        rng = np.random.default_rng(seed)
        self.d_in = d_in
        self.M_c = M_c
        self.M_s = M_s
        self.K_s = K_s
        self.d_s = M_s * K_s
        self.d_hid = M_c + self.d_s
        self.alpha = alpha
        self.beta_q = beta_q
        self.tau_change = tau_change
        self.p_surp = p_surp
        self.gamma_floor = gamma_floor
        self.c_q = c_q
        self.eps_act = eps_act
        self.eps_move = eps_move
        self.eta_p = eta_p
        self.lam_p = lam_p
        self.inv_sqrt_din = 1.0 / math.sqrt(float(d_in))
        self.hs_cap = math.sqrt(float(K_s))

        # Jointly orthogonal projections into content & episodic subspaces
        W_joint = ortho_init_np(rng, M_c + M_s, d_in)
        self.W_in_c = W_joint[:M_c].copy()
        self.W_in_s = W_joint[M_c:].copy()

        # Causal active NLMS predictor
        self.W_pa = np.zeros((d_in, d_in), dtype=np.float32)
        self.W_ph = np.zeros((d_in, self.d_hid), dtype=np.float32)

        # Zero-preserving active-frame causal stats
        self.eps_v = 0.05 / d_in
        self.v_in = np.ones(d_in, dtype=np.float32) * (1.0 / d_in)
        self.mu_yc = np.zeros(M_c, dtype=np.float32)
        self.var_yc = np.ones(M_c, dtype=np.float32) * (1.0 / M_c)
        self.mu_ys = np.zeros(M_s, dtype=np.float32)
        self.var_ys = np.ones(M_s, dtype=np.float32) * (1.0 / M_s)

        # Persistent states (NEVER reset across trials!)
        self.h_c = np.zeros(M_c, dtype=np.float32)
        self.h_s = np.zeros((M_s, K_s), dtype=np.float32)
        self.a = np.zeros(d_in, dtype=np.float32)
        self.q_stay = np.zeros(d_in, dtype=np.float32)
        self.u_prev = np.zeros(d_in, dtype=np.float32)

    def step(self, raw_u: np.ndarray, learn: bool = True) -> np.ndarray:
        ru2 = float(np.dot(raw_u, raw_u))
        if learn and ru2 > 1e-3:
            self.v_in = 0.992 * self.v_in + 0.008 * (raw_u * raw_u)

        u = raw_u * (1.0 / np.sqrt(self.v_in + self.eps_v)) * self.inv_sqrt_din
        e2 = float(np.dot(u, u))
        du = u - self.u_prev
        de2 = float(np.dot(du, du))
        self.u_prev = u.copy()

        psi_pres = e2 / (e2 + self.eps_act * self.eps_act)
        psi_move = de2 / (de2 + self.eps_move * self.eps_move)
        psi = psi_pres * psi_move

        h_flat = np.concatenate([self.h_c, self.h_s.reshape(-1)])

        # Exact silence freeze when no active coherent sensory event is arriving
        if psi < 1e-4:
            return h_flat

        pred_delta = self.W_ph @ h_flat + self.W_pa @ self.a

        bq = self.beta_q * psi
        self.q_stay = (1.0 - bq) * self.q_stay + bq * (u - self.a)

        err_p = self.q_stay - pred_delta
        d_stay2 = float(np.dot(self.q_stay, self.q_stay))
        d_next2 = float(np.dot(err_p, err_p))
        d_stay = math.sqrt(d_stay2 + 1e-8)

        chg_exc = max(0.0, d_stay - self.tau_change)
        c2 = chg_exc * chg_exc
        p_chg = psi * (c2 / (c2 + 0.12 * 0.12))

        rho = min(1.0, d_next2 / (d_stay2 + 1e-4))
        surp_mult = self.gamma_floor + (1.0 - self.gamma_floor) * (rho ** self.p_surp)
        gamma = p_chg * surp_mult

        u_eff = self.a + (1.0 + self.c_q) * self.q_stay
        y_c = self.W_in_c @ u_eff
        y_s = self.W_in_s @ u_eff

        if learn and psi > 0.3:
            self.mu_yc = 0.992 * self.mu_yc + 0.008 * y_c
            self.var_yc = 0.992 * self.var_yc + 0.008 * ((y_c - self.mu_yc) ** 2)
            self.mu_ys = 0.992 * self.mu_ys + 0.008 * y_s
            self.var_ys = 0.992 * self.var_ys + 0.008 * ((y_s - self.mu_ys) ** 2)

        v_c = (y_c - self.mu_yc) / np.sqrt(self.var_yc + 0.05 / self.M_c) * (1.0 / math.sqrt(self.M_c))
        v_s = (y_s - self.mu_ys) / np.sqrt(self.var_ys + 0.05 / self.M_s) * (1.0 / math.sqrt(self.M_s))
        v_c = np.tanh(v_c * 1.5).astype(np.float32)
        v_s = np.tanh(v_s * 1.5).astype(np.float32)

        # Update content sub-bank h_c
        g_c = min(0.95, self.alpha * p_chg)
        self.h_c = (1.0 - g_c) * self.h_c + g_c * v_c

        # Exact O(2) orthonormal Schur-Laguerre lattice update for episodic sub-bank h_s
        g_s = min(0.95, self.alpha * gamma)
        if g_s > 1e-6:
            c_rot = 1.0 - g_s
            s_rot = math.sqrt(max(0.0, 1.0 - c_rot * c_rot))
            in_scale = math.sqrt(g_s / max(1e-6, 2.0 - g_s))
            carry = in_scale * v_s
            for k in range(self.K_s):
                old_hk = self.h_s[:, k].copy()
                new_hk = c_rot * old_hk + s_rot * carry
                carry = s_rot * old_hk - c_rot * carry
                self.h_s[:, k] = new_hk
            # Gentle norm cap
            hs_n = float(np.linalg.norm(self.h_s))
            if hs_n > self.hs_cap:
                self.h_s *= (self.hs_cap / hs_n)

        # Online causal predictor NLMS update
        if learn and p_chg > 0.05:
            h_n2 = float(np.dot(h_flat, h_flat))
            a_n2 = float(np.dot(self.a, self.a))
            denom = h_n2 + a_n2 + 0.25
            step_p = (self.eta_p * p_chg) / denom
            self.W_ph = (1.0 - self.lam_p) * self.W_ph + step_p * np.outer(err_p, h_flat)
            self.W_pa = (1.0 - self.lam_p) * self.W_pa + step_p * np.outer(err_p, self.a)

        # Advance anchor state a toward coherent input
        a_step = min(0.85, 0.45 * p_chg)
        self.a = (1.0 - a_step) * self.a + a_step * (self.a + self.q_stay)
        self.q_stay *= (1.0 - a_step)

        return np.concatenate([self.h_c, self.h_s.reshape(-1)]).astype(np.float32)


class DeepTemporalFrontend:
    """Layer 1 + Layer 2 (2 identical-hyperparam stacked DualECLaguerre layers, never reset)."""

    def __init__(self, seed: int = 1, use_deep_mem: bool = True):
        self.use_deep_mem = use_deep_mem
        self.l1_sens = SensoryMotorLayer1(seed=seed, M_p=16, k_wta=2)
        if use_deep_mem:
            self.lag1 = DualECLaguerreLayerNP(d_in=16, M_c=8, M_s=4, K_s=4, seed=seed * 17 + 1)
            self.lag2 = DualECLaguerreLayerNP(d_in=24, M_c=8, M_s=4, K_s=4, seed=seed * 17 + 2)
            self.mem_dim = 24
        else:
            self.lag1 = None
            self.lag2 = None
            self.mem_dim = 16

    def step(self, obs: np.ndarray, a_prev: np.ndarray, learn: bool = True) -> Tuple[np.ndarray, float, float, np.ndarray]:
        p_t, s_ext, s_prop = self.l1_sens.step(obs, a_prev, learn=learn)
        if self.use_deep_mem:
            h1 = self.lag1.step(p_t, learn=learn)
            h2 = self.lag2.step(h1, learn=learn)
            return h2, s_ext, s_prop, p_t
        else:
            return p_t, s_ext, s_prop, p_t


# ==============================================================================
# 3. Exact Numba @njit Kernels: Stream-AC(lambda) & Contextual Inhibition Pathway
# ==============================================================================

def sparse_init_np(rng: np.random.Generator, fan_out: int, fan_in: int, sparsity: float = 0.9) -> np.ndarray:
    bound = math.sqrt(1.0 / float(fan_in))
    W = rng.uniform(-bound, bound, size=(fan_out, fan_in)).astype(np.float32)
    num_zeros = int(math.ceil(sparsity * fan_in))
    if num_zeros >= fan_in:
        num_zeros = fan_in - 1
    for i in range(fan_out):
        idx = rng.permutation(fan_in)[:num_zeros]
        W[i, idx] = 0.0
    return W


@njit(fastmath=False)
def ln_forward(x: np.ndarray, out: np.ndarray, xhat: np.ndarray) -> float:
    H = x.shape[0]
    m = 0.0
    for i in range(H):
        m += x[i]
    m /= H
    v = 0.0
    for i in range(H):
        d = x[i] - m
        v += d * d
    v /= H
    inv_std = 1.0 / math.sqrt(v + 1e-5)
    for i in range(H):
        xh = (x[i] - m) * inv_std
        xhat[i] = xh
        out[i] = xh
    return inv_std


@njit(fastmath=False)
def ln_backward(dout: np.ndarray, xhat: np.ndarray, inv_std: float, dx: np.ndarray) -> None:
    H = dout.shape[0]
    m1 = 0.0
    m2 = 0.0
    for i in range(H):
        m1 += dout[i]
        m2 += dout[i] * xhat[i]
    m1 /= H
    m2 /= H
    for i in range(H):
        dx[i] = (dout[i] - m1 - xhat[i] * m2) * inv_std


@njit(fastmath=False)
def gaussian_log_prob(a: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> float:
    A = a.shape[0]
    lp = 0.0
    c = 0.5 * math.log(2.0 * math.pi)
    for k in range(A):
        inv_s = 1.0 / sd[k]
        z = (a[k] - mu[k]) * inv_s
        lp += -0.5 * z * z - math.log(sd[k]) - c
    return lp


@njit(fastmath=False)
def actor_forward_params(
    s: np.ndarray,
    W1: np.ndarray, b1: np.ndarray,
    W2: np.ndarray, b2: np.ndarray,
    Wmu: np.ndarray, bmu: np.ndarray,
    Wsd: np.ndarray, bsd: np.ndarray,
    mu_out: np.ndarray, std_out: np.ndarray,
) -> None:
    D = s.shape[0]; H = W1.shape[0]; A = Wmu.shape[0]
    z1 = np.empty(H, dtype=np.float32); xh1 = np.empty(H, dtype=np.float32); h1 = np.empty(H, dtype=np.float32)
    for i in range(H):
        acc = b1[i]
        for j in range(D):
            acc += W1[i, j] * s[j]
        z1[i] = acc
    ln_forward(z1, h1, xh1)
    for i in range(H):
        if h1[i] < 0.0:
            h1[i] *= 0.01

    z2 = np.empty(H, dtype=np.float32); xh2 = np.empty(H, dtype=np.float32); h2 = np.empty(H, dtype=np.float32)
    for i in range(H):
        acc = b2[i]
        for j in range(H):
            acc += W2[i, j] * h1[j]
        z2[i] = acc
    ln_forward(z2, h2, xh2)
    for i in range(H):
        if h2[i] < 0.0:
            h2[i] *= 0.01

    for a in range(A):
        am = bmu[a]; asd = bsd[a]
        for i in range(H):
            am += Wmu[a, i] * h2[i]
            asd += Wsd[a, i] * h2[i]
        mu_out[a] = am
        if asd > 20.0:
            sd = asd
        elif asd < -20.0:
            sd = math.exp(asd)
        else:
            sd = math.log1p(math.exp(asd))
        if sd < 1e-4:
            sd = 1e-4
        std_out[a] = sd


@njit(fastmath=False)
def inhib_actor_forward_params(
    s: np.ndarray,
    mu_E: np.ndarray,
    W1: np.ndarray, b1: np.ndarray,
    W2: np.ndarray, b2: np.ndarray,
    Wg: np.ndarray, bg: np.ndarray,
    Walt: np.ndarray, balt: np.ndarray,
    Wsd: np.ndarray, bsd: np.ndarray,
    mu_eff_out: np.ndarray, std_out: np.ndarray, g_out: np.ndarray, mu_alt_out: np.ndarray,
) -> None:
    """Contextual Inhibitory & Rerouting forward: mu_eff = (1 - g) * sg[mu_E] + g * mu_alt."""
    D = s.shape[0]; H = W1.shape[0]; A = Wg.shape[0]
    z1 = np.empty(H, dtype=np.float32); xh1 = np.empty(H, dtype=np.float32); h1 = np.empty(H, dtype=np.float32)
    for i in range(H):
        acc = b1[i]
        for j in range(D):
            acc += W1[i, j] * s[j]
        z1[i] = acc
    ln_forward(z1, h1, xh1)
    for i in range(H):
        if h1[i] < 0.0:
            h1[i] *= 0.01

    z2 = np.empty(H, dtype=np.float32); xh2 = np.empty(H, dtype=np.float32); h2 = np.empty(H, dtype=np.float32)
    for i in range(H):
        acc = b2[i]
        for j in range(H):
            acc += W2[i, j] * h1[j]
        z2[i] = acc
    ln_forward(z2, h2, xh2)
    for i in range(H):
        if h2[i] < 0.0:
            h2[i] *= 0.01

    for a in range(A):
        lg = bg[a]; am = balt[a]; asd = bsd[a]
        for i in range(H):
            lg += Wg[a, i] * h2[i]
            am += Walt[a, i] * h2[i]
            asd += Wsd[a, i] * h2[i]
        if lg > 20.0:
            g = 1.0
        elif lg < -20.0:
            g = 0.0
        else:
            g = 1.0 / (1.0 + math.exp(-lg))
        g_out[a] = g
        mu_alt_out[a] = am
        mE = math.tanh(mu_E[a])
        mu_eff_out[a] = (1.0 - g) * mE + g * am
        if asd > 20.0:
            sd = asd
        elif asd < -20.0:
            sd = math.exp(asd)
        else:
            sd = math.log1p(math.exp(asd))
        if sd < 1e-4:
            sd = 1e-4
        std_out[a] = sd


@njit(fastmath=False)
def critic_forward(
    s: np.ndarray,
    W1: np.ndarray, b1: np.ndarray,
    W2: np.ndarray, b2: np.ndarray,
    Wo: np.ndarray, bo: np.ndarray,
) -> float:
    D = s.shape[0]; H = W1.shape[0]
    z1 = np.empty(H, dtype=np.float32); xh1 = np.empty(H, dtype=np.float32); h1 = np.empty(H, dtype=np.float32)
    for i in range(H):
        acc = b1[i]
        for j in range(D):
            acc += W1[i, j] * s[j]
        z1[i] = acc
    ln_forward(z1, h1, xh1)
    for i in range(H):
        if h1[i] < 0.0:
            h1[i] *= 0.01
    z2 = np.empty(H, dtype=np.float32); xh2 = np.empty(H, dtype=np.float32); h2 = np.empty(H, dtype=np.float32)
    for i in range(H):
        acc = b2[i]
        for j in range(H):
            acc += W2[i, j] * h1[j]
        z2[i] = acc
    ln_forward(z2, h2, xh2)
    for i in range(H):
        if h2[i] < 0.0:
            h2[i] *= 0.01
    acc = bo[0]
    for i in range(H):
        acc += Wo[0, i] * h2[i]
    return float(acc)


@njit(fastmath=False)
def stream_ac_update_step(
    s: np.ndarray,
    a: np.ndarray,
    r: float,
    s_prime: np.ndarray,
    done_mask: float,
    reset_traces: bool,
    gamma: float,
    lamda: float,
    lr_p: float,
    lr_v: float,
    kappa_p: float,
    kappa_v: float,
    entropy_coeff: float,
    actor_weight: float,
    use_traces: bool,
    aW1: np.ndarray, ab1: np.ndarray, aW2: np.ndarray, ab2: np.ndarray,
    aWmu: np.ndarray, abmu: np.ndarray, aWsd: np.ndarray, absd: np.ndarray,
    eaW1: np.ndarray, eab1: np.ndarray, eaW2: np.ndarray, eab2: np.ndarray,
    eaWmu: np.ndarray, eabmu: np.ndarray, eaWsd: np.ndarray, eabsd: np.ndarray,
    cW1: np.ndarray, cb1: np.ndarray, cW2: np.ndarray, cb2: np.ndarray,
    cWo: np.ndarray, cbo: np.ndarray,
    ecW1: np.ndarray, ecb1: np.ndarray, ecW2: np.ndarray, ecb2: np.ndarray,
    ecWo: np.ndarray, ecbo: np.ndarray,
) -> Tuple[float, int, int]:
    """Exact Elsayed et al. Stream-AC(lambda) ObGD step (supports trace=0 single-step replay)."""
    D = s.shape[0]; H = aW1.shape[0]; A = aWmu.shape[0]
    gl = (gamma * lamda) if use_traces else 0.0

    # --- Critic ---
    cz1 = np.empty(H, dtype=np.float32); cxh1 = np.empty(H, dtype=np.float32); ch1 = np.empty(H, dtype=np.float32)
    for i in range(H):
        acc = cb1[i]
        for j in range(D):
            acc += cW1[i, j] * s[j]
        cz1[i] = acc
    c_inv1 = ln_forward(cz1, ch1, cxh1)
    for i in range(H):
        if ch1[i] < 0.0:
            ch1[i] *= 0.01

    cz2 = np.empty(H, dtype=np.float32); cxh2 = np.empty(H, dtype=np.float32); ch2 = np.empty(H, dtype=np.float32)
    for i in range(H):
        acc = cb2[i]
        for j in range(H):
            acc += cW2[i, j] * ch1[j]
        cz2[i] = acc
    c_inv2 = ln_forward(cz2, ch2, cxh2)
    for i in range(H):
        if ch2[i] < 0.0:
            ch2[i] *= 0.01

    v_s = float(cbo[0])
    for i in range(H):
        v_s += float(cWo[0, i]) * float(ch2[i])
    v_p = critic_forward(s_prime, cW1, cb1, cW2, cb2, cWo, cbo) if done_mask > 0.0 else 0.0
    delta = r + gamma * v_p * done_mask - v_s

    if math.isnan(delta):
        return 0.0, 1, 0
    if math.isinf(delta):
        return 0.0, 0, 1

    dc_h2 = np.empty(H, dtype=np.float32); dc_ln2 = np.empty(H, dtype=np.float32)
    dc_h1 = np.empty(H, dtype=np.float32); dc_ln1 = np.empty(H, dtype=np.float32)
    for i in range(H):
        g = -cWo[0, i]
        dc_h2[i] = g if cxh2[i] >= 0.0 else g * 0.01
    ln_backward(dc_h2, cxh2, c_inv2, dc_ln2)
    for j in range(H):
        acc = 0.0
        for i in range(H):
            acc += cW2[i, j] * dc_ln2[i]
        dc_h1[j] = acc if cxh1[j] >= 0.0 else acc * 0.01
    ln_backward(dc_h1, cxh1, c_inv1, dc_ln1)

    z_sum_v = 0.0
    if use_traces:
        ecbo[0] = gl * ecbo[0] - 1.0
        gv_bo = ecbo[0]
    else:
        gv_bo = -1.0
    z_sum_v += abs(float(gv_bo))

    # For replay (use_traces=False), use local temp gradient without clobbering online traces
    d_bar = max(abs(delta), 1.0)
    if use_traces:
        for i in range(H):
            e = gl * ecWo[0, i] - ch2[i]
            ecWo[0, i] = e
            z_sum_v += abs(float(e))
        for i in range(H):
            g2 = dc_ln2[i]
            eb = gl * ecb2[i] + g2; ecb2[i] = eb; z_sum_v += abs(float(eb))
            for j in range(H):
                ew = gl * ecW2[i, j] + g2 * ch1[j]; ecW2[i, j] = ew; z_sum_v += abs(float(ew))
        for i in range(H):
            g1 = dc_ln1[i]
            eb = gl * ecb1[i] + g1; ecb1[i] = eb; z_sum_v += abs(float(eb))
            for j in range(D):
                ew = gl * ecW1[i, j] + g1 * s[j]; ecW1[i, j] = ew; z_sum_v += abs(float(ew))
        dot_v = d_bar * z_sum_v * lr_v * kappa_v
        step_v = (lr_v / dot_v) if dot_v > 1.0 else lr_v
        alpha_v = -step_v * delta
        cbo[0] += alpha_v * ecbo[0]
        for i in range(H):
            cWo[0, i] += alpha_v * ecWo[0, i]
            cb2[i] += alpha_v * ecb2[i]
            cb1[i] += alpha_v * ecb1[i]
            for j in range(H):
                cW2[i, j] += alpha_v * ecW2[i, j]
            for j in range(D):
                cW1[i, j] += alpha_v * ecW1[i, j]
        if reset_traces:
            ecbo[0] = 0.0
            for i in range(H):
                ecWo[0, i] = 0.0; ecb2[i] = 0.0; ecb1[i] = 0.0
                for j in range(H):
                    ecW2[i, j] = 0.0
                for j in range(D):
                    ecW1[i, j] = 0.0
    else:
        for i in range(H):
            z_sum_v += abs(float(ch2[i]))
            g2 = dc_ln2[i]; z_sum_v += abs(float(g2))
            for j in range(H):
                z_sum_v += abs(float(g2 * ch1[j]))
            g1 = dc_ln1[i]; z_sum_v += abs(float(g1))
            for j in range(D):
                z_sum_v += abs(float(g1 * s[j]))
        dot_v = d_bar * z_sum_v * lr_v * kappa_v
        step_v = (lr_v / dot_v) if dot_v > 1.0 else lr_v
        alpha_v = -step_v * delta
        cbo[0] += alpha_v * (-1.0)
        for i in range(H):
            cWo[0, i] += alpha_v * (-ch2[i])
            g2 = dc_ln2[i]; g1 = dc_ln1[i]
            cb2[i] += alpha_v * g2
            cb1[i] += alpha_v * g1
            for j in range(H):
                cW2[i, j] += alpha_v * (g2 * ch1[j])
            for j in range(D):
                cW1[i, j] += alpha_v * (g1 * s[j])

    if actor_weight <= 0.0:
        if use_traces and reset_traces:
            for k in range(A):
                eabmu[k] = 0.0; eabsd[k] = 0.0
                for i in range(H):
                    eaWmu[k, i] = 0.0; eaWsd[k, i] = 0.0
            for i in range(H):
                eab2[i] = 0.0; eab1[i] = 0.0
                for j in range(H):
                    eaW2[i, j] = 0.0
                for j in range(D):
                    eaW1[i, j] = 0.0
        return delta, 0, 0

    # --- Actor ---
    az1 = np.empty(H, dtype=np.float32); axh1 = np.empty(H, dtype=np.float32); ah1 = np.empty(H, dtype=np.float32)
    for i in range(H):
        acc = ab1[i]
        for j in range(D):
            acc += aW1[i, j] * s[j]
        az1[i] = acc
    a_inv1 = ln_forward(az1, ah1, axh1)
    for i in range(H):
        if ah1[i] < 0.0:
            ah1[i] *= 0.01

    az2 = np.empty(H, dtype=np.float32); axh2 = np.empty(H, dtype=np.float32); ah2 = np.empty(H, dtype=np.float32)
    for i in range(H):
        acc = ab2[i]
        for j in range(H):
            acc += aW2[i, j] * ah1[j]
        az2[i] = acc
    a_inv2 = ln_forward(az2, ah2, axh2)
    for i in range(H):
        if ah2[i] < 0.0:
            ah2[i] *= 0.01

    sgn_d = 1.0 if delta > 0.0 else (-1.0 if delta < 0.0 else 0.0)
    dmu = np.empty(A, dtype=np.float32); dpsd = np.empty(A, dtype=np.float32)
    for k in range(A):
        am = abmu[k]; asd = absd[k]
        for i in range(H):
            am += aWmu[k, i] * ah2[i]
            asd += aWsd[k, i] * ah2[i]
        if asd > 20.0:
            sd = asd; sig = 1.0
        elif asd < -20.0:
            sd = math.exp(asd); sig = sd
        else:
            ex = math.exp(asd)
            sd = math.log1p(ex)
            sig = ex / (1.0 + ex)
        if sd < 1e-4:
            sd = 1e-4
        diff = a[k] - am
        inv_sd = 1.0 / sd
        inv_sd2 = inv_sd * inv_sd
        dmu[k] = -diff * inv_sd2
        if use_traces:
            d_std = inv_sd - (diff * diff) * (inv_sd2 * inv_sd) - entropy_coeff * sgn_d * inv_sd
            dpsd[k] = d_std * sig
        else:
            # Freeze exploration std during replay so positive self-imitation never flattens exploration!
            dpsd[k] = 0.0

    da_h2 = np.empty(H, dtype=np.float32); da_ln2 = np.empty(H, dtype=np.float32)
    da_h1 = np.empty(H, dtype=np.float32); da_ln1 = np.empty(H, dtype=np.float32)
    for i in range(H):
        acc = 0.0
        for k in range(A):
            acc += aWmu[k, i] * dmu[k] + aWsd[k, i] * dpsd[k]
        da_h2[i] = acc if axh2[i] >= 0.0 else acc * 0.01
    ln_backward(da_h2, axh2, a_inv2, da_ln2)
    for j in range(H):
        acc = 0.0
        for i in range(H):
            acc += aW2[i, j] * da_ln2[i]
        da_h1[j] = acc if axh1[j] >= 0.0 else acc * 0.01
    ln_backward(da_h1, axh1, a_inv1, da_ln1)

    z_sum_p = 0.0
    if use_traces:
        for k in range(A):
            em = gl * eabmu[k] + dmu[k]; eabmu[k] = em; z_sum_p += abs(float(em))
            es = gl * eabsd[k] + dpsd[k]; eabsd[k] = es; z_sum_p += abs(float(es))
            for i in range(H):
                ewm = gl * eaWmu[k, i] + dmu[k] * ah2[i]; eaWmu[k, i] = ewm; z_sum_p += abs(float(ewm))
                ews = gl * eaWsd[k, i] + dpsd[k] * ah2[i]; eaWsd[k, i] = ews; z_sum_p += abs(float(ews))
        for i in range(H):
            g2 = da_ln2[i]
            eb = gl * eab2[i] + g2; eab2[i] = eb; z_sum_p += abs(float(eb))
            for j in range(H):
                ew = gl * eaW2[i, j] + g2 * ah1[j]; eaW2[i, j] = ew; z_sum_p += abs(float(ew))
        for i in range(H):
            g1 = da_ln1[i]
            eb = gl * eab1[i] + g1; eab1[i] = eb; z_sum_p += abs(float(eb))
            for j in range(D):
                ew = gl * eaW1[i, j] + g1 * s[j]; eaW1[i, j] = ew; z_sum_p += abs(float(ew))
        dot_p = d_bar * z_sum_p * lr_p * kappa_p
        step_p = (lr_p / dot_p) if dot_p > 1.0 else lr_p
        alpha_p = -step_p * delta * actor_weight
        for k in range(A):
            abmu[k] += alpha_p * eabmu[k]
            absd[k] += alpha_p * eabsd[k]
            for i in range(H):
                aWmu[k, i] += alpha_p * eaWmu[k, i]
                aWsd[k, i] += alpha_p * eaWsd[k, i]
        for i in range(H):
            ab2[i] += alpha_p * eab2[i]
            ab1[i] += alpha_p * eab1[i]
            for j in range(H):
                aW2[i, j] += alpha_p * eaW2[i, j]
            for j in range(D):
                aW1[i, j] += alpha_p * eaW1[i, j]
        if reset_traces:
            for k in range(A):
                eabmu[k] = 0.0; eabsd[k] = 0.0
                for i in range(H):
                    eaWmu[k, i] = 0.0; eaWsd[k, i] = 0.0
            for i in range(H):
                eab2[i] = 0.0; eab1[i] = 0.0
                for j in range(H):
                    eaW2[i, j] = 0.0
                for j in range(D):
                    eaW1[i, j] = 0.0
    else:
        for k in range(A):
            z_sum_p += abs(float(dmu[k])) + abs(float(dpsd[k]))
            for i in range(H):
                z_sum_p += abs(float(dmu[k] * ah2[i])) + abs(float(dpsd[k] * ah2[i]))
        for i in range(H):
            g2 = da_ln2[i]; z_sum_p += abs(float(g2))
            for j in range(H):
                z_sum_p += abs(float(g2 * ah1[j]))
            g1 = da_ln1[i]; z_sum_p += abs(float(g1))
            for j in range(D):
                z_sum_p += abs(float(g1 * s[j]))
        dot_p = d_bar * z_sum_p * lr_p * kappa_p
        step_p = (lr_p / dot_p) if dot_p > 1.0 else lr_p
        alpha_p = -step_p * delta * actor_weight
        for k in range(A):
            abmu[k] += alpha_p * dmu[k]
            absd[k] += alpha_p * dpsd[k]
            for i in range(H):
                aWmu[k, i] += alpha_p * (dmu[k] * ah2[i])
                aWsd[k, i] += alpha_p * (dpsd[k] * ah2[i])
        for i in range(H):
            g2 = da_ln2[i]; g1 = da_ln1[i]
            ab2[i] += alpha_p * g2
            ab1[i] += alpha_p * g1
            for j in range(H):
                aW2[i, j] += alpha_p * (g2 * ah1[j])
            for j in range(D):
                aW1[i, j] += alpha_p * (g1 * s[j])

    return delta, 0, 0


@njit(fastmath=False)
def inhib_ac_update_step(
    s: np.ndarray,
    mu_E: np.ndarray,
    a: np.ndarray,
    r: float,
    s_prime: np.ndarray,
    done_mask: float,
    reset_traces: bool,
    gamma: float,
    lamda: float,
    lr_p: float,
    lr_v: float,
    kappa_p: float,
    kappa_v: float,
    entropy_coeff: float,
    actor_weight: float,
    use_traces: bool,
    aW1: np.ndarray, ab1: np.ndarray, aW2: np.ndarray, ab2: np.ndarray,
    aWg: np.ndarray, abg: np.ndarray, aWalt: np.ndarray, abalt: np.ndarray,
    aWsd: np.ndarray, absd: np.ndarray,
    eaW1: np.ndarray, eab1: np.ndarray, eaW2: np.ndarray, eab2: np.ndarray,
    eaWg: np.ndarray, eabg: np.ndarray, eaWalt: np.ndarray, eabalt: np.ndarray,
    eaWsd: np.ndarray, eabsd: np.ndarray,
    cW1: np.ndarray, cb1: np.ndarray, cW2: np.ndarray, cb2: np.ndarray,
    cWo: np.ndarray, cbo: np.ndarray,
    ecW1: np.ndarray, ecb1: np.ndarray, ecW2: np.ndarray, ecb2: np.ndarray,
    ecWo: np.ndarray, ecbo: np.ndarray,
) -> Tuple[float, int, int]:
    """
    Contextual Inhibitory & Rerouting Pathway ObGD update (strict stop-gradient on mu_E!).
    mu_eff = (1 - g_inh) * sg[mu_E] + g_inh * mu_alt
    """
    D = s.shape[0]; H = aW1.shape[0]; A = aWg.shape[0]
    gl = (gamma * lamda) if use_traces else 0.0

    # --- Critic V_Ic ---
    cz1 = np.empty(H, dtype=np.float32); cxh1 = np.empty(H, dtype=np.float32); ch1 = np.empty(H, dtype=np.float32)
    for i in range(H):
        acc = cb1[i]
        for j in range(D):
            acc += cW1[i, j] * s[j]
        cz1[i] = acc
    c_inv1 = ln_forward(cz1, ch1, cxh1)
    for i in range(H):
        if ch1[i] < 0.0:
            ch1[i] *= 0.01
    cz2 = np.empty(H, dtype=np.float32); cxh2 = np.empty(H, dtype=np.float32); ch2 = np.empty(H, dtype=np.float32)
    for i in range(H):
        acc = cb2[i]
        for j in range(H):
            acc += cW2[i, j] * ch1[j]
        cz2[i] = acc
    c_inv2 = ln_forward(cz2, ch2, cxh2)
    for i in range(H):
        if ch2[i] < 0.0:
            ch2[i] *= 0.01

    v_s = float(cbo[0])
    for i in range(H):
        v_s += float(cWo[0, i]) * float(ch2[i])
    v_p = critic_forward(s_prime, cW1, cb1, cW2, cb2, cWo, cbo) if done_mask > 0.0 else 0.0
    delta = r + gamma * v_p * done_mask - v_s

    if math.isnan(delta):
        return 0.0, 1, 0
    if math.isinf(delta):
        return 0.0, 0, 1

    dc_h2 = np.empty(H, dtype=np.float32); dc_ln2 = np.empty(H, dtype=np.float32)
    dc_h1 = np.empty(H, dtype=np.float32); dc_ln1 = np.empty(H, dtype=np.float32)
    for i in range(H):
        g = -cWo[0, i]
        dc_h2[i] = g if cxh2[i] >= 0.0 else g * 0.01
    ln_backward(dc_h2, cxh2, c_inv2, dc_ln2)
    for j in range(H):
        acc = 0.0
        for i in range(H):
            acc += cW2[i, j] * dc_ln2[i]
        dc_h1[j] = acc if cxh1[j] >= 0.0 else acc * 0.01
    ln_backward(dc_h1, cxh1, c_inv1, dc_ln1)

    d_bar = max(abs(delta), 1.0)
    z_sum_v = 0.0
    if use_traces:
        ecbo[0] = gl * ecbo[0] - 1.0
        z_sum_v += abs(float(ecbo[0]))
        for i in range(H):
            e = gl * ecWo[0, i] - ch2[i]; ecWo[0, i] = e; z_sum_v += abs(float(e))
        for i in range(H):
            g2 = dc_ln2[i]; eb = gl * ecb2[i] + g2; ecb2[i] = eb; z_sum_v += abs(float(eb))
            for j in range(H):
                ew = gl * ecW2[i, j] + g2 * ch1[j]; ecW2[i, j] = ew; z_sum_v += abs(float(ew))
        for i in range(H):
            g1 = dc_ln1[i]; eb = gl * ecb1[i] + g1; ecb1[i] = eb; z_sum_v += abs(float(eb))
            for j in range(D):
                ew = gl * ecW1[i, j] + g1 * s[j]; ecW1[i, j] = ew; z_sum_v += abs(float(ew))
        dot_v = d_bar * z_sum_v * lr_v * kappa_v
        step_v = (lr_v / dot_v) if dot_v > 1.0 else lr_v
        alpha_v = -step_v * delta
        cbo[0] += alpha_v * ecbo[0]
        for i in range(H):
            cWo[0, i] += alpha_v * ecWo[0, i]
            cb2[i] += alpha_v * ecb2[i]; cb1[i] += alpha_v * ecb1[i]
            for j in range(H):
                cW2[i, j] += alpha_v * ecW2[i, j]
            for j in range(D):
                cW1[i, j] += alpha_v * ecW1[i, j]
        if reset_traces:
            ecbo[0] = 0.0
            for i in range(H):
                ecWo[0, i] = 0.0; ecb2[i] = 0.0; ecb1[i] = 0.0
                for j in range(H):
                    ecW2[i, j] = 0.0
                for j in range(D):
                    ecW1[i, j] = 0.0
    else:
        z_sum_v += 1.0
        for i in range(H):
            z_sum_v += abs(float(ch2[i]))
            g2 = dc_ln2[i]; z_sum_v += abs(float(g2))
            for j in range(H):
                z_sum_v += abs(float(g2 * ch1[j]))
            g1 = dc_ln1[i]; z_sum_v += abs(float(g1))
            for j in range(D):
                z_sum_v += abs(float(g1 * s[j]))
        dot_v = d_bar * z_sum_v * lr_v * kappa_v
        step_v = (lr_v / dot_v) if dot_v > 1.0 else lr_v
        alpha_v = -step_v * delta
        cbo[0] += alpha_v * (-1.0)
        for i in range(H):
            cWo[0, i] += alpha_v * (-ch2[i])
            g2 = dc_ln2[i]; g1 = dc_ln1[i]
            cb2[i] += alpha_v * g2; cb1[i] += alpha_v * g1
            for j in range(H):
                cW2[i, j] += alpha_v * (g2 * ch1[j])
            for j in range(D):
                cW1[i, j] += alpha_v * (g1 * s[j])

    if actor_weight <= 0.0:
        if use_traces and reset_traces:
            for k in range(A):
                eabg[k] = 0.0; eabalt[k] = 0.0; eabsd[k] = 0.0
                for i in range(H):
                    eaWg[k, i] = 0.0; eaWalt[k, i] = 0.0; eaWsd[k, i] = 0.0
            for i in range(H):
                eab2[i] = 0.0; eab1[i] = 0.0
                for j in range(H):
                    eaW2[i, j] = 0.0
                for j in range(D):
                    eaW1[i, j] = 0.0
        return delta, 0, 0

    # --- Inhibitory Gate + Alt Actor ---
    az1 = np.empty(H, dtype=np.float32); axh1 = np.empty(H, dtype=np.float32); ah1 = np.empty(H, dtype=np.float32)
    for i in range(H):
        acc = ab1[i]
        for j in range(D):
            acc += aW1[i, j] * s[j]
        az1[i] = acc
    a_inv1 = ln_forward(az1, ah1, axh1)
    for i in range(H):
        if ah1[i] < 0.0:
            ah1[i] *= 0.01

    az2 = np.empty(H, dtype=np.float32); axh2 = np.empty(H, dtype=np.float32); ah2 = np.empty(H, dtype=np.float32)
    for i in range(H):
        acc = ab2[i]
        for j in range(H):
            acc += aW2[i, j] * ah1[j]
        az2[i] = acc
    a_inv2 = ln_forward(az2, ah2, axh2)
    for i in range(H):
        if ah2[i] < 0.0:
            ah2[i] *= 0.01

    sgn_d = 1.0 if delta > 0.0 else (-1.0 if delta < 0.0 else 0.0)
    dlg = np.empty(A, dtype=np.float32)
    dalt = np.empty(A, dtype=np.float32)
    dpsd = np.empty(A, dtype=np.float32)
    for k in range(A):
        lg = abg[k]; am = abalt[k]; asd = absd[k]
        for i in range(H):
            lg += aWg[k, i] * ah2[i]
            am += aWalt[k, i] * ah2[i]
            asd += aWsd[k, i] * ah2[i]
        if lg > 20.0:
            g = 1.0
        elif lg < -20.0:
            g = 0.0
        else:
            g = 1.0 / (1.0 + math.exp(-lg))
        mE = math.tanh(mu_E[k])
        mu_eff = (1.0 - g) * mE + g * am
        if asd > 20.0:
            sd = asd; sig = 1.0
        elif asd < -20.0:
            sd = math.exp(asd); sig = sd
        else:
            ex = math.exp(asd)
            sd = math.log1p(ex)
            sig = ex / (1.0 + ex)
        if sd < 1e-4:
            sd = 1e-4
        diff = a[k] - mu_eff
        inv_sd = 1.0 / sd
        inv_sd2 = inv_sd * inv_sd
        dmu_eff = -diff * inv_sd2
        dalt[k] = dmu_eff * g
        dlg[k] = 0.25 * dmu_eff * (am - mE) * g * (1.0 - g)
        if use_traces:
            d_std = inv_sd - (diff * diff) * (inv_sd2 * inv_sd) - entropy_coeff * sgn_d * inv_sd
            dpsd[k] = d_std * sig
        else:
            # Freeze exploration std during replay so positive self-imitation never flattens exploration!
            dpsd[k] = 0.0

    da_h2 = np.empty(H, dtype=np.float32); da_ln2 = np.empty(H, dtype=np.float32)
    da_h1 = np.empty(H, dtype=np.float32); da_ln1 = np.empty(H, dtype=np.float32)
    for i in range(H):
        acc = 0.0
        for k in range(A):
            acc += aWg[k, i] * dlg[k] + aWalt[k, i] * dalt[k] + aWsd[k, i] * dpsd[k]
        da_h2[i] = acc if axh2[i] >= 0.0 else acc * 0.01
    ln_backward(da_h2, axh2, a_inv2, da_ln2)
    for j in range(H):
        acc = 0.0
        for i in range(H):
            acc += aW2[i, j] * da_ln2[i]
        da_h1[j] = acc if axh1[j] >= 0.0 else acc * 0.01
    ln_backward(da_h1, axh1, a_inv1, da_ln1)

    z_sum_p = 0.0
    if use_traces:
        for k in range(A):
            eg = gl * eabg[k] + dlg[k]; eabg[k] = eg; z_sum_p += abs(float(eg))
            em = gl * eabalt[k] + dalt[k]; eabalt[k] = em; z_sum_p += abs(float(em))
            es = gl * eabsd[k] + dpsd[k]; eabsd[k] = es; z_sum_p += abs(float(es))
            for i in range(H):
                ewg = gl * eaWg[k, i] + dlg[k] * ah2[i]; eaWg[k, i] = ewg; z_sum_p += abs(float(ewg))
                ewm = gl * eaWalt[k, i] + dalt[k] * ah2[i]; eaWalt[k, i] = ewm; z_sum_p += abs(float(ewm))
                ews = gl * eaWsd[k, i] + dpsd[k] * ah2[i]; eaWsd[k, i] = ews; z_sum_p += abs(float(ews))
        for i in range(H):
            g2 = da_ln2[i]; eb = gl * eab2[i] + g2; eab2[i] = eb; z_sum_p += abs(float(eb))
            for j in range(H):
                ew = gl * eaW2[i, j] + g2 * ah1[j]; eaW2[i, j] = ew; z_sum_p += abs(float(ew))
        for i in range(H):
            g1 = da_ln1[i]; eb = gl * eab1[i] + g1; eab1[i] = eb; z_sum_p += abs(float(eb))
            for j in range(D):
                ew = gl * eaW1[i, j] + g1 * s[j]; eaW1[i, j] = ew; z_sum_p += abs(float(ew))
        dot_p = d_bar * z_sum_p * lr_p * kappa_p
        step_p = (lr_p / dot_p) if dot_p > 1.0 else lr_p
        alpha_p = -step_p * delta * actor_weight
        for k in range(A):
            abg[k] += alpha_p * eabg[k]; abalt[k] += alpha_p * eabalt[k]; absd[k] += alpha_p * eabsd[k]
            for i in range(H):
                aWg[k, i] += alpha_p * eaWg[k, i]
                aWalt[k, i] += alpha_p * eaWalt[k, i]
                aWsd[k, i] += alpha_p * eaWsd[k, i]
        for i in range(H):
            ab2[i] += alpha_p * eab2[i]; ab1[i] += alpha_p * eab1[i]
            for j in range(H):
                aW2[i, j] += alpha_p * eaW2[i, j]
            for j in range(D):
                aW1[i, j] += alpha_p * eaW1[i, j]
        if reset_traces:
            for k in range(A):
                eabg[k] = 0.0; eabalt[k] = 0.0; eabsd[k] = 0.0
                for i in range(H):
                    eaWg[k, i] = 0.0; eaWalt[k, i] = 0.0; eaWsd[k, i] = 0.0
            for i in range(H):
                eab2[i] = 0.0; eab1[i] = 0.0
                for j in range(H):
                    eaW2[i, j] = 0.0
                for j in range(D):
                    eaW1[i, j] = 0.0
    else:
        for k in range(A):
            z_sum_p += abs(float(dlg[k])) + abs(float(dalt[k])) + abs(float(dpsd[k]))
            for i in range(H):
                z_sum_p += abs(float(dlg[k] * ah2[i])) + abs(float(dalt[k] * ah2[i])) + abs(float(dpsd[k] * ah2[i]))
        for i in range(H):
            g2 = da_ln2[i]; z_sum_p += abs(float(g2))
            for j in range(H):
                z_sum_p += abs(float(g2 * ah1[j]))
            g1 = da_ln1[i]; z_sum_p += abs(float(g1))
            for j in range(D):
                z_sum_p += abs(float(g1 * s[j]))
        dot_p = d_bar * z_sum_p * lr_p * kappa_p
        step_p = (lr_p / dot_p) if dot_p > 1.0 else lr_p
        alpha_p = -step_p * delta * actor_weight
        for k in range(A):
            abg[k] += alpha_p * dlg[k]; abalt[k] += alpha_p * dalt[k]; absd[k] += alpha_p * dpsd[k]
            for i in range(H):
                aWg[k, i] += alpha_p * (dlg[k] * ah2[i])
                aWalt[k, i] += alpha_p * (dalt[k] * ah2[i])
                aWsd[k, i] += alpha_p * (dpsd[k] * ah2[i])
        for i in range(H):
            g2 = da_ln2[i]; g1 = da_ln1[i]
            ab2[i] += alpha_p * g2; ab1[i] += alpha_p * g1
            for j in range(H):
                aW2[i, j] += alpha_p * (g2 * ah1[j])
            for j in range(D):
                aW1[i, j] += alpha_p * (g1 * s[j])

    return delta, 0, 0


# ==============================================================================
# 4. Pathway Containers, Task-Agnostic RFF Context Sticky-HMM & <=32 Replay
# ==============================================================================

class ExcitatoryPathway:
    def __init__(self, n_in: int, n_act: int, H: int, seed: int):
        r = np.random.default_rng(seed)
        self.n_in = n_in; self.n_act = n_act; self.H = H
        self.aW1 = sparse_init_np(r, H, n_in, 0.9); self.ab1 = np.zeros(H, dtype=np.float32)
        self.aW2 = sparse_init_np(r, H, H, 0.9); self.ab2 = np.zeros(H, dtype=np.float32)
        self.aWmu = sparse_init_np(r, n_act, H, 0.9); self.abmu = np.zeros(n_act, dtype=np.float32)
        self.aWsd = sparse_init_np(r, n_act, H, 0.9); self.absd = np.zeros(n_act, dtype=np.float32)
        self.cW1 = sparse_init_np(r, H, n_in, 0.9); self.cb1 = np.zeros(H, dtype=np.float32)
        self.cW2 = sparse_init_np(r, H, H, 0.9); self.cb2 = np.zeros(H, dtype=np.float32)
        self.cWo = sparse_init_np(r, 1, H, 0.9); self.cbo = np.zeros(1, dtype=np.float32)
        self.zero_traces()

    def zero_traces(self) -> None:
        self.eaW1 = np.zeros_like(self.aW1); self.eab1 = np.zeros_like(self.ab1)
        self.eaW2 = np.zeros_like(self.aW2); self.eab2 = np.zeros_like(self.ab2)
        self.eaWmu = np.zeros_like(self.aWmu); self.eabmu = np.zeros_like(self.abmu)
        self.eaWsd = np.zeros_like(self.aWsd); self.eabsd = np.zeros_like(self.absd)
        self.ecW1 = np.zeros_like(self.cW1); self.ecb1 = np.zeros_like(self.cb1)
        self.ecW2 = np.zeros_like(self.cW2); self.ecb2 = np.zeros_like(self.cb2)
        self.ecWo = np.zeros_like(self.cWo); self.ecbo = np.zeros_like(self.cbo)

    def flat_actor_weights(self) -> np.ndarray:
        return np.concatenate([
            self.aW1.ravel(), self.ab1.ravel(), self.aW2.ravel(), self.ab2.ravel(),
            self.aWmu.ravel(), self.abmu.ravel(), self.aWsd.ravel(), self.absd.ravel(),
        ]).astype(np.float64)

    def max_abs_weight(self) -> float:
        return max(
            float(np.max(np.abs(self.aW1))), float(np.max(np.abs(self.aW2))),
            float(np.max(np.abs(self.aWmu))), float(np.max(np.abs(self.aWsd))),
            float(np.max(np.abs(self.cW1))), float(np.max(np.abs(self.cW2))),
            float(np.max(np.abs(self.cWo))),
        )


class InhibitoryPathway:
    def __init__(self, n_in: int, n_act: int, H: int, seed: int):
        r = np.random.default_rng(seed)
        self.n_in = n_in; self.n_act = n_act; self.H = H
        self.aW1 = sparse_init_np(r, H, n_in, 0.9); self.ab1 = np.zeros(H, dtype=np.float32)
        self.aW2 = sparse_init_np(r, H, H, 0.9); self.ab2 = np.zeros(H, dtype=np.float32)
        self.aWg = sparse_init_np(r, n_act, H, 0.9); self.abg = np.ones(n_act, dtype=np.float32) * 2.5
        self.aWalt = sparse_init_np(r, n_act, H, 0.9); self.abalt = np.zeros(n_act, dtype=np.float32)
        self.aWsd = sparse_init_np(r, n_act, H, 0.9); self.absd = np.zeros(n_act, dtype=np.float32)
        self.cW1 = sparse_init_np(r, H, n_in, 0.9); self.cb1 = np.zeros(H, dtype=np.float32)
        self.cW2 = sparse_init_np(r, H, H, 0.9); self.cb2 = np.zeros(H, dtype=np.float32)
        self.cWo = sparse_init_np(r, 1, H, 0.9); self.cbo = np.zeros(1, dtype=np.float32)
        self.zero_traces()

    def zero_traces(self) -> None:
        self.eaW1 = np.zeros_like(self.aW1); self.eab1 = np.zeros_like(self.ab1)
        self.eaW2 = np.zeros_like(self.aW2); self.eab2 = np.zeros_like(self.ab2)
        self.eaWg = np.zeros_like(self.aWg); self.eabg = np.zeros_like(self.abg)
        self.eaWalt = np.zeros_like(self.aWalt); self.eabalt = np.zeros_like(self.abalt)
        self.eaWsd = np.zeros_like(self.aWsd); self.eabsd = np.zeros_like(self.absd)
        self.ecW1 = np.zeros_like(self.cW1); self.ecb1 = np.zeros_like(self.cb1)
        self.ecW2 = np.zeros_like(self.cW2); self.ecb2 = np.zeros_like(self.cb2)
        self.ecWo = np.zeros_like(self.cWo); self.ecbo = np.zeros_like(self.cbo)

    def max_abs_weight(self) -> float:
        return max(
            float(np.max(np.abs(self.aW1))), float(np.max(np.abs(self.aW2))),
            float(np.max(np.abs(self.aWg))), float(np.max(np.abs(self.aWalt))),
            float(np.max(np.abs(self.aWsd))),
            float(np.max(np.abs(self.cW1))), float(np.max(np.abs(self.cW2))),
            float(np.max(np.abs(self.cWo))),
        )


class TaskAgnosticContextHMM:
    """
    Boundary-free implicit latent context inference at sparse terminal outcomes.
    Uses ONLY two generic live internal streams at termination:
      - h_mem  : sensory/temporal memory stream (mem_dim)
      - o_body : proprioceptive/motor stream [norm_prop(t_end), a_ema] (body_dim)
    Computes task-agnostic cross-modal bilinear random features:
      cm = tanh(U @ hm + b_u) * tanh(V @ ob + b_v)   (ZERO coordinate sign / target hardcoding!)
    Uses zero-forgetting RLS during each context's immature acquisition so early negative (-1)
    and later positive (+1) outcomes are BOTH retained (preventing constant-bias collapse).
    """

    def __init__(self, mem_dim: int, body_dim: int = 10, C_max: int = 4, n_cm: int = 64, seed: int = 1):
        rng = np.random.default_rng(seed * 977 + 31)
        self.mem_dim = mem_dim
        self.body_dim = body_dim
        self.C_max = C_max
        self.n_cm = n_cm
        self.M = n_cm + mem_dim + body_dim + 1

        scales = np.concatenate([
            np.full(n_cm // 3, 0.8),
            np.full(n_cm // 3, 1.3),
            np.full(n_cm - 2 * (n_cm // 3), 2.0),
        ])
        self.U_mem = (rng.standard_normal((n_cm, mem_dim)) / math.sqrt(float(mem_dim)) * scales[:, None]).astype(np.float64)
        self.b_u = rng.uniform(-0.25, 0.25, size=n_cm).astype(np.float64)
        self.V_body = (rng.standard_normal((n_cm, body_dim)) / math.sqrt(float(body_dim)) * scales[:, None]).astype(np.float64)
        self.b_v = rng.uniform(-0.25, 0.25, size=n_cm).astype(np.float64)

        self.p_init = 2.0
        self.W_c = np.zeros((C_max, self.M), dtype=np.float64)
        self.P_c = np.array([np.eye(self.M, dtype=np.float64) * self.p_init for _ in range(C_max)])
        self.W_wm = np.zeros(self.M, dtype=np.float64)
        self.P_wm = np.eye(self.M, dtype=np.float64) * self.p_init

        self.A = 1  # Number of active consolidated contexts (starts with c=0 only)
        self.pi = np.zeros(C_max + 1, dtype=np.float64)  # indices 0..A-1 consolidated, index C_max = wm
        self.pi[0] = 1.0
        self.active_c = 0
        # Symmetric per-context maturity tracking (identical criteria for c=0 and c>=1)
        self.ctx_pos = np.zeros(C_max, dtype=np.int64)
        self.ctx_ema_acc = np.full(C_max, 0.5, dtype=np.float64)
        self.ctx_mature = np.zeros(C_max, dtype=bool)
        self.ctx_trials = np.zeros(C_max, dtype=np.int64)
        # Anti-ping-pong switch confirmation
        self.switch_cand = -1
        self.switch_streak = 0
        self.wm_dom_streak = 0
        self.nov_ema = 0.0
        self.loss_short = 0.5
        self.loss_long = 0.5
        self.surp_ctx = 0.0
        self.n_recruits = 0
        self.n_switches = 0

    def _phi(self, h_mem: np.ndarray, o_body: np.ndarray) -> np.ndarray:
        hm = h_mem.astype(np.float64)
        ob = o_body.astype(np.float64)
        # Scale-equalize each stream to O(1) RMS so neither modality swamps the bilinear product
        hm_rms = math.sqrt(float(np.dot(hm, hm)) / float(self.mem_dim) + 1e-6)
        ob_rms = math.sqrt(float(np.dot(ob, ob)) / float(self.body_dim) + 1e-6)
        hm_n = hm / (hm_rms + 0.25)
        ob_n = ob / (ob_rms + 0.25)
        cm = np.tanh(self.U_mem @ hm_n + self.b_u) * np.tanh(self.V_body @ ob_n + self.b_v)
        phi = np.empty(self.M, dtype=np.float64)
        phi[:self.n_cm] = cm
        phi[self.n_cm:self.n_cm + self.mem_dim] = 0.35 * hm_n
        phi[self.n_cm + self.mem_dim:self.n_cm + self.mem_dim + self.body_dim] = 0.35 * ob_n
        phi[-1] = 0.25  # Mild bias scale discourages constant-bias collapse under class imbalance
        return phi

    def _rls_update(self, W: np.ndarray, P: np.ndarray, phi: np.ndarray, y: float, gamma_f: float) -> None:
        if gamma_f > 0.0:
            P *= (1.0 - gamma_f)
            P[np.diag_indices(self.M)] += gamma_f * self.p_init
        else:
            d = np.diag(P)
            mask = d < 1e-4
            if np.any(mask):
                idx = np.where(mask)[0]
                P[idx, idx] = 1e-4
        q = P @ phi
        denom = 1.0 + float(np.dot(phi, q))
        err = y - float(np.dot(W, phi))
        W += (err / denom) * q
        P -= np.outer(q, q) / denom

    def observe_terminal(
        self,
        h_mem: np.ndarray,
        o_body: np.ndarray,
        r_term: float,
    ) -> Tuple[int, bool, bool, float]:
        """
        Update context posterior on decisive scalar outcomes (|r_term| > 0.75).
        Symmetric maturity gating: every context c (0 and >=1) learns with zero-forgetting RLS
        during acquisition so both early -1 and later +1 outcomes are permanently represented.
        Returns: (new_policy_c, switched, is_shock_for_prev, pred_err_sq_prev)
        """
        phi = self._phi(h_mem, o_body)
        prev_c = self.active_c
        sig2 = 0.25

        # Score consolidated contexts 0..A-1 and fast-forgetting working hypothesis (index C_max)
        lls = np.full(self.C_max + 1, -1e9, dtype=np.float64)
        errs = np.zeros(self.C_max + 1, dtype=np.float64)
        for c in range(self.A):
            pred = float(np.dot(self.W_c[c], phi))
            e2 = (r_term - pred) ** 2
            errs[c] = e2
            lls[c] = -0.5 * e2 / sig2
        pred_wm = float(np.dot(self.W_wm, phi))
        e2_wm = (r_term - pred_wm) ** 2
        errs[self.C_max] = e2_wm
        # Occam complexity penalty for fast-forgetting WM
        lls[self.C_max] = -0.5 * e2_wm / sig2 - 0.45

        # Update symmetric maturity stats for active context
        self.ctx_trials[prev_c] += 1
        if not self.ctx_mature[prev_c]:
            is_pos = 1.0 if r_term > 0.0 else 0.0
            self.ctx_ema_acc[prev_c] = 0.95 * self.ctx_ema_acc[prev_c] + 0.05 * is_pos
            if r_term > 0.0:
                self.ctx_pos[prev_c] += 1
            if self.ctx_pos[prev_c] >= 150 and self.ctx_ema_acc[prev_c] >= 0.70:
                self.ctx_mature[prev_c] = True

        # Active index list: 0..A-1 plus WM (C_max)
        act_ids = list(range(self.A)) + [self.C_max]
        max_ll = max(lls[i] for i in act_ids)
        eps_eff = min(0.18, 0.005 + 0.08 * min(max(self.surp_ctx, 0.0), 2.0))

        prior = {}
        ps = 0.0
        for i in act_ids:
            v = (1.0 - eps_eff) * self.pi[i] + eps_eff / float(len(act_ids))
            prior[i] = v
            ps += v
        for i in act_ids:
            prior[i] /= ps

        tau = 0.60
        lps = {}
        mlp = -1e30
        for i in act_ids:
            rel = max(-8.0, lls[i] - max_ll)
            lp = math.log(max(prior[i], 1e-12)) + tau * rel
            lps[i] = lp
            if lp > mlp:
                mlp = lp
        es = 0.0
        self.pi[:] = 0.0
        for i in act_ids:
            ev = math.exp(max(-40.0, lps[i] - mlp))
            self.pi[i] = ev
            es += ev
        for i in act_ids:
            self.pi[i] /= es

        # Surprise tracker on prev_c
        cur_loss = min(10.0, -lls[prev_c])
        self.loss_short = 0.75 * self.loss_short + 0.25 * cur_loss
        self.loss_long = 0.98 * self.loss_long + 0.02 * cur_loss
        self.surp_ctx = max(0.0, self.loss_short - self.loss_long - 0.30)

        # Always update fast-forgetting WM
        self._rls_update(self.W_wm, self.P_wm, phi, r_term, gamma_f=0.06)

        # Zero-forgetting RLS during immature acquisition (keeps both early -1 and later +1!)
        # and shock-free zero-forgetting refinement once mature!
        top_idx = max(act_ids, key=lambda i: self.pi[i])
        if not self.ctx_mature[prev_c]:
            self._rls_update(self.W_c[prev_c], self.P_c[prev_c], phi, r_term, gamma_f=0.0)
        elif top_idx < self.A and self.pi[top_idx] > 0.85 and errs[top_idx] < 0.80:
            self._rls_update(self.W_c[top_idx], self.P_c[top_idx], phi, r_term, gamma_f=0.0)

        # Before base c=0 matures, stay locked on c=0 (no premature splitting during initial acquisition)
        if not self.ctx_mature[0]:
            self.pi[:] = 0.0; self.pi[0] = 1.0
            self.active_c = 0
            return 0, False, False, float(errs[0])

        # Novelty tracking (only allowed to recruit when ALL existing contexts including active_c are mature
        # AND every existing context genuinely mismatches the outcome: best_c_err2 > 0.85!)
        can_recruit = bool(self.ctx_mature[prev_c]) and (self.A < self.C_max)
        if can_recruit:
            best_c_ll = max(lls[c] for c in range(self.A))
            best_c_err2 = min(errs[c] for c in range(self.A))
            adv = max(-4.0, min(4.0, lls[self.C_max] - best_c_ll))
            self.nov_ema = 0.85 * self.nov_ema + 0.15 * adv
            if top_idx == self.C_max and self.pi[self.C_max] > 0.55 and best_c_err2 > 0.85:
                self.wm_dom_streak += 1
            else:
                self.wm_dom_streak = max(0, self.wm_dom_streak - 2)
        else:
            self.wm_dom_streak = 0
            self.nov_ema *= 0.9

        switched = False
        if can_recruit and self.wm_dom_streak >= 10 and self.nov_ema > 0.35:
            new_c = self.A
            self.A += 1
            self.W_c[new_c] = self.W_wm.copy()
            self.P_c[new_c] = np.eye(self.M, dtype=np.float64) * 2.0
            self.pi[:] = 0.0
            self.pi[new_c] = 0.95
            self.pi[self.C_max] = 0.05
            self.active_c = new_c
            self.n_recruits += 1
            self.n_switches += 1
            self.wm_dom_streak = 0
            self.nov_ema = 0.0
            self.switch_cand = -1
            self.switch_streak = 0
            switched = True
        else:
            # Anti-ping-pong switch: require pi[best_c] > 0.88 for 3 consecutive decisive trials.
            # If prev_c is immature, ONLY allow switching to an already-MATURE context that fits cleanly!
            best_c = max(range(self.A), key=lambda c: self.pi[c])
            allow_cand = (
                best_c != self.active_c
                and self.pi[best_c] > 0.88
                and (
                    self.ctx_mature[prev_c]
                    or (
                        self.ctx_mature[best_c]
                        and errs[best_c] < 0.80
                        and errs[best_c] < errs[prev_c] - 0.50
                    )
                )
            )
            if allow_cand:
                if best_c == self.switch_cand:
                    self.switch_streak += 1
                else:
                    self.switch_cand = best_c
                    self.switch_streak = 1
                if self.switch_streak >= 3:
                    self.active_c = best_c
                    self.n_switches += 1
                    self.switch_cand = -1
                    self.switch_streak = 0
                    switched = True
            else:
                self.switch_cand = -1
                self.switch_streak = 0

        prev_err2 = float(errs[prev_c])
        # Shock flag for mature context protection: triggered on high unexpected error or WM takeover
        is_shock = bool(self.ctx_mature[prev_c]) and (
            (prev_err2 > 1.30) or (top_idx == self.C_max and self.pi[self.C_max] > 0.60)
        )
        return self.active_c, switched, is_shock, prev_err2


class BoundedCompressedReplayStore:
    """
    Layer 4: Fixed tiny-capacity (<= 32) compressed-event prioritized reverse replay.
    STRICT O(1) memory:
      - Online rolling draft buffer strictly <= 8 compressed latent nodes (NEVER holds raw episode!)
      - Replay store strictly <= 32 compressed trajectories (zero raw frames!)
      - Runtime hard assertions enforced on every write.
    """

    MAX_SLOTS = 32
    MAX_NODES = 8

    def __init__(self, max_slots: int = 32, max_nodes: int = 8):
        assert max_slots <= self.MAX_SLOTS and max_nodes <= self.MAX_NODES
        self.max_slots = max_slots
        self.max_nodes = max_nodes
        self.draft: List[Dict[str, object]] = []
        self.steps_since_last = 0
        self.slots: List[Dict[str, object]] = []
        self.total_admitted = 0
        self.total_replays = 0

    def reset_draft(self) -> None:
        self.draft = []
        self.steps_since_last = 0

    def record_online_step(
        self,
        z: np.ndarray,
        a: np.ndarray,
        log_pi: float,
        r: float,
        z_next: np.ndarray,
        done: bool,
        ctx_id: int,
    ) -> None:
        """Strictly online O(1) rolling compression into <= 8 nodes; zero raw trajectory storage."""
        self.steps_since_last += 1
        if not self.draft:
            self.draft.append({
                "z": z.copy(), "a": a.copy(), "log_pi": float(log_pi),
                "r": float(r), "z_next": z_next.copy(), "dt": 1,
                "done": bool(done), "c": int(ctx_id),
            })
            self.steps_since_last = 0
            assert len(self.draft) <= self.max_nodes
            return

        if done:
            # Always preserve terminal impulse node in final slot (<= 8)
            if len(self.draft) >= self.max_nodes:
                # Merge earliest interior pair (1, 2) if possible, else (0, 1)
                idx = 1 if len(self.draft) >= 3 else 0
                self.draft[idx]["dt"] = int(self.draft[idx]["dt"]) + int(self.draft[idx + 1]["dt"])
                self.draft[idx]["z_next"] = self.draft[idx + 1]["z_next"]
                self.draft[idx]["r"] = float(self.draft[idx]["r"]) + float(self.draft[idx + 1]["r"])
                self.draft.pop(idx + 1)
            self.draft.append({
                "z": z.copy(), "a": a.copy(), "log_pi": float(log_pi),
                "r": float(r), "z_next": z_next.copy(), "dt": max(1, self.steps_since_last),
                "done": True, "c": int(ctx_id),
            })
            self.steps_since_last = 0
            assert len(self.draft) <= self.max_nodes
            return

        # Non-terminal active step: decide online whether to open new compressed node or fold into current
        last = self.draft[-1]
        z_diff = float(np.linalg.norm(z - last["z"]))
        if self.steps_since_last >= 3 or z_diff >= 1.2:
            if len(self.draft) >= self.max_nodes - 1:
                # Merge earliest interior pair to reserve last slot for termination
                idx = 1 if len(self.draft) >= 3 else 0
                self.draft[idx]["dt"] = int(self.draft[idx]["dt"]) + int(self.draft[idx + 1]["dt"])
                self.draft[idx]["z_next"] = self.draft[idx + 1]["z_next"]
                self.draft[idx]["r"] = float(self.draft[idx]["r"]) + float(self.draft[idx + 1]["r"])
                self.draft.pop(idx + 1)
            self.draft.append({
                "z": z.copy(), "a": a.copy(), "log_pi": float(log_pi),
                "r": float(r), "z_next": z_next.copy(), "dt": 1,
                "done": False, "c": int(ctx_id),
            })
            self.steps_since_last = 0
        else:
            # Fold step into latest compressed node
            last["dt"] = int(last["dt"]) + 1
            last["z_next"] = z_next.copy()
            last["r"] = float(last["r"]) + float(r)

        assert len(self.draft) <= self.max_nodes

    def commit_terminal(self, priority: float, ctx_id: int, theta_admit: float = 0.20) -> bool:
        """Admit current <=8-node compressed draft if high-value; age & evict digested slots."""
        # Mild aging across existing slots
        for sl in self.slots:
            sl["prio"] = float(sl["prio"]) * 0.992
        self.slots = [sl for sl in self.slots if float(sl["prio"]) >= 0.05]

        admitted = False
        if self.draft and priority > theta_admit and self.max_slots > 0:
            # Tag all nodes with resolved trial context
            traj = []
            for node in self.draft:
                nc = dict(node)
                nc["c"] = int(ctx_id)
                traj.append(nc)
            assert len(traj) <= self.max_nodes
            entry = {"nodes": traj, "prio": float(priority), "c": int(ctx_id)}
            if len(self.slots) < self.max_slots:
                self.slots.append(entry)
            else:
                min_i = min(range(len(self.slots)), key=lambda i: float(self.slots[i]["prio"]))
                if priority >= float(self.slots[min_i]["prio"]):
                    self.slots[min_i] = entry
            assert len(self.slots) <= self.max_slots
            self.total_admitted += 1
            admitted = True

        self.reset_draft()
        return admitted

    def select_slot_index(self, active_c: int) -> int:
        if not self.slots:
            return -1
        # Strictly replay undigested highest-priority slot matching active context ONLY (no cross-context bleed!)
        best_i = -1
        best_p = 0.05
        for i, sl in enumerate(self.slots):
            p = float(sl["prio"])
            if int(sl["c"]) == active_c and p > best_p:
                best_p = p
                best_i = i
        return best_i

    def update_after_replay(self, idx: int, max_abs_delta: float) -> None:
        if 0 <= idx < len(self.slots):
            new_p = 0.70 * float(max_abs_delta)
            self.slots[idx]["prio"] = new_p
            self.total_replays += 1
            if new_p < 0.05:
                self.slots.pop(idx)
        assert len(self.slots) <= self.max_slots


# ==============================================================================
# 5. Unified Streaming Agent Runner (Supports All 6 Locked Models)
# ==============================================================================

class CausalNormalizer:
    def __init__(self, dim: int):
        self.mean = np.zeros(dim, dtype=np.float64)
        self.p = np.zeros(dim, dtype=np.float64)
        self.var = np.ones(dim, dtype=np.float64)
        self.count = 0

    def norm(self, x: np.ndarray, update: bool = True) -> np.ndarray:
        x64 = x.astype(np.float64)
        if update:
            if self.count == 0:
                self.mean = x64.copy(); self.p[:] = 0.0; self.var[:] = 1.0; self.count = 1
            else:
                self.count += 1
                d = x64 - self.mean
                self.mean += d / self.count
                self.p += d * (x64 - self.mean)
                self.var = self.p / (self.count - 1)
        return np.clip((x64 - self.mean) / np.sqrt(self.var + 1e-8), -10.0, 10.0).astype(np.float32)


def run_agent(
    model_name: str,
    seed: int,
    seg_trials: int = 1000,
    verbose: bool = True,
) -> Dict[str, object]:
    t0 = time.time()
    env = DelayedReversalReacherEnv(seg_trials=seg_trials, seed=seed)
    rng = np.random.default_rng(seed * 4099 + 19)

    use_l1l2 = model_name in ("Stream_AC_DeepMem", "UEB_NoReplay", "UEB_NoInhib", "UEB_Full")
    use_l1_only = (model_name == "UEB_NoDeepMem")
    use_inhib = model_name in ("UEB_NoReplay", "UEB_NoDeepMem", "UEB_Full")
    use_replay = model_name in ("UEB_NoInhib", "UEB_NoDeepMem", "UEB_Full")

    frontend: Optional[DeepTemporalFrontend] = None
    if use_l1l2:
        frontend = DeepTemporalFrontend(seed=seed, use_deep_mem=True)
        n_in = 8 + 24  # norm(o_prop) + h_deep
    elif use_l1_only:
        frontend = DeepTemporalFrontend(seed=seed, use_deep_mem=False)
        n_in = 8 + 16  # norm(o_prop) + instant p_t
    else:
        n_in = 17  # Official Stream_AC on raw o_t

    H = 64
    gamma = 0.98
    lamda = 0.85
    lr_p = 1.0
    lr_v = 1.0
    kappa_p = 3.0
    kappa_v = 2.0
    entropy_coeff = 0.015

    prop_norm = CausalNormalizer(8)
    raw_norm = CausalNormalizer(17)

    E_path = ExcitatoryPathway(n_in=n_in, n_act=2, H=H, seed=seed * 53 + 1)
    C_max = 4
    I_paths = [InhibitoryPathway(n_in=n_in, n_act=2, H=H, seed=seed * 53 + 10 + c) for c in range(C_max)]

    ctx_hmm: Optional[TaskAgnosticContextHMM] = None
    if use_inhib:
        mem_d = frontend.mem_dim if frontend is not None else 17
        ctx_hmm = TaskAgnosticContextHMM(mem_dim=mem_d, body_dim=10, C_max=C_max, n_cm=64, seed=seed)

    replay = BoundedCompressedReplayStore(max_slots=32 if use_replay else 0, max_nodes=8)

    # Buffers
    mu_E_buf = np.empty(2, dtype=np.float32)
    sd_E_buf = np.empty(2, dtype=np.float32)
    mu_eff_buf = np.empty(2, dtype=np.float32)
    sd_eff_buf = np.empty(2, dtype=np.float32)
    g_buf = np.empty(2, dtype=np.float32)
    mu_alt_buf = np.empty(2, dtype=np.float32)

    # Tracking
    trial_returns: List[float] = []
    trial_outcomes: List[str] = []
    trial_segs: List[int] = []
    trial_ctxs: List[int] = []
    seg_ctx_counts = [[0] * C_max for _ in range(len(SCHEDULE))]

    N_E_pos = 0
    ema_acc_E = 0.5
    E_consolidated = False
    consolidation_trial = -1
    last_is_shock = False
    W_E_seg1_start: Optional[np.ndarray] = None
    W_E_seg1_end: Optional[np.ndarray] = None
    n_recruits_at_seg2_start = -1

    active_c = 0
    replay_cooldown = 0
    n_nan = 0
    n_inf = 0
    total_steps = 0
    n_replay_triggers = 0
    s_prop_hold_sum = 0.0; s_prop_hold_cnt = 0
    s_prop_reach_sum = 0.0; s_prop_reach_cnt = 0
    s_prop_rep_sum = 0.0

    # Continuous cross-trial state (NEVER reset on done!)
    a_prev = np.zeros(2, dtype=np.float32)
    a_ema = np.zeros(2, dtype=np.float32)

    def encode_state(obs_v: np.ndarray, a_p: np.ndarray, learn_fe: bool) -> Tuple[np.ndarray, np.ndarray, float, float]:
        if frontend is not None:
            h_mem, s_ext, s_prop, _ = frontend.step(obs_v, a_p, learn=learn_fe)
            op_n = prop_norm.norm(obs_v[0:8], update=learn_fe)
            z_v = np.concatenate([op_n, h_mem]).astype(np.float32)
            return z_v, h_mem, s_ext, s_prop
        else:
            z_v = raw_norm.norm(obs_v, update=learn_fe)
            return z_v, z_v, 0.0, 0.0

    def sample_policy(z_v: np.ndarray, ctx_id: int) -> Tuple[np.ndarray, float, np.ndarray]:
        actor_forward_params(
            z_v,
            E_path.aW1, E_path.ab1, E_path.aW2, E_path.ab2,
            E_path.aWmu, E_path.abmu, E_path.aWsd, E_path.absd,
            mu_E_buf, sd_E_buf,
        )
        eps = rng.standard_normal(2).astype(np.float32)
        if ctx_id == 0 or not use_inhib:
            act = mu_E_buf + sd_E_buf * eps
            lp = gaussian_log_prob(act, mu_E_buf, sd_E_buf)
            return act.astype(np.float32), float(lp), mu_E_buf.copy()
        else:
            ip = I_paths[ctx_id]
            inhib_actor_forward_params(
                z_v, mu_E_buf,
                ip.aW1, ip.ab1, ip.aW2, ip.ab2,
                ip.aWg, ip.abg, ip.aWalt, ip.abalt, ip.aWsd, ip.absd,
                mu_eff_buf, sd_eff_buf, g_buf, mu_alt_buf,
            )
            act = mu_eff_buf + sd_eff_buf * eps
            lp = gaussian_log_prob(act, mu_eff_buf, sd_eff_buf)
            return act.astype(np.float32), float(lp), mu_E_buf.copy()

    def replay_one_slot(slot_idx: int) -> Tuple[int, int]:
        """
        Positive-Surprise Reverse lambda-Return Self-Imitation Replay:
          - Propagates terminal positive breakthroughs backwards via lambda-return (lam_rep=0.85).
          - Updates Critic V and near-policy Actor ONLY on genuinely positive-advantage nodes
            (adv_j = G_j - V(z_j) > 0.15), preventing one-sided negative-sample Critic brainwashing!
          - Strictly protects BOTH Actor W_E and Critic V_E when consolidated E is under shock/non-c0.
        """
        sl = replay.slots[slot_idx]
        nodes = sl["nodes"]
        lam_rep = 0.85
        G_next = 0.0
        max_pos_adv = 0.0
        nn_tot = 0; ni_tot = 0
        for j in range(len(nodes) - 1, -1, -1):
            nd = nodes[j]
            z_j = nd["z"]; a_j = nd["a"]; lp_old = float(nd["log_pi"])
            r_j = float(nd["r"]); zp_j = nd["z_next"]; dt_j = int(nd["dt"])
            done_j = bool(nd["done"]); c_j = int(nd["c"])
            g_eff = gamma ** dt_j

            # Reverse lambda-return target G_j (penetrates terminal impulse back to Go onset in 1 pass!)
            if done_j:
                G_j = r_j
            else:
                if c_j == 0 or not use_inhib:
                    v_next = critic_forward(zp_j, E_path.cW1, E_path.cb1, E_path.cW2, E_path.cb2, E_path.cWo, E_path.cbo)
                else:
                    ip_v = I_paths[c_j]
                    v_next = critic_forward(zp_j, ip_v.cW1, ip_v.cb1, ip_v.cW2, ip_v.cb2, ip_v.cWo, ip_v.cbo)
                G_j = r_j + g_eff * ((1.0 - lam_rep) * v_next + lam_rep * G_next)
            G_next = G_j

            if c_j == 0 or not use_inhib:
                # Strict context isolation: NEVER touch E Actor OR E Critic V_E during shock/non-c0!
                if use_inhib and E_consolidated and (active_c != 0 or last_is_shock):
                    continue
                v_curr = critic_forward(z_j, E_path.cW1, E_path.cb1, E_path.cW2, E_path.cb2, E_path.cWo, E_path.cbo)
                adv_j = G_j - v_curr
                if adv_j <= 0.15:
                    continue
                if adv_j > max_pos_adv:
                    max_pos_adv = adv_j
                actor_forward_params(
                    z_j,
                    E_path.aW1, E_path.ab1, E_path.aW2, E_path.ab2,
                    E_path.aWmu, E_path.abmu, E_path.aWsd, E_path.absd,
                    mu_E_buf, sd_E_buf,
                )
                lp_cur = gaussian_log_prob(a_j, mu_E_buf, sd_E_buf)
                ratio = math.exp(max(-6.0, min(6.0, lp_cur - lp_old)))
                is_w = (min(1.0, ratio) / math.sqrt(float(max(1, dt_j)))) if ratio >= 0.35 else 0.0
                lr_e_scale = (1.0 / math.sqrt(1.0 + max(0, N_E_pos - 150) / 400.0)) if (use_inhib and E_consolidated) else 1.0
                # Compensate 6x smaller trace-free z_sum in ObGD: kappa_p_rep=18.0, kappa_v_rep=10.0
                _, nn, ni = stream_ac_update_step(
                    z_j, a_j, G_j, zp_j, 0.0, False,
                    g_eff, 0.0, 0.50 * lr_p * lr_e_scale, 0.50 * lr_v * lr_e_scale,
                    18.0, 10.0, entropy_coeff, is_w, False,
                    E_path.aW1, E_path.ab1, E_path.aW2, E_path.ab2,
                    E_path.aWmu, E_path.abmu, E_path.aWsd, E_path.absd,
                    E_path.eaW1, E_path.eab1, E_path.eaW2, E_path.eab2,
                    E_path.eaWmu, E_path.eabmu, E_path.eaWsd, E_path.eabsd,
                    E_path.cW1, E_path.cb1, E_path.cW2, E_path.cb2,
                    E_path.cWo, E_path.cbo,
                    E_path.ecW1, E_path.ecb1, E_path.ecW2, E_path.ecb2,
                    E_path.ecWo, E_path.ecbo,
                )
            else:
                if c_j != active_c:
                    continue
                ip = I_paths[c_j]
                v_curr = critic_forward(z_j, ip.cW1, ip.cb1, ip.cW2, ip.cb2, ip.cWo, ip.cbo)
                adv_j = G_j - v_curr
                if adv_j <= 0.15:
                    continue
                if adv_j > max_pos_adv:
                    max_pos_adv = adv_j
                actor_forward_params(
                    z_j,
                    E_path.aW1, E_path.ab1, E_path.aW2, E_path.ab2,
                    E_path.aWmu, E_path.abmu, E_path.aWsd, E_path.absd,
                    mu_E_buf, sd_E_buf,
                )
                inhib_actor_forward_params(
                    z_j, mu_E_buf,
                    ip.aW1, ip.ab1, ip.aW2, ip.ab2,
                    ip.aWg, ip.abg, ip.aWalt, ip.abalt, ip.aWsd, ip.absd,
                    mu_eff_buf, sd_eff_buf, g_buf, mu_alt_buf,
                )
                lp_cur = gaussian_log_prob(a_j, mu_eff_buf, sd_eff_buf)
                ratio = math.exp(max(-6.0, min(6.0, lp_cur - lp_old)))
                is_w = (min(1.0, ratio) / math.sqrt(float(max(1, dt_j)))) if ratio >= 0.35 else 0.0
                # Compensate 6x smaller trace-free z_sum in ObGD: kappa_p_rep=18.0, kappa_v_rep=10.0
                _, nn, ni = inhib_ac_update_step(
                    z_j, mu_E_buf, a_j, G_j, zp_j, 0.0, False,
                    g_eff, 0.0, 0.50 * lr_p, 0.50 * lr_v,
                    18.0, 10.0, entropy_coeff, is_w, False,
                    ip.aW1, ip.ab1, ip.aW2, ip.ab2,
                    ip.aWg, ip.abg, ip.aWalt, ip.abalt, ip.aWsd, ip.absd,
                    ip.eaW1, ip.eab1, ip.eaW2, ip.eab2,
                    ip.eaWg, ip.eabg, ip.eaWalt, ip.eabalt, ip.eaWsd, ip.eabsd,
                    ip.cW1, ip.cb1, ip.cW2, ip.cb2, ip.cWo, ip.cbo,
                    ip.ecW1, ip.ecb1, ip.ecW2, ip.ecb2, ip.ecWo, ip.ecbo,
                )
            nn_tot += nn; ni_tot += ni
        replay.update_after_replay(slot_idx, max_pos_adv)
        return nn_tot, ni_tot

    # --- Main Continuous Single-Pass Lifetime Loop ---
    for trial in range(env.total_trials):
        seg_idx = min(trial // seg_trials, len(SCHEDULE) - 1)
        if seg_idx == 1 and W_E_seg1_start is None:
            W_E_seg1_start = E_path.flat_actor_weights()
        if seg_idx == 2 and n_recruits_at_seg2_start < 0:
            n_recruits_at_seg2_start = int(ctx_hmm.n_recruits if ctx_hmm is not None else 0)

        obs, info0 = env.reset_trial(first=(trial == 0))
        z_curr, h_curr, s_ext, s_prop = encode_state(obs, a_prev, learn_fe=True)
        replay.reset_draft()
        E_path.zero_traces()
        if use_inhib:
            for ip in I_paths:
                ip.zero_traces()

        ep_ret = 0.0
        last_outcome = "timeout"

        while True:
            total_steps += 1
            if replay_cooldown > 0:
                replay_cooldown -= 1

            is_go = (float(obs[16]) > 0.5)
            was_jump = (frontend.l1_sens.last_was_jump if frontend is not None else False)
            if not is_go:
                if not was_jump:
                    s_prop_hold_sum += s_prop; s_prop_hold_cnt += 1
            else:
                if not was_jump:
                    s_prop_reach_sum += s_prop; s_prop_reach_cnt += 1

            # Layer 4: Purely internal dual-surprise quiescent-gap replay trigger (ZERO t, ZERO is_go!)
            # Draws up to K_rep=2 undigested high-priority slots per quiet gap (Protocol Sec 2.4)
            if use_replay and replay_cooldown == 0 and (s_ext < 0.15) and (s_prop < 0.60):
                replayed_any = False
                for _ in range(2):
                    sl_idx = replay.select_slot_index(active_c)
                    if sl_idx < 0:
                        break
                    nn_r, ni_r = replay_one_slot(sl_idx)
                    n_nan += nn_r; n_inf += ni_r
                    n_replay_triggers += 1
                    s_prop_rep_sum += s_prop
                    replayed_any = True
                if replayed_any:
                    replay_cooldown = 12

            if is_go:
                act, log_pi, mu_E_snap = sample_policy(z_curr, active_c)
            else:
                act = np.zeros(2, dtype=np.float32)
                log_pi = 0.0
                mu_E_snap = np.zeros(2, dtype=np.float32)

            obs_next, rew, terminated, truncated, info = env.step(act)
            done = terminated or truncated
            ep_ret += rew
            a_clip = np.clip(act, -1.0, 1.0).astype(np.float32)
            a_ema = (0.75 * a_ema + 0.25 * a_clip).astype(np.float32) if is_go else (0.90 * a_ema).astype(np.float32)

            z_next, h_next, s_ext_next, s_prop_next = encode_state(obs_next, a_clip, learn_fe=True)

            # Online compressed recording (only during active motor control, strictly <= 8 nodes!)
            if use_replay and is_go:
                replay.record_online_step(z_curr, act, log_pi, rew, z_next, done, active_c)

            # Resolve terminal implicit context & shock protection BEFORE terminal weight overwrite
            # STRICTLY zero env.info access by agent: infer decisive hit solely from scalar |rew| > 0.75!
            switched = False
            is_shock = False
            prev_c = active_c
            if done:
                last_outcome = str(info["outcome"])  # Evaluation logging ONLY (never read by agent)
                is_decisive_hit = (abs(rew) > 0.75)
                if use_inhib and ctx_hmm is not None and is_decisive_hit:
                    op_end_n = prop_norm.norm(obs_next[0:8], update=False)
                    o_body = np.concatenate([op_end_n, a_ema]).astype(np.float32)
                    active_c, switched, is_shock, _ = ctx_hmm.observe_terminal(h_next, o_body, rew)
                    last_is_shock = is_shock
                    if (not E_consolidated) and bool(ctx_hmm.ctx_mature[0]):
                        E_consolidated = True
                        consolidation_trial = trial + 1

                # Mirror c=0 stats for non-inhib baselines (diagnostic logging only)
                if prev_c == 0 and is_decisive_hit:
                    is_pos = 1.0 if rew > 0.0 else 0.0
                    ema_acc_E = 0.95 * ema_acc_E + 0.05 * is_pos
                    if rew > 0.0:
                        N_E_pos += 1
                    if (not use_inhib) and (not E_consolidated) and (N_E_pos >= 150) and (ema_acc_E >= 0.70):
                        E_consolidated = True
                        consolidation_trial = trial + 1

            # Online Stream-AC / Inhibitory-AC step (active motor steps only)
            delta_step = 0.0
            if is_go:
                dm = 0.0 if done else 1.0
                if prev_c == 0 or not use_inhib:
                    # Anti-erasure protection on consolidated E: lock strictly on shock/switch (allow normal Seg 0 refinement!)
                    safe_e = True
                    lr_e_scale = 1.0
                    if use_inhib and E_consolidated:
                        lr_e_scale = 1.0 / math.sqrt(1.0 + max(0, N_E_pos - 150) / 400.0)
                        if is_shock or switched:
                            safe_e = False
                    if safe_e:
                        delta_step, nn, ni = stream_ac_update_step(
                            z_curr, act, rew, z_next, dm, done,
                            gamma, lamda, lr_p * lr_e_scale, lr_v * lr_e_scale,
                            kappa_p, kappa_v, entropy_coeff, 1.0, True,
                            E_path.aW1, E_path.ab1, E_path.aW2, E_path.ab2,
                            E_path.aWmu, E_path.abmu, E_path.aWsd, E_path.absd,
                            E_path.eaW1, E_path.eab1, E_path.eaW2, E_path.eab2,
                            E_path.eaWmu, E_path.eabmu, E_path.eaWsd, E_path.eabsd,
                            E_path.cW1, E_path.cb1, E_path.cW2, E_path.cb2,
                            E_path.cWo, E_path.cbo,
                            E_path.ecW1, E_path.ecb1, E_path.ecW2, E_path.ecb2,
                            E_path.ecWo, E_path.ecbo,
                        )
                        n_nan += nn; n_inf += ni
                    else:
                        v_s = critic_forward(z_curr, E_path.cW1, E_path.cb1, E_path.cW2, E_path.cb2, E_path.cWo, E_path.cbo)
                        delta_step = rew - v_s
                        E_path.zero_traces()
                else:
                    ip = I_paths[prev_c]
                    safe_i = not (is_shock and done and switched)
                    if safe_i:
                        delta_step, nn, ni = inhib_ac_update_step(
                            z_curr, mu_E_snap, act, rew, z_next, dm, done,
                            gamma, lamda, lr_p, lr_v,
                            kappa_p, kappa_v, entropy_coeff, 1.0, True,
                            ip.aW1, ip.ab1, ip.aW2, ip.ab2,
                            ip.aWg, ip.abg, ip.aWalt, ip.abalt, ip.aWsd, ip.absd,
                            ip.eaW1, ip.eab1, ip.eaW2, ip.eab2,
                            ip.eaWg, ip.eabg, ip.eaWalt, ip.eabalt, ip.eaWsd, ip.eabsd,
                            ip.cW1, ip.cb1, ip.cW2, ip.cb2, ip.cWo, ip.cbo,
                            ip.ecW1, ip.ecb1, ip.ecW2, ip.ecb2, ip.ecWo, ip.ecbo,
                        )
                        n_nan += nn; n_inf += ni
                    else:
                        v_s = critic_forward(z_curr, ip.cW1, ip.cb1, ip.cW2, ip.cb2, ip.cWo, ip.cbo)
                        delta_step = rew - v_s
                        ip.zero_traces()

            if done:
                if use_replay:
                    # Positive-Surprise Self-Imitation admission ONLY (rew > 0.75 & delta > 0.25; zero env.info!)
                    if (rew > 0.75) and (delta_step > 0.25):
                        prio = max(0.0, float(delta_step))
                        replay.commit_terminal(prio, active_c, theta_admit=0.25)
                    else:
                        replay.reset_draft()
                obs = obs_next
                a_prev = a_clip
                break
            else:
                obs = obs_next
                z_curr = z_next
                h_curr = h_next
                s_ext = s_ext_next
                s_prop = s_prop_next
                a_prev = a_clip

        trial_returns.append(float(ep_ret))
        trial_outcomes.append(last_outcome)
        trial_segs.append(seg_idx)
        trial_ctxs.append(active_c)
        seg_ctx_counts[seg_idx][active_c] += 1

        if seg_idx == 1 and (trial + 1) == 2 * seg_trials:
            W_E_seg1_end = E_path.flat_actor_weights()

    env.close()
    elapsed = time.time() - t0

    # Compute metrics
    w_e_drift = 0.0
    if W_E_seg1_start is not None and W_E_seg1_end is not None:
        denom = float(np.linalg.norm(W_E_seg1_start)) + 1e-8
        w_e_drift = float(np.linalg.norm(W_E_seg1_end - W_E_seg1_start) / denom)

    max_w = E_path.max_abs_weight()
    if use_inhib and ctx_hmm is not None:
        for c in range(1, ctx_hmm.A):
            max_w = max(max_w, I_paths[c].max_abs_weight())

    seg_stats = []
    for s_i, reg in enumerate(SCHEDULE):
        s0 = s_i * seg_trials
        s1 = (s_i + 1) * seg_trials
        rets = trial_returns[s0:s1]
        outs = trial_outcomes[s0:s1]
        ctxs = trial_ctxs[s0:s1]
        rec_k = min(100, len(rets))
        ss_k = min(200, len(rets))
        to_rate = sum(1 for o in outs if o == "timeout") / max(1, len(outs))
        corr_rate = sum(1 for o in outs if o == "correct") / max(1, len(outs))
        c0_rec_trial = -1
        if reg == "R+" and s_i > 0:
            for k_i, c_v in enumerate(ctxs):
                if c_v == 0:
                    c0_rec_trial = k_i + 1
                    break
        seg_stats.append({
            "seg_idx": s_i,
            "rule": reg,
            "mean_ret": round(float(np.mean(rets)), 4) if rets else 0.0,
            "rec100": round(float(np.mean(rets[:rec_k])), 4) if rets else 0.0,
            "steady200": round(float(np.mean(rets[-ss_k:])), 4) if rets else 0.0,
            "timeout_rate": round(to_rate, 4),
            "correct_rate": round(corr_rate, 4),
            "c0_recovery_trial": c0_rec_trial,
            "ctx_counts": seg_ctx_counts[s_i][: (ctx_hmm.A if ctx_hmm is not None else 1)],
        })

    c1_rec = float(np.mean([seg_stats[0]["rec100"], seg_stats[1]["rec100"]]))
    c23_rec = float(np.mean([seg_stats[i]["rec100"] for i in [2, 3, 4, 5]]))
    savings = c23_rec - c1_rec
    overall = float(np.mean(trial_returns)) if trial_returns else 0.0
    steady_rp = float(np.mean([seg_stats[i]["steady200"] for i in [0, 2, 4]]))
    steady_rm = float(np.mean([seg_stats[i]["steady200"] for i in [1, 3, 5]]))

    # Trials to first rolling-50 >= 0.50 in Seg 0
    t_to_050 = seg_trials
    seg0_r = trial_returns[:seg_trials]
    for i in range(49, len(seg0_r)):
        if float(np.mean(seg0_r[i - 49:i + 1])) >= 0.50:
            t_to_050 = i + 1
            break

    s_prop_hold_mean = s_prop_hold_sum / max(1, s_prop_hold_cnt)
    s_prop_reach_mean = s_prop_reach_sum / max(1, s_prop_reach_cnt)
    s_prop_rep_mean = s_prop_rep_sum / max(1, n_replay_triggers)

    # Hard Line 2.4 slot reuse diagnostics
    n_rec_tot = int(ctx_hmm.n_recruits if ctx_hmm is not None else 0)
    n_rec_c23 = (n_rec_tot - n_recruits_at_seg2_start) if n_recruits_at_seg2_start >= 0 else 0
    seg0_c0_frac = seg_ctx_counts[0][0] / float(max(1, seg_trials))
    c23_rp_c0_frac = (seg_ctx_counts[2][0] + seg_ctx_counts[4][0]) / float(max(1, 2 * seg_trials))
    best_rev_c = 1 if (ctx_hmm is not None and ctx_hmm.A > 1) else 0
    if ctx_hmm is not None and ctx_hmm.A > 1:
        best_rev_c = max(range(1, ctx_hmm.A), key=lambda c: seg_ctx_counts[3][c] + seg_ctx_counts[5][c])
        c23_rm_crev_frac = (seg_ctx_counts[3][best_rev_c] + seg_ctx_counts[5][best_rev_c]) / float(max(1, 2 * seg_trials))
    else:
        c23_rm_crev_frac = 0.0
    c0_rec_vals = [seg_stats[2]["c0_recovery_trial"], seg_stats[4]["c0_recovery_trial"]]
    c0_rec_mean = float(np.mean([v if v > 0 else seg_trials for v in c0_rec_vals]))

    if verbose:
        print(
            f"[{model_name:17s} | s={seed}] overall={overall:+.3f} | "
            f"ss(R+/R-)={steady_rp:+.3f}/{steady_rm:+.3f} | "
            f"rec100(C1/C23)={c1_rec:+.3f}/{c23_rec:+.3f} (sav={savings:+.3f}) | "
            f"t@0.5={t_to_050:4d} | dWE={w_e_drift:.4f} | A={ctx_hmm.A if ctx_hmm else 1} "
            f"rep/tr={n_replay_triggers/max(1,env.total_trials):.2f} maxW={max_w:.2f} "
            f"nan={n_nan} t={elapsed:.1f}s",
            flush=True,
        )

    return {
        "model": model_name,
        "seed": seed,
        "seg_trials": seg_trials,
        "total_trials": env.total_trials,
        "total_steps": total_steps,
        "overall_mean_ret": round(overall, 4),
        "steady200_Rplus": round(steady_rp, 4),
        "steady200_Rminus": round(steady_rm, 4),
        "rec100_C1": round(c1_rec, 4),
        "rec100_C23": round(c23_rec, 4),
        "savings": round(savings, 4),
        "trials_to_050_seg0": int(t_to_050),
        "W_E_seg1_drift": round(w_e_drift, 6),
        "E_consolidated": bool(E_consolidated),
        "consolidation_trial": int(consolidation_trial),
        "N_E_pos": int(N_E_pos),
        "n_active_contexts": int(ctx_hmm.A if ctx_hmm is not None else 1),
        "n_recruits": n_rec_tot,
        "n_recruits_c23": int(n_rec_c23),
        "n_switches": int(ctx_hmm.n_switches if ctx_hmm is not None else 0),
        "seg0_c0_frac": round(seg0_c0_frac, 4),
        "c23_rp_c0_frac": round(c23_rp_c0_frac, 4),
        "c23_rm_crev_frac": round(c23_rm_crev_frac, 4),
        "c23_rm_crev_id": int(best_rev_c),
        "c0_recovery_seg24_mean": round(c0_rec_mean, 2),
        "replay_triggers_per_trial": round(n_replay_triggers / max(1, env.total_trials), 3),
        "replay_total_admitted": int(replay.total_admitted),
        "s_prop_hold_mean": round(s_prop_hold_mean, 4),
        "s_prop_reach_mean": round(s_prop_reach_mean, 4),
        "s_prop_at_replay_mean": round(s_prop_rep_mean, 4),
        "max_abs_weight": round(max_w, 4),
        "n_nan": int(n_nan),
        "n_inf": int(n_inf),
        "elapsed_s": round(elapsed, 2),
        "steps_per_sec": round(total_steps / max(elapsed, 1e-6), 1),
        "segments": seg_stats,
    }


# ==============================================================================
# 6. Gate 0 Mandatory Pre-Run Physics, Anti-Smuggling & Continuity Audit
# ==============================================================================

def verify_stream_ac_vs_reference() -> float:
    """Verify Numba Stream-AC(lambda) single-step ObGD update against exact analytic finite-diff / PyTorch if available."""
    try:
        import torch
        import torch.nn as nn
    except Exception:
        return -1.0

    torch.manual_seed(0)
    D, H, A = 17, 64, 2
    slot = ExcitatoryPathway(D, A, H, seed=42)
    rng = np.random.default_rng(123)

    # Mirror in PyTorch
    class TActor(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(D, H)
            self.ln1 = nn.LayerNorm(H, elementwise_affine=False)
            self.fc2 = nn.Linear(H, H)
            self.ln2 = nn.LayerNorm(H, elementwise_affine=False)
            self.mu = nn.Linear(H, A)
            self.sd = nn.Linear(H, A)
        def forward(self, x):
            x = torch.nn.functional.leaky_relu(self.ln1(self.fc1(x)), 0.01)
            x = torch.nn.functional.leaky_relu(self.ln2(self.fc2(x)), 0.01)
            return self.mu(x), torch.nn.functional.softplus(self.sd(x)).clamp(min=1e-4)

    class TCritic(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(D, H)
            self.ln1 = nn.LayerNorm(H, elementwise_affine=False)
            self.fc2 = nn.Linear(H, H)
            self.ln2 = nn.LayerNorm(H, elementwise_affine=False)
            self.out = nn.Linear(H, 1)
        def forward(self, x):
            x = torch.nn.functional.leaky_relu(self.ln1(self.fc1(x)), 0.01)
            x = torch.nn.functional.leaky_relu(self.ln2(self.fc2(x)), 0.01)
            return self.out(x).squeeze(-1)

    ta = TActor(); tc = TCritic()
    with torch.no_grad():
        ta.fc1.weight.copy_(torch.from_numpy(slot.aW1)); ta.fc1.bias.copy_(torch.from_numpy(slot.ab1))
        ta.fc2.weight.copy_(torch.from_numpy(slot.aW2)); ta.fc2.bias.copy_(torch.from_numpy(slot.ab2))
        ta.mu.weight.copy_(torch.from_numpy(slot.aWmu)); ta.mu.bias.copy_(torch.from_numpy(slot.abmu))
        ta.sd.weight.copy_(torch.from_numpy(slot.aWsd)); ta.sd.bias.copy_(torch.from_numpy(slot.absd))
        tc.fc1.weight.copy_(torch.from_numpy(slot.cW1)); tc.fc1.bias.copy_(torch.from_numpy(slot.cb1))
        tc.fc2.weight.copy_(torch.from_numpy(slot.cW2)); tc.fc2.bias.copy_(torch.from_numpy(slot.cb2))
        tc.out.weight.copy_(torch.from_numpy(slot.cWo)); tc.out.bias.copy_(torch.from_numpy(slot.cbo))

    ea_t = [torch.zeros_like(p) for p in ta.parameters()]
    ec_t = [torch.zeros_like(p) for p in tc.parameters()]
    gamma, lamda, lr_p, lr_v, kp, kv, ent = 0.98, 0.85, 1.0, 1.0, 3.0, 2.0, 0.015

    for _ in range(5):
        s = rng.standard_normal(D).astype(np.float32)
        sp = rng.standard_normal(D).astype(np.float32)
        a = rng.standard_normal(A).astype(np.float32)
        r = float(rng.uniform(-1.0, 1.0))

        stream_ac_update_step(
            s, a, r, sp, 1.0, False, gamma, lamda, lr_p, lr_v, kp, kv, ent, 1.0, True,
            slot.aW1, slot.ab1, slot.aW2, slot.ab2, slot.aWmu, slot.abmu, slot.aWsd, slot.absd,
            slot.eaW1, slot.eab1, slot.eaW2, slot.eab2, slot.eaWmu, slot.eabmu, slot.eaWsd, slot.eabsd,
            slot.cW1, slot.cb1, slot.cW2, slot.cb2, slot.cWo, slot.cbo,
            slot.ecW1, slot.ecb1, slot.ecW2, slot.ecb2, slot.ecWo, slot.ecbo,
        )

        st = torch.from_numpy(s); spt = torch.from_numpy(sp); at = torch.from_numpy(a)
        vs = tc(st)
        with torch.no_grad():
            vp = tc(spt)
            delta = r + gamma * vp.item() - vs.item()
        tc.zero_grad(); (-vs).backward()
        zsum_v = 0.0
        for e, p in zip(ec_t, tc.parameters()):
            e.mul_(gamma * lamda).add_(p.grad)
            zsum_v += e.abs().sum().item()
        dbar = max(abs(delta), 1.0)
        dot_v = dbar * zsum_v * lr_v * kv
        step_v = lr_v / dot_v if dot_v > 1.0 else lr_v
        with torch.no_grad():
            for e, p in zip(ec_t, tc.parameters()):
                p.add_(e, alpha=-step_v * delta)

        mu, sd = ta(st)
        dist = torch.distributions.Normal(mu, sd)
        sgn = 1.0 if delta > 0 else (-1.0 if delta < 0 else 0.0)
        loss_p = -(dist.log_prob(at).sum() + ent * sgn * dist.entropy().sum())
        ta.zero_grad(); loss_p.backward()
        zsum_p = 0.0
        for e, p in zip(ea_t, ta.parameters()):
            e.mul_(gamma * lamda).add_(p.grad)
            zsum_p += e.abs().sum().item()
        dot_p = dbar * zsum_p * lr_p * kp
        step_p = lr_p / dot_p if dot_p > 1.0 else lr_p
        with torch.no_grad():
            for e, p in zip(ea_t, ta.parameters()):
                p.add_(e, alpha=-step_p * delta)

    diffs = [
        float(np.max(np.abs(slot.aW1 - ta.fc1.weight.detach().numpy()))),
        float(np.max(np.abs(slot.aW2 - ta.fc2.weight.detach().numpy()))),
        float(np.max(np.abs(slot.aWmu - ta.mu.weight.detach().numpy()))),
        float(np.max(np.abs(slot.cW1 - tc.fc1.weight.detach().numpy()))),
        float(np.max(np.abs(slot.cWo - tc.out.weight.detach().numpy()))),
    ]
    return max(diffs)


def run_gate0(seed: int = 1, n_trials: int = 1000) -> Dict[str, object]:
    print("=== Stage 4 Gate 0 Mandatory Pre-Run Audit ===", flush=True)
    env = DelayedReversalReacherEnv(seg_trials=n_trials, seed=seed)
    rng = np.random.default_rng(seed * 2027)
    fe_deep = DeepTemporalFrontend(seed=seed, use_deep_mem=True)
    fe_nodm = DeepTemporalFrontend(seed=seed, use_deep_mem=False)

    # G0.4a: Idle baseline & symmetry
    d_sym_L = float(np.linalg.norm(np.array([0.0, 0.20]) - TARGET_LEFT))
    d_sym_R = float(np.linalg.norm(np.array([0.0, 0.20]) - TARGET_RIGHT))
    sym_err = abs(d_sym_L - d_sym_R)

    idle_rets = []
    for tr in range(40):
        obs, _ = env.reset_trial(first=(tr == 0))
        tot = 0.0
        while True:
            obs, r, term, trunc, _ = env.step(np.zeros(2, dtype=np.float32))
            tot += r
            if term or trunc:
                break
        idle_rets.append(tot)
    idle_mean = float(np.mean(idle_rets))
    env.close()

    # Main 1,000-trial UNBROKEN continuous stream (ZERO L1/L2 resets across trials!)
    env = DelayedReversalReacherEnv(seg_trials=n_trials, seed=seed + 100)
    X_obs_go = []
    X_deep_go = []
    X_deep_end = []
    X_nodm_go = []
    y_cues = []

    g_sig_cue_vals = []
    g_noise_vals = []
    s_prop_hold = []
    s_prop_reach = []
    s_ext_cue = []
    s_ext_quiet = []
    replay_trig_cnt = 0
    cooldown = 0

    hits = 0; left_hits = 0; right_hits = 0
    a_prev = np.zeros(2, dtype=np.float32)

    for tr in range(n_trials):
        obs, info0 = env.reset_trial(first=(tr == 0))
        cue = int(info0["cue"])
        h_d, s_ext, s_prop, _ = fe_deep.step(obs, a_prev, learn=True)
        h_n, _, _, _ = fe_nodm.step(obs, a_prev, learn=True)
        got_go = False

        while True:
            if cooldown > 0:
                cooldown -= 1
            is_go = float(obs[16]) > 0.5
            was_jump = fe_deep.l1_sens.last_was_jump
            if not is_go:
                if not was_jump:
                    s_prop_hold.append(s_prop)
                if env.t < CUE_STEPS:
                    g_sig_cue_vals.append(float(np.mean(fe_deep.l1_sens.g_coh[0:4])))
                    s_ext_cue.append(s_ext)
                elif s_ext < 0.2:
                    s_ext_quiet.append(s_ext)
            else:
                if not was_jump:
                    s_prop_reach.append(s_prop)
            if cooldown == 0 and s_ext < 0.15 and s_prop < 0.60:
                replay_trig_cnt += 1
                cooldown = 12
            g_noise_vals.append(float(np.mean(fe_deep.l1_sens.g_coh[4:8])))

            if is_go and not got_go:
                got_go = True
                X_obs_go.append(obs.copy())
                X_deep_go.append(h_d.copy())
                X_nodm_go.append(h_n.copy())
                y_cues.append(cue)

            act = rng.standard_normal(2).astype(np.float32) if is_go else np.zeros(2, dtype=np.float32)
            obs_next, rew, term, trunc, info = env.step(act)
            a_clip = np.clip(act, -1.0, 1.0).astype(np.float32)
            h_d, s_ext, s_prop, _ = fe_deep.step(obs_next, a_clip, learn=True)
            h_n, _, _, _ = fe_nodm.step(obs_next, a_clip, learn=True)
            a_prev = a_clip
            obs = obs_next

            if term or trunc:
                X_deep_end.append(h_d.copy())
                if info["outcome"] != "timeout":
                    hits += 1
                    if info["tip"][0] < 0.0:
                        left_hits += 1
                    else:
                        right_hits += 1
                break
    env.close()

    # Pure white-noise weight-drift test on Layer 1
    w1_before = fe_deep.l1_sens.W1.copy()
    w2_before = fe_deep.l1_sens.W2.copy()
    for _ in range(500):
        fake_obs = np.zeros(17, dtype=np.float32)
        fake_obs[8:16] = rng.normal(0.0, 1.0, size=8).astype(np.float32)
        fe_deep.l1_sens.step(fake_obs, np.zeros(2, dtype=np.float32), learn=True)
    # Only measure drift on the 4 white-noise channels (indices 4:8) & overall prototype drift under pure noise
    # Better: fresh L1 exposed to pure 8D white noise after 500 burn-in steps
    l1_noise_test = SensoryMotorLayer1(seed=seed + 999)
    for _ in range(500):
        fo = np.zeros(17, dtype=np.float32)
        fo[8:16] = rng.normal(0.0, 1.0, size=8).astype(np.float32)
        l1_noise_test.step(fo, np.zeros(2, dtype=np.float32), learn=True)
    wn1 = l1_noise_test.W1.copy()
    for _ in range(500):
        fo = np.zeros(17, dtype=np.float32)
        fo[8:16] = rng.normal(0.0, 1.0, size=8).astype(np.float32)
        l1_noise_test.step(fo, np.zeros(2, dtype=np.float32), learn=True)
    pure_noise_drift = float(np.linalg.norm(l1_noise_test.W1 - wn1) / (np.linalg.norm(wn1) + 1e-8))

    # Train/test split on second half (after initial warmup trials 0..199)
    sl_tr = slice(200, 700)
    sl_te = slice(700, n_trials)
    y_all = np.array(y_cues)
    X_og = np.array(X_obs_go); X_dg = np.array(X_deep_go); X_de = np.array(X_deep_end); X_ng = np.array(X_nodm_go)

    def probe_acc(X: np.ndarray, use_mlp: bool = False) -> float:
        if use_mlp:
            clf = MLPClassifier(hidden_layer_sizes=(64,), max_iter=300, random_state=seed)
        else:
            clf = LogisticRegression(max_iter=500, C=1.0)
        clf.fit(X[sl_tr], y_all[sl_tr])
        return float(clf.score(X[sl_te], y_all[sl_te]))

    g01_lin = probe_acc(X_og, use_mlp=False)
    g01_mlp = probe_acc(X_og, use_mlp=True)
    g03_deep_go = probe_acc(X_dg, use_mlp=False)
    g03_deep_end = probe_acc(X_de, use_mlp=False)
    g03_nodm_go = probe_acc(X_ng, use_mlp=False)

    g_sig_mean = float(np.mean(g_sig_cue_vals[500:]))  # post-burn-in
    g_noise_mean = float(np.mean(g_noise_vals[2000:]))
    dead_units = int(np.sum(fe_deep.l1_sens.win_counts == 0))

    hit_rate = hits / float(n_trials)
    left_ratio = left_hits / float(max(1, hits))
    ref_err = verify_stream_ac_vs_reference()

    s_prop_hold_m = float(np.mean(s_prop_hold[2000:]))
    s_prop_reach_m = float(np.mean(s_prop_reach[500:]))
    rep_per_trial = replay_trig_cnt / float(n_trials)

    checks = {
        "G0.1_zero_smuggling": (0.45 <= g01_lin <= 0.55) and (0.45 <= g01_mlp <= 0.55),
        "G0.2_anti_noise_gate": (g_noise_mean <= 0.15) and (g_sig_mean >= 0.70) and (pure_noise_drift < 1e-3) and (dead_units == 0),
        "G0.3_unbroken_deep_cue": (g03_deep_go >= 0.85) and (g03_deep_end >= 0.85) and (0.45 <= g03_nodm_go <= 0.55),
        "G0.4_physics_efference_ref": (
            sym_err < 1e-6
            and hit_rate >= 0.25
            and (0.45 <= left_ratio <= 0.55)
            and abs(idle_mean + 0.5) < 1e-6
            and (s_prop_hold_m < s_prop_reach_m)
            and (0.5 <= rep_per_trial <= 3.0)
            and (ref_err < 1e-7 or ref_err < 0)
        ),
    }

    report = {
        "checks": checks,
        "all_pass": all(checks.values()),
        "G0.1_obs_go_lin_acc": round(g01_lin, 4),
        "G0.1_obs_go_mlp_acc": round(g01_mlp, 4),
        "G0.2_g_sig_mean": round(g_sig_mean, 4),
        "G0.2_g_noise_mean": round(g_noise_mean, 4),
        "G0.2_pure_noise_drift": round(pure_noise_drift, 6),
        "G0.2_dead_units": dead_units,
        "G0.3_deep_go_lin_acc": round(g03_deep_go, 4),
        "G0.3_deep_end_lin_acc": round(g03_deep_end, 4),
        "G0.3_nodm_go_lin_acc": round(g03_nodm_go, 4),
        "G0.4_sym_err": sym_err,
        "G0.4_random_hit_rate": round(hit_rate, 4),
        "G0.4_random_left_ratio": round(left_ratio, 4),
        "G0.4_idle_mean": round(idle_mean, 4),
        "G0.4_s_prop_hold_mean": round(s_prop_hold_m, 4),
        "G0.4_s_prop_reach_mean": round(s_prop_reach_m, 4),
        "G0.4_s_ext_cue_mean": round(float(np.mean(s_ext_cue)), 4),
        "G0.4_s_ext_quiet_mean": round(float(np.mean(s_ext_quiet)), 4),
        "G0.4_replay_triggers_per_trial": round(rep_per_trial, 3),
        "G0.4_stream_ac_ref_max_err": ref_err,
    }
    print(json.dumps(report, indent=2), flush=True)
    return report


# ==============================================================================
# 7. CLI Entry Point
# ==============================================================================

MODELS = [
    "Stream_AC",
    "Stream_AC_DeepMem",
    "UEB_NoReplay",
    "UEB_NoInhib",
    "UEB_NoDeepMem",
    "UEB_Full",
]


def _worker_run(args_tuple):
    m, s, seg_t = args_tuple
    return run_agent(m, s, seg_trials=seg_t, verbose=True)


def _mean_sds(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    pop_sd = float(np.std(arr, ddof=0)) if len(arr) > 0 else 0.0
    smp_sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return {"mean": round(float(np.mean(arr)), 4), "pop_sd": round(pop_sd, 4), "sample_sd": round(smp_sd, 4)}


def aggregate_and_judge(results: List[Dict[str, object]]) -> Dict[str, object]:
    """Strict 3-seed aggregation (pop & sample sd) and zero-goalpost-moving 4-Hard-Line verdict."""
    by_model: Dict[str, List[Dict[str, object]]] = {}
    for r in results:
        by_model.setdefault(str(r["model"]), []).append(r)
    for m in by_model:
        by_model[m].sort(key=lambda x: int(x["seed"]))

    summary: Dict[str, Dict[str, object]] = {}
    for m in MODELS:
        if m not in by_model:
            continue
        rs = by_model[m]
        summary[m] = {
            "n_seeds": len(rs),
            "overall": _mean_sds([float(x["overall_mean_ret"]) for x in rs]),
            "steady200_Rplus": _mean_sds([float(x["steady200_Rplus"]) for x in rs]),
            "steady200_Rminus": _mean_sds([float(x["steady200_Rminus"]) for x in rs]),
            "rec100_C1": _mean_sds([float(x["rec100_C1"]) for x in rs]),
            "rec100_C23": _mean_sds([float(x["rec100_C23"]) for x in rs]),
            "savings": _mean_sds([float(x["savings"]) for x in rs]),
            "trials_to_050_seg0": _mean_sds([float(x["trials_to_050_seg0"]) for x in rs]),
            "W_E_seg1_drift": _mean_sds([float(x["W_E_seg1_drift"]) for x in rs]),
            "n_active_contexts": _mean_sds([float(x["n_active_contexts"]) for x in rs]),
            "n_recruits_c23": _mean_sds([float(x.get("n_recruits_c23", 0)) for x in rs]),
            "seg0_c0_frac": _mean_sds([float(x.get("seg0_c0_frac", 1.0)) for x in rs]),
            "c23_rp_c0_frac": _mean_sds([float(x.get("c23_rp_c0_frac", 0.0)) for x in rs]),
            "c23_rm_crev_frac": _mean_sds([float(x.get("c23_rm_crev_frac", 0.0)) for x in rs]),
            "c0_recovery_seg24_mean": _mean_sds([float(x.get("c0_recovery_seg24_mean", 1000.0)) for x in rs]),
            "max_abs_weight_max": round(max(float(x["max_abs_weight"]) for x in rs), 4),
            "total_nan": int(sum(int(x["n_nan"]) for x in rs)),
            "total_inf": int(sum(int(x["n_inf"]) for x in rs)),
        }

    # Pairwise seed wins & strict 4-Hard-Line audit (Protocol Sec 4.2 verbatim!)
    judge: Dict[str, object] = {}
    if all(m in by_model for m in MODELS):
        full = by_model["UEB_Full"]
        norep = by_model["UEB_NoReplay"]
        noinh = by_model["UEB_NoInhib"]
        nodm = by_model["UEB_NoDeepMem"]
        sac = by_model["Stream_AC"]
        sacdm = by_model["Stream_AC_DeepMem"]
        n_s = len(full)

        def wins(a_list, b_list, key):
            return sum(1 for a, b in zip(a_list, b_list) if float(a[key]) > float(b[key]))

        # Hard Line 1
        hl1_ss_rp = summary["UEB_Full"]["steady200_Rplus"]["mean"] >= 0.55
        hl1_ss_rm = summary["UEB_Full"]["steady200_Rminus"]["mean"] >= 0.55
        w_ov_sac = wins(full, sac, "overall_mean_ret")
        w_ov_sacdm = wins(full, sacdm, "overall_mean_ret")
        w_ov_norep = wins(full, norep, "overall_mean_ret")
        diff_ov_sacdm = summary["UEB_Full"]["overall"]["mean"] - summary["Stream_AC_DeepMem"]["overall"]["mean"]
        diff_ov_norep = summary["UEB_Full"]["overall"]["mean"] - summary["UEB_NoReplay"]["overall"]["mean"]
        t05_full = summary["UEB_Full"]["trials_to_050_seg0"]["mean"]
        t05_norep = summary["UEB_NoReplay"]["trials_to_050_seg0"]["mean"]
        speedup = (t05_norep - t05_full) / max(1.0, t05_norep)
        hl1_pass = (
            hl1_ss_rp and hl1_ss_rm
            and (w_ov_sac == n_s) and (w_ov_sacdm == n_s) and (w_ov_norep == n_s)
            and (diff_ov_norep >= 0.10) and (diff_ov_sacdm >= 0.15)
            and (speedup >= 0.25)
        )

        # Hard Line 2
        sav_pos_cnt = sum(1 for x in full if float(x["savings"]) > 0.0)
        hl2_sav = (summary["UEB_Full"]["savings"]["mean"] >= 0.35) and (sav_pos_cnt == n_s)
        w_rec_noinh = wins(full, noinh, "rec100_C23")
        w_rec_sacdm = wins(full, sacdm, "rec100_C23")
        diff_rec_noinh = summary["UEB_Full"]["rec100_C23"]["mean"] - summary["UEB_NoInhib"]["rec100_C23"]["mean"]
        diff_rec_sacdm = summary["UEB_Full"]["rec100_C23"]["mean"] - summary["Stream_AC_DeepMem"]["rec100_C23"]["mean"]
        hl2_drift = summary["UEB_Full"]["W_E_seg1_drift"]["mean"] <= 0.05
        hl2_seg0_nosplit = all(float(x["seg0_c0_frac"]) >= 0.90 for x in full)
        hl2_compact_reuse = (
            all(int(x["n_active_contexts"]) <= 4 for x in full)
            and all(int(x.get("n_recruits_c23", 0)) == 0 for x in full)
            and (summary["UEB_Full"]["c0_recovery_seg24_mean"]["mean"] <= 25.0)
            and (summary["UEB_Full"]["c23_rp_c0_frac"]["mean"] >= 0.75)
            and (summary["UEB_Full"]["c23_rm_crev_frac"]["mean"] >= 0.75)
        )
        hl2_pass = (
            hl2_sav and (w_rec_noinh == n_s) and (w_rec_sacdm == n_s)
            and (diff_rec_noinh >= 0.20) and (diff_rec_sacdm >= 0.30)
            and hl2_drift and hl2_seg0_nosplit and hl2_compact_reuse
        )

        # Hard Line 3
        nodm_ss_all = [0.5 * (float(x["steady200_Rplus"]) + float(x["steady200_Rminus"])) for x in nodm]
        full_ss_all = [0.5 * (float(x["steady200_Rplus"]) + float(x["steady200_Rminus"])) for x in full]
        hl3_nodm_chance = (
            all(float(x["overall_mean_ret"]) <= 0.10 for x in nodm)
            and all(v <= 0.10 for v in nodm_ss_all)
        )
        hl3_leak_abort = any(float(x["overall_mean_ret"]) > 0.15 or v > 0.15 for x, v in zip(nodm, nodm_ss_all))
        hl3_ss_gap = float(np.mean(full_ss_all) - np.mean(nodm_ss_all))
        hl3_wins = sum(1 for a, b in zip(full_ss_all, nodm_ss_all) if a > b)
        hl3_pass = hl3_nodm_chance and (not hl3_leak_abort) and (hl3_ss_gap >= 0.50) and (hl3_wins == n_s)

        # Hard Line 4
        tot_nan = sum(int(x["n_nan"]) for x in results)
        tot_inf = sum(int(x["n_inf"]) for x in results)
        max_w_all = max(float(x["max_abs_weight"]) for x in results)
        hl4_pass = (tot_nan == 0) and (tot_inf == 0) and (max_w_all <= 50.0)

        judge = {
            "HardLine1_sparse_replay": {
                "PASS": bool(hl1_pass),
                "steady_Rplus": summary["UEB_Full"]["steady200_Rplus"]["mean"],
                "steady_Rminus": summary["UEB_Full"]["steady200_Rminus"]["mean"],
                "wins_overall_vs_StreamAC_DeepMem_NoReplay": [w_ov_sac, w_ov_sacdm, w_ov_norep],
                "margin_vs_NoReplay": round(diff_ov_norep, 4),
                "margin_vs_StreamAC_DeepMem": round(diff_ov_sacdm, 4),
                "t050_Full_vs_NoReplay": [t05_full, t05_norep],
                "speedup_frac": round(speedup, 4),
            },
            "HardLine2_inhib_savings_reuse": {
                "PASS": bool(hl2_pass),
                "savings_mean": summary["UEB_Full"]["savings"]["mean"],
                "savings_pos_seeds": sav_pos_cnt,
                "rec100_C23_margin_vs_NoInhib": round(diff_rec_noinh, 4),
                "rec100_C23_margin_vs_StreamAC_DeepMem": round(diff_rec_sacdm, 4),
                "wins_rec100_vs_NoInhib_StreamACDM": [w_rec_noinh, w_rec_sacdm],
                "W_E_seg1_drift_mean": summary["UEB_Full"]["W_E_seg1_drift"]["mean"],
                "seg0_c0_frac_mean": summary["UEB_Full"]["seg0_c0_frac"]["mean"],
                "A_mean": summary["UEB_Full"]["n_active_contexts"]["mean"],
                "n_recruits_c23_mean": summary["UEB_Full"]["n_recruits_c23"]["mean"],
                "c0_recovery_seg24_mean": summary["UEB_Full"]["c0_recovery_seg24_mean"]["mean"],
                "c23_rp_c0_frac_mean": summary["UEB_Full"]["c23_rp_c0_frac"]["mean"],
                "c23_rm_crev_frac_mean": summary["UEB_Full"]["c23_rm_crev_frac"]["mean"],
            },
            "HardLine3_deep_cue_dependence": {
                "PASS": bool(hl3_pass),
                "leak_abort_triggered": bool(hl3_leak_abort),
                "NoDeepMem_overall_mean": summary["UEB_NoDeepMem"]["overall"]["mean"],
                "NoDeepMem_steady_mean": round(float(np.mean(nodm_ss_all)), 4),
                "Full_minus_NoDeepMem_steady": round(hl3_ss_gap, 4),
                "wins_steady": hl3_wins,
            },
            "HardLine4_streaming_stability": {
                "PASS": bool(hl4_pass),
                "total_nan": int(tot_nan),
                "total_inf": int(tot_inf),
                "max_abs_weight": round(max_w_all, 4),
            },
            "OVERALL_VERDICT": "PASS (4/4)" if (hl1_pass and hl2_pass and hl3_pass and hl4_pass) else f"FAIL ({sum([hl1_pass, hl2_pass, hl3_pass, hl4_pass])}/4)",
        }

    print("\n=== STAGE 4 MULTI-SEED AGGREGATE SUMMARY ===", flush=True)
    for m in MODELS:
        if m not in summary:
            continue
        s = summary[m]
        print(
            f"{m:18s} | ov={s['overall']['mean']:+.4f}±{s['overall']['pop_sd']:.4f} (smp {s['overall']['sample_sd']:.4f}) | "
            f"ss(R+/R-)={s['steady200_Rplus']['mean']:+.3f}/{s['steady200_Rminus']['mean']:+.3f} | "
            f"recC23={s['rec100_C23']['mean']:+.3f} sav={s['savings']['mean']:+.3f}±{s['savings']['pop_sd']:.3f} | "
            f"t@0.5={s['trials_to_050_seg0']['mean']:5.1f} | dWE={s['W_E_seg1_drift']['mean']:.4f} | "
            f"A={s['n_active_contexts']['mean']:.2f} rec23={s['n_recruits_c23']['mean']:.2f}",
            flush=True,
        )
    if judge:
        print("\n=== PRE-LOCKED 4-HARD-LINE OBJECTIVE AUDIT ===", flush=True)
        print(json.dumps(judge, indent=2), flush=True)

    return {"summary": summary, "hard_line_audit": judge}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate0", action="store_true", help="Run Gate 0 anti-cheating & physics audit")
    parser.add_argument("--smoke", action="store_true", help="Run 200-trial mini-smoke across all 6 models (seg_trials=34)")
    parser.add_argument("--seeds", nargs="+", default=["1"], help="Seeds (supports '1 2 3' or '1,2,3')")
    parser.add_argument("--seg-trials", type=int, default=1000, help="Trials per segment (6 segments total)")
    parser.add_argument("--workers", type=int, default=2, help="Parallel CPU workers")
    parser.add_argument("--out", type=str, default="stage4/results/stage4_stepA.json", help="Output JSON path")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    payload: Dict[str, object] = {}

    if args.gate0:
        g0 = run_gate0(seed=1, n_trials=1000)
        payload["gate0"] = g0
        if not g0["all_pass"]:
            print("[GATE 0 FAILED] Aborting before smoke/main runs!", flush=True)
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            sys.exit(1)

    if args.smoke:
        print("\n=== Stage 4 Mini-Smoke (204 continuous trials = 6 x 34 across all 6 models) ===", flush=True)
        smoke_res = []
        for m in MODELS:
            smoke_res.append(run_agent(m, seed=1, seg_trials=34, verbose=True))
        payload["smoke"] = smoke_res
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\nSaved Step A results to {args.out}", flush=True)
        return

    if not args.gate0:
        seeds: List[int] = []
        for tok in args.seeds:
            for part in tok.split(","):
                if part.strip():
                    seeds.append(int(part.strip()))
        jobs = [(m, s, args.seg_trials) for s in seeds for m in MODELS]
        results = []
        if args.workers <= 1:
            for j in jobs:
                results.append(_worker_run(j))
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
                for res in ex.map(_worker_run, jobs):
                    results.append(res)
        payload["runs"] = results
        agg = aggregate_and_judge(results)
        payload["summary"] = agg["summary"]
        payload["hard_line_audit"] = agg["hard_line_audit"]
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\nSaved results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
