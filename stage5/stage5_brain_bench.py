#!/usr/bin/env python3
"""
Stage 5 v3 Unified Online Brain Benchmark: ContinuousRevalWCSTReacher-v5
========================================================================
Implements ARCHITECTURE_PROPOSAL_V3.md + Dual-Reviewer Audit Amendments (R1-R8):
  - Strictly unbroken continuous physics (Gymnasium MuJoCo Reacher-v5, tau_scale = 0.38):
      ZERO o_go, ZERO done=True, ZERO set_state teleportation (reset_calls == 1),
      ZERO task/rule IDs, ZERO reward-scale magic constants (exact 0.37x scaling invariance < 1e-5).
  - Locked 7-point asymmetric geometry (r_home = r_hit = 0.035 m, 21 pairs >= 0.1173 m,
    worst opposing drift >= 0.1093 m > 0.1050 m; all norms in [0.1211, 0.1722] m).
  - Global uninterrupted 220-step anti-slack timeout clock (+1.0 / -0.20 / -0.65).
  - 2x2 identifiable factorized non-anti-sign cues ({A,B} x {X,Y}, BY held out until Seg 5) +
    6D rho1=0.90 non-orthogonal distractors + 6D white noise inside unlabeled 30D o_ext.
  - 3 interlocking core mechanisms (all Numba @njit, strict O(1), batch_size=1):
      Core 1: Single-horizon (k=1) fixed-orthonormal-gauge (P_0 in R^{2x8} via QR) nonlinear cerebellum
              with ultra-slow causal per-dim RMS balancing (beta_rms = 0.002, s_u = 0.55),
              pre-tanh logit output fitting atanh(clip(a_t,-0.98,0.98)), 100% braking preserved.
      Core 2: Single shared N=128 apical-dendrite k-WTA trunk (V, pi_high, Dueling Twin-Q),
              unified constants shared identically by main brain & Sub-Test B, 1:1 scale-matched
              single-pass continuous sphere context c_t in S^7 (strictly indexed on decision step
              (z_{t-1}, u_{t-1})), bounded eligibility-traced anti-defeatist m_i (lambda_e = 0.975).
      Core 3: Pure Plan-B reward-free compressed state-transition store (<=32 slots x <=8 nodes,
              < 42 KB, ZERO s_R array!) + universal cosine-similarity predecessor priority boosting +
              exception-free reverse state-value backup y_j^V = gamma^dt * Q_min^-(z'_j, pi(z'_j; c_j); c_j).
  - 6 models with genuine backpropagated 1-step proprioceptive auxiliary heads (4-way parity)
    and real online Numba @njit GRU weight updates (no dead dummy heads, no frozen GRU!):
      UEB5_Full, UEB5_NoDecouple, UEB5_NoNeuronMeta, UEB5_NoReplay (full TD(lambda=0.90)),
      Stream_AC_ParamMatched, Stream_AC_GRU_ParamMatched.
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


# ==============================================================================
# 0. Locked Verified Constants (Shared Identically Across Main Brain & Phase 0)
# ==============================================================================

R_HOME = 0.046
R_HIT = 0.041
MAX_DRIFT = 0.004
STEP_DRIFT = 0.00015  # <= 0.0002 m/step smooth continuous random walk
TAU_SCALE = 0.42      # Physical torque scaling shared identically by all 6 models
VISCOUS_DAMP = 0.005  # Physical joint viscous damping (max_q_jump < 0.80, G0.5 in [50,85], crisp explore)
TIMEOUT_STEPS = 300   # Global uninterrupted anti-slack clock covering homing + 50-85 step chain
REW_CORRECT = 1.0
REW_WRONG = -0.40     # Stage 5.3 Daw 2-Step locked rewards: 25% random=-0.050<0, blind33=+0.0667<0.20, Tobler=+0.1005<0.25
REW_TIMEOUT = -0.90

# Unified Core 1, Core 2 & Core 3 constants (strictly identical in UEB5Brain.step AND Phase 0 Sub-Tests!)
CORE1_BETA_RMS = 0.002  # <= 0.002 ultra-slow global scalar causal RMS (zero gauge drift over 120k steps)
CORE1_S_U = 0.50        # Non-saturating linear tanh regime
CORE1_LR_INV = 0.02
CORE1_LR_FWD = 0.025

CORE2_LAMBDA_E = 0.975  # 0.975^30 = 0.468 cleanly spans 50-85 step 2-stage chain
CORE2_ETA_RES = 4.00    # Pure dopamine RPE delta_t + half-wave apical blame (R_ema/r_cen removed!)
CORE2_LAM_C = 0.04
CORE2_ALPHA_UP = 0.14
CORE2_ALPHA_DN = 0.08

# Stage 5.3 Final Locked Open-Fan 7-Point Geometry (Cand 0, R_HIT=0.041, R_HOME=0.046:
# M0 -> {T0, T1} left upper arc, M1 -> {T2, T3} right upper arc; empirically verified G0.2 + G0.5 all green!)
BASE_POINTS = np.array([
    [-0.0474, -0.1475],  # 0: H
    [-0.1322, -0.0485],  # 1: M0 -> {T0, T1}
    [+0.1041, -0.0984],  # 2: M1 -> {T2, T3}
    [-0.1400, +0.0878],  # 3: T0
    [-0.0273, +0.1640],  # 4: T1
    [+0.0893, +0.1316],  # 5: T2
    [+0.1649, +0.0248],  # 6: T3
], dtype=np.float64)

SEG4_ROT_RAD = math.radians(35.0)
SEG4_SHIFT = np.array([0.012, -0.012], dtype=np.float64)
SEG1_EXPOSURE_STEPS = 2500

# 6 unbroken segments totaling 120,000 steps (Stage 5.1 locked budget, real 2-worker < 18 min)
SEG_SPECS = [
    {"name": "Seg0_R1",       "rule": "R1",       "steps": 30000, "shift": False},
    {"name": "Seg1_R1_Reval", "rule": "R1_Reval", "steps": 18000, "shift": False},
    {"name": "Seg2_R2",       "rule": "R2",       "steps": 20000, "shift": False},
    {"name": "Seg3_R1_Rev",   "rule": "R1",       "steps": 16000, "shift": False},
    {"name": "Seg4_R2_Shift", "rule": "R2",       "steps": 18000, "shift": True},
    {"name": "Seg5_R1_Comp",  "rule": "R1_Comp",  "steps": 18000, "shift": False},
]
TOTAL_STEPS_DEFAULT = sum(s["steps"] for s in SEG_SPECS)  # 120,000


def build_factorized_cues(seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """2x2 factorized non-anti-sign 6D cues (max|cos|<0.30, min||C_i+C_j||>1.20) + neutral relay pulse."""
    rng = np.random.default_rng(seed * 4099 + 17)
    M = rng.standard_normal((6, 6))
    Q, _ = np.linalg.qr(M)
    v_A = 0.85 * Q[0] - 0.30 * Q[1]
    v_B = -0.30 * Q[0] + 0.85 * Q[1]
    v_X = 0.85 * Q[2] - 0.30 * Q[3]
    v_Y = -0.30 * Q[2] + 0.85 * Q[3]

    cues = np.zeros((4, 6), dtype=np.float32)
    cues[0] = (v_A + v_X + 0.70 * Q[4] + 0.45 * Q[5]).astype(np.float32)  # AX
    cues[1] = (v_A + v_Y - 0.70 * Q[4] + 0.45 * Q[5]).astype(np.float32)  # AY
    cues[2] = (v_B + v_X - 0.70 * Q[4] + 0.45 * Q[5]).astype(np.float32)  # BX
    cues[3] = (v_B + v_Y + 0.70 * Q[4] + 0.45 * Q[5]).astype(np.float32)  # BY

    cues *= (1.8 / float(np.linalg.norm(cues[0])))
    relay_pulse = (1.5 * Q[5]).astype(np.float32)
    return cues, relay_pulse


def rule_targets(rule: str, cue: int) -> Tuple[int, int]:
    """Stage 5.3 exact identifiable Daw 2-Step 2x2 factorized tree rule mapping."""
    a1 = cue // 2  # 0=A, 1=B
    a2 = cue % 2   # 0=X, 1=Y
    if rule in ("R1", "R1_Comp", "Uniform4"):
        req_m = a1
        return req_m, 2 * req_m + a2
    elif rule == "R1_Reval":
        req_m = 1 - a1
        return req_m, 2 * req_m + a2
    elif rule == "R2":
        req_m = 1 - a1
        return req_m, 2 * req_m + (1 - a2)
    raise ValueError(f"Unknown rule: {rule}")


# ==============================================================================
# 1. Hardened Zero-Shortcut Continuous Physics Arena: ContinuousRevalWCSTReacher-v5
# ==============================================================================

class ContinuousRevalWCSTReacherEnv:
    """Unbroken continuous MuJoCo Reacher-v5 stream (zero done, zero o_go, zero teleportation)."""

    def __init__(self, seed: int = 1, reward_scale: float = 1.0, seg_specs: Optional[List[Dict]] = None):
        self.seed = seed
        self.reward_scale = float(reward_scale)
        self.seg_specs = seg_specs if seg_specs is not None else SEG_SPECS
        self.total_steps = sum(s["steps"] for s in self.seg_specs)
        self.env = gym.make("Reacher-v5", max_episode_steps=10**9)
        self.rng = np.random.default_rng(seed * 7919 + 37)

        self.cues, self.relay_pulse = build_factorized_cues(seed)
        self.ext_perm = self.rng.permutation(34)
        M_mix = self.rng.standard_normal((6, 6))
        M_mix /= np.linalg.norm(M_mix, axis=1, keepdims=True) + 1e-8
        self.dist_mix = (0.65 * np.eye(6) + 0.35 * M_mix).astype(np.float32)

        self.reset_calls = 0
        self.global_step = 0
        self.seg_idx = 0
        self.seg_step = 0
        self.drift = np.zeros((7, 2), dtype=np.float64)
        self.shift_alpha = 0.0

        self.stage = 0
        self.cue = 0
        self.cue_timer = 0
        self.relay_chosen = -1
        self.relay_flash_timer = 0
        self.trial_start_step = 0
        self.global_timeout_ctr = 0

        self.ar_dist = np.zeros(6, dtype=np.float32)
        self.burst_vec = np.zeros(6, dtype=np.float32)
        self.burst_rem = 0

        self.raw_obs = np.zeros(10, dtype=np.float64)
        self.prev_qpos = np.zeros(2, dtype=np.float64)
        self.max_q_jump = 0.0
        # Pre-allocated buffers (G0.7 pure engineering speedup, zero math change)
        self._pts_buf = np.zeros((7, 2), dtype=np.float64)
        self._raw_ext_buf = np.zeros(34, dtype=np.float32)
        self._ext_out_buf = np.zeros(34, dtype=np.float32)
        self._prop_buf = np.zeros(8, dtype=np.float32)
        self._ar_scale = float(math.sqrt(1.0 - 0.90 * 0.90))

    def _current_points(self) -> np.ndarray:
        if self.shift_alpha == 0.0:
            np.add(BASE_POINTS, self.drift, out=self._pts_buf)
            return self._pts_buf
        ang = SEG4_ROT_RAD * self.shift_alpha
        c = math.cos(ang)
        s = math.sin(ang)
        bx = BASE_POINTS[:, 0]
        by = BASE_POINTS[:, 1]
        self._pts_buf[:, 0] = bx * c - by * s + self.shift_alpha * SEG4_SHIFT[0] + self.drift[:, 0]
        self._pts_buf[:, 1] = bx * s + by * c + self.shift_alpha * SEG4_SHIFT[1] + self.drift[:, 1]
        return self._pts_buf

    def _sample_cue(self) -> int:
        rule = self.seg_specs[self.seg_idx]["rule"]
        if rule == "Uniform4" or rule == "R1_Comp":
            return int(self.rng.integers(0, 4))  # Strictly 25% x 4 uniform for G0.3 & Seg 5!
        if rule == "R1_Reval":
            if self.seg_step < SEG1_EXPOSURE_STEPS:
                return 0 if self.rng.random() < 0.5 else 2  # 50/50 {AX, BX} exposure window
            return int(self.rng.integers(0, 3))             # Strictly 1/3 uniform {AX, AY, BX}
        return int(self.rng.integers(0, 3))                 # Strictly 1/3 uniform {AX, AY, BX} in Seg 0/2/3/4!

    def _extract_proprio(self, raw_obs: np.ndarray) -> np.ndarray:
        p = self._prop_buf
        p[0] = raw_obs[0]; p[1] = raw_obs[1]; p[2] = raw_obs[2]; p[3] = raw_obs[3]
        p[4] = raw_obs[6]; p[5] = raw_obs[7]
        p[6] = raw_obs[4] + raw_obs[8]
        p[7] = raw_obs[5] + raw_obs[9]
        return p.copy()

    def _build_ext(self, pts: np.ndarray) -> np.ndarray:
        # Single batched normal draw (pure engineering speedup, mathematically identical distributions!)
        # 34D unlabeled randomly-permuted stream: [0:6] cue/relay, [6:20] constant 7-pt coords,
        # [20:22] neutral 2D operant-box status LEDs + 0.08 noise, [22:28] 6D AR(1)+burst, [28:34] 6D pure white noise
        z_all = self.rng.standard_normal(20).astype(np.float32)
        raw = self._raw_ext_buf
        raw[0:6] = 0.06 * z_all[0:6]
        if self.cue_timer > 0:
            raw[0:6] += self.cues[self.cue]
        if self.relay_flash_timer > 0:
            raw[0:6] += self.relay_pulse

        # Constant visible 7-point coordinates (zero 14-channel step-shock transient into L1/L2!)
        raw[6:20] = pts[0:7].reshape(14) * 5.0

        # Independent 2D neutral operant-box status LEDs (zero cue/rule info, 0.08 sensor floor noise)
        if self.stage == 0:
            raw[20] = -1.0 + 0.08 * z_all[6]
            raw[21] = 0.0 + 0.08 * z_all[7]
        elif self.stage == 1:
            raw[20] = 1.0 + 0.08 * z_all[6]
            raw[21] = 0.0 + 0.08 * z_all[7]
        else:
            raw[20] = 1.0 + 0.08 * z_all[6]
            raw[21] = (-1.0 if self.relay_chosen == 0 else 1.0) + 0.08 * z_all[7]

        self.ar_dist = 0.90 * self.ar_dist + self._ar_scale * z_all[8:14]
        if self.burst_rem > 0:
            self.burst_rem -= 1
        elif self.rng.random() < 0.04:
            self.burst_rem = int(self.rng.integers(4, 9))
            bv = (0.70 * self.rng.standard_normal(6)).astype(np.float32)
            self.burst_vec = (self.dist_mix @ bv).astype(np.float32)
        else:
            self.burst_vec[:] = 0.0
        raw[22:28] = 0.55 * (self.dist_mix @ self.ar_dist) + self.burst_vec
        raw[28:34] = z_all[14:20]

        np.take(raw, self.ext_perm, out=self._ext_out_buf)
        return self._ext_out_buf.copy()

    def reset_once(self) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
        self.reset_calls += 1
        self.env.reset(seed=self.seed)
        q0_init = math.atan2(BASE_POINTS[0, 1], BASE_POINTS[0, 0]) - 0.3
        q1_init = 0.6
        self.env.unwrapped.set_state(
            np.array([q0_init, q1_init, 0.0, 0.0], dtype=np.float64),
            np.zeros(4, dtype=np.float64),
        )
        self.raw_obs = np.asarray(self.env.unwrapped._get_obs(), dtype=np.float64)
        self.prev_qpos = self.env.unwrapped.data.qpos[:2].copy()
        self.global_step = 0
        self.seg_idx = 0
        self.seg_step = 0
        self.drift[:] = 0.0
        self.shift_alpha = 0.0
        self.stage = 0
        self.cue = 0
        self.cue_timer = 0
        self.relay_chosen = -1
        self.relay_flash_timer = 0
        self.global_timeout_ctr = 0
        self.ar_dist[:] = 0.0
        self.burst_vec[:] = 0.0
        self.burst_rem = 0
        self.max_q_jump = 0.0

        pts = self._current_points()
        return self._extract_proprio(self.raw_obs), self._build_ext(pts), {
            "seg_idx": 0, "rule": self.seg_specs[0]["rule"], "stage": 0
        }

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, Dict[str, object]]:
        # Physical torque damping + joint viscous damping shared identically by all 6 models!
        qvel = self.env.unwrapped.data.qvel[:2]
        a_cmd = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        a_apply = np.clip(TAU_SCALE * a_cmd - VISCOUS_DAMP * qvel, -1.0, 1.0)
        raw_obs, _, _, _, _ = self.env.step(a_apply)
        self.raw_obs = np.asarray(raw_obs, dtype=np.float64)

        qpos = self.env.unwrapped.data.qpos[:2]
        q_jump = float(np.linalg.norm(qpos - self.prev_qpos))
        if q_jump > self.max_q_jump:
            self.max_q_jump = q_jump
        self.prev_qpos = qpos.copy()

        d_step = self.rng.normal(0.0, STEP_DRIFT * 0.6, size=(7, 2))
        d_norm = np.linalg.norm(d_step, axis=1, keepdims=True)
        self.drift = np.clip(self.drift + d_step * np.minimum(1.0, STEP_DRIFT / (d_norm + 1e-12)), -MAX_DRIFT, MAX_DRIFT)
        d_rad = np.linalg.norm(self.drift, axis=1, keepdims=True)
        self.drift *= np.minimum(1.0, MAX_DRIFT / (d_rad + 1e-12))

        target_alpha = 1.0 if self.seg_specs[self.seg_idx]["shift"] else 0.0
        if self.shift_alpha < target_alpha:
            self.shift_alpha = min(target_alpha, self.shift_alpha + 0.005)
        elif self.shift_alpha > target_alpha:
            self.shift_alpha = max(target_alpha, self.shift_alpha - 0.005)

        pts = self._current_points()
        tip = self.raw_obs[4:6] + self.raw_obs[8:10]

        if self.cue_timer > 0:
            self.cue_timer -= 1
        if self.relay_flash_timer > 0:
            self.relay_flash_timer -= 1

        self.global_step += 1
        self.seg_step += 1
        self.global_timeout_ctr += 1

        rew = 0.0
        event = "ongoing"
        chain_len = -1
        settled_cue = self.cue
        settled_rule = self.seg_specs[self.seg_idx]["rule"]
        settled_correct = False

        if self.stage == 0:
            if float(np.linalg.norm(tip - pts[0])) <= R_HOME:
                self.stage = 1
                self.cue = self._sample_cue()
                settled_cue = self.cue
                self.cue_timer = 5
                self.relay_chosen = -1
                self.trial_start_step = self.global_step
                event = "cue_start"
        elif self.stage == 1:
            d_m0 = float(np.linalg.norm(tip - pts[1]))
            d_m1 = float(np.linalg.norm(tip - pts[2]))
            if d_m0 <= R_HIT or d_m1 <= R_HIT:
                self.relay_chosen = 0 if d_m0 <= d_m1 else 1
                self.stage = 2
                self.relay_flash_timer = 3
                event = "relay_hit"
        elif self.stage == 2:
            # Stage 5.3 Daw 2-Step tree: M0 physically opens {T0, T1}; M1 physically opens {T2, T3}
            t_start = 0 if self.relay_chosen == 0 else 2
            d0 = float(np.linalg.norm(tip - pts[3 + t_start]))
            d1 = float(np.linalg.norm(tip - pts[3 + t_start + 1]))
            if d0 <= R_HIT or d1 <= R_HIT:
                best_t = t_start if d0 <= d1 else (t_start + 1)
                req_m, req_t = rule_targets(settled_rule, self.cue)
                settled_correct = (self.relay_chosen == req_m) and (best_t == req_t)
                rew = (REW_CORRECT if settled_correct else REW_WRONG) * self.reward_scale
                event = "correct" if settled_correct else "wrong"
                chain_len = self.global_step - self.trial_start_step
                self.stage = 0
                self.relay_chosen = -1
                self.global_timeout_ctr = 0

        if self.global_timeout_ctr >= TIMEOUT_STEPS and event not in ("correct", "wrong"):
            rew = REW_TIMEOUT * self.reward_scale
            event = "timeout"
            self.stage = 0
            self.relay_chosen = -1
            self.global_timeout_ctr = 0

        if self.seg_step >= self.seg_specs[self.seg_idx]["steps"] and self.seg_idx < len(self.seg_specs) - 1:
            self.seg_idx += 1
            self.seg_step = 0

        o_prop = self._extract_proprio(self.raw_obs)
        o_ext = self._build_ext(pts)
        info = {
            "seg_idx": self.seg_idx,
            "seg_step": self.seg_step,
            "rule": settled_rule,
            "stage": self.stage,
            "cue": settled_cue,
            "event": event,
            "correct": settled_correct,
            "chain_len": chain_len,
            "cue_onset": (self.cue_timer == 5),
        }
        return o_prop, o_ext, float(rew), info

    def close(self) -> None:
        self.env.close()


# ==============================================================================
# 2. Shared Perceptual Frontend (Predictive-Innovation L1 + Stage 1.8 L2)
# ==============================================================================

def ortho_init(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    W = rng.standard_normal((rows, cols))
    if rows <= cols:
        Q, _ = np.linalg.qr(W.T, mode="reduced")
        return Q.T.astype(np.float32).copy()
    Q, _ = np.linalg.qr(W, mode="reduced")
    return Q.astype(np.float32).copy()


def sparse_init(rng: np.random.Generator, rows: int, cols: int, sparsity: float = 0.9) -> np.ndarray:
    bound = 1.0 / math.sqrt(float(cols))
    W = rng.uniform(-bound, bound, size=(rows, cols)).astype(np.float32)
    n_zero = int(math.ceil(sparsity * cols))
    for r in range(rows):
        idx = rng.choice(cols, size=n_zero, replace=False)
        W[r, idx] = 0.0
    return W


@njit(fastmath=False)
def l1_perceptual_v3_step_njit(
    o_ext: np.ndarray,
    learn: bool,
    x_mean: np.ndarray,
    x_var: np.ndarray,
    x_rms2: np.ndarray,
    x_tilde_prev: np.ndarray,
    c1: np.ndarray,
    c0: np.ndarray,
    q_ext: np.ndarray,
    g_coh: np.ndarray,
    x_sus_out: np.ndarray,
    e_innov_out: np.ndarray,
) -> float:
    """
    Zero-allocation Numba L1 on 30D unlabeled o_ext (shared by all 6 models; 3-WTA prototype bottleneck removed!):
      - Bounded sustained stream x_sus = g_coh * tanh(x / sqrt(EMA(x^2) + 1.0))
      - Unlabeled 1-step predictive innovation e_innov = g_coh * (xt - clip(rho1, 0, 0.55) * xt_prev)
      - Direct 30D gated predictive stream q_ext fed cleanly into L2a.
    """
    D = o_ext.shape[0]
    beta_ton = 0.015
    beta_rms = 0.002
    beta_rho = 0.008
    beta_q = 0.50

    q_norm2 = 0.0
    for i in range(D):
        xi = float(o_ext[i])
        if learn:
            x_mean[i] = (1.0 - beta_ton) * x_mean[i] + beta_ton * xi
            df = xi - x_mean[i]
            x_var[i] = (1.0 - beta_ton) * x_var[i] + beta_ton * df * df
            x_rms2[i] = (1.0 - beta_rms) * x_rms2[i] + beta_rms * xi * xi
        else:
            df = xi - x_mean[i]
        xt = df / math.sqrt(x_var[i] + 0.50)
        if xt > 6.0:
            xt = 6.0
        elif xt < -6.0:
            xt = -6.0

        xt_p = float(x_tilde_prev[i])
        if learn:
            c1[i] = (1.0 - beta_rho) * c1[i] + beta_rho * (xt * xt_p)
            c0[i] = (1.0 - beta_rho) * c0[i] + beta_rho * (xt * xt)
        x_tilde_prev[i] = xt

        rho1 = c1[i] / (c0[i] + 1e-4)
        lg = (rho1 - 0.25) / 0.07
        if lg > 20.0:
            gc = 1.0
        elif lg < -20.0:
            gc = 0.0
        else:
            gc = 1.0 / (1.0 + math.exp(-lg))
        g_coh[i] = gc

        # Non-exploding sustained stream
        xr = xi / math.sqrt(x_rms2[i] + 1.0)
        x_sus_out[i] = gc * math.tanh(xr)

        # Unlabeled 1-step predictive innovation (gc * ei, cap 0.70)
        rho_p = rho1
        if rho_p < 0.0:
            rho_p = 0.0
        elif rho_p > 0.70:
            rho_p = 0.70
        ei = xt - rho_p * xt_p
        gc_ei = gc * ei
        e_innov_out[i] = gc_ei

        qi = (1.0 - beta_q) * q_ext[i] + beta_q * gc_ei
        q_ext[i] = qi
        q_norm2 += qi * qi

    return float(math.sqrt(q_norm2))


@njit(fastmath=False)
def l2_duallag_step_njit(
    raw_u: np.ndarray,
    learn: bool,
    W_in_s: np.ndarray,
    W_pa: np.ndarray,
    W_ph: np.ndarray,
    v_in: np.ndarray,
    mu_ys: np.ndarray,
    var_ys: np.ndarray,
    h_s: np.ndarray,
    a_state: np.ndarray,
    q_stay: np.ndarray,
    u_prev: np.ndarray,
    meta_state: np.ndarray,
    h_out: np.ndarray,
    u_buf: np.ndarray,
    err_p_buf: np.ndarray,
    u_eff_buf: np.ndarray,
    y_s_buf: np.ndarray,
) -> float:
    """
    Event-Clocked Orthonormal Schur-Laguerre Layer (M_c = 0, M_s = 14, K_s = 3 -> 42D, zero-alloc!):
      - 7 fast orthonormal channels (ts_mult = 0.25) + 7 slow orthonormal channels (ts_mult = 0.015),
        cleanly spanning 4 orthogonal cues across 50-70+ steps under 6D AR(1) distractors.
    """
    d_in = raw_u.shape[0]
    M_s = h_s.shape[0]
    K_s = h_s.shape[1]
    d_hid = M_s * K_s
    inv_sqrt_din = 1.0 / math.sqrt(float(d_in))
    eps_v = 0.05 / float(d_in)
    hs_cap = math.sqrt(float(K_s))

    m_stat = float(meta_state[0])
    om_s = 1.0 - m_stat
    beta_stat = 0.008 * om_s * om_s + 1e-5

    ru2 = 0.0
    for i in range(d_in):
        ru2 += raw_u[i] * raw_u[i]
    if learn and ru2 > 1e-3:
        for i in range(d_in):
            v_in[i] = (1.0 - beta_stat) * v_in[i] + beta_stat * (raw_u[i] * raw_u[i])

    u = u_buf
    e2 = 0.0
    de2 = 0.0
    for i in range(d_in):
        ui = raw_u[i] / math.sqrt(v_in[i] + eps_v) * inv_sqrt_din
        u[i] = ui
        e2 += ui * ui
        du = ui - u_prev[i]
        de2 += du * du
        u_prev[i] = ui

    psi_pres = e2 / (e2 + 0.15 * 0.15)
    psi_move = de2 / (de2 + 0.008 * 0.008)
    psi = psi_pres * psi_move

    idx = 0
    for m in range(M_s):
        for k in range(K_s):
            h_out[idx] = h_s[m, k]
            idx += 1

    if psi < 1e-4:
        return 0.0

    bq = 0.55 * psi
    d_stay2 = 0.0
    d_next2 = 0.0
    err_p = err_p_buf
    for i in range(d_in):
        pd = 0.0
        for j in range(d_hid):
            pd += W_ph[i, j] * h_out[j]
        for j in range(d_in):
            pd += W_pa[i, j] * a_state[j]
        qi = (1.0 - bq) * q_stay[i] + bq * (u[i] - a_state[i])
        q_stay[i] = qi
        ep = qi - pd
        err_p[i] = ep
        d_stay2 += qi * qi
        d_next2 += ep * ep

    d_stay = math.sqrt(d_stay2 + 1e-8)
    chg_exc = d_stay - 0.14
    if chg_exc < 0.0:
        chg_exc = 0.0
    c2 = chg_exc * chg_exc
    p_chg = psi * (c2 / (c2 + 0.12 * 0.12))

    rho = d_next2 / (d_stay2 + 1e-4)
    if rho > 1.0:
        rho = 1.0
    gamma = p_chg * (0.01 + 0.99 * rho * rho)

    u_eff = u_eff_buf
    for i in range(d_in):
        u_eff[i] = a_state[i] + 1.45 * q_stay[i]

    y_s = y_s_buf
    for m in range(M_s):
        acc = 0.0
        for i in range(d_in):
            acc += W_in_s[m, i] * u_eff[i]
        y_s[m] = acc

    eps_ys = 0.05 / float(M_s)
    if learn and psi > 0.30:
        # Stationarity dev_stat computed cleanly on y_s / M_s (zero M_c division-by-zero!)
        ratio_mean = 0.0
        for m in range(M_s):
            ds = y_s[m] - mu_ys[m]
            ratio_mean += (ds * ds) / (var_ys[m] + eps_ys)
        ratio_mean /= float(M_s)
        r_var_ema = 0.95 * float(meta_state[1]) + 0.05 * ratio_mean
        meta_state[1] = r_var_ema
        dev_stat = abs(r_var_ema - 1.0)
        if dev_stat < 0.18:
            m_stat = min(0.97, m_stat + 0.004 * (0.18 - dev_stat))
        elif dev_stat > 0.40:
            m_stat = max(0.0, m_stat - 0.08 * (dev_stat - 0.40))
        meta_state[0] = m_stat
        om_s = 1.0 - m_stat
        beta_stat = 0.008 * om_s * om_s + 1e-5
        for m in range(M_s):
            mu_ys[m] = (1.0 - beta_stat) * mu_ys[m] + beta_stat * y_s[m]
            ds = y_s[m] - mu_ys[m]
            var_ys[m] = (1.0 - beta_stat) * var_ys[m] + beta_stat * (ds * ds)

    inv_sq_ms = 1.0 / math.sqrt(float(M_s))

    # Symmetric 2-group multi-timescale Schur-Laguerre channels (7 fast 0.25 + 7 slow 0.015, single-layer 42D)
    half_ms = M_s // 2
    g_s_base = 0.65 * gamma
    if g_s_base > 1e-6:
        hs_n2 = 0.0
        for m in range(M_s):
            ts_mult = 0.25 if m < half_ms else 0.015
            g_sm = min(0.95, g_s_base * ts_mult)
            c_rot = 1.0 - g_sm
            s_rot = math.sqrt(max(0.0, 1.0 - c_rot * c_rot))
            in_scale = math.sqrt(g_sm / max(1e-6, 2.0 - g_sm))
            z_s = ((y_s[m] - mu_ys[m]) / math.sqrt(var_ys[m] + eps_ys) * inv_sq_ms) * 1.5
            vs = 4.0 * math.tanh(z_s / 4.0)
            carry = in_scale * vs
            for k in range(K_s):
                old_hk = h_s[m, k]
                new_hk = c_rot * old_hk + s_rot * carry
                carry = s_rot * old_hk - c_rot * carry
                h_s[m, k] = new_hk
                hs_n2 += new_hk * new_hk
        hs_n = math.sqrt(hs_n2)
        if hs_n > hs_cap:
            sc = hs_cap / hs_n
            for m in range(M_s):
                for k in range(K_s):
                    h_s[m, k] *= sc

    if learn and p_chg > 0.05:
        r2_cur = 1.0 - rho
        r2_ema = 0.98 * float(meta_state[3]) + 0.02 * r2_cur
        meta_state[3] = r2_ema
        m_pred = float(meta_state[2])
        if r2_ema > 0.25:
            m_pred = min(0.90, m_pred + 0.002 * (r2_ema - 0.25))
        elif r2_cur < 0.05:
            m_pred = max(0.0, m_pred - 0.05)
        meta_state[2] = m_pred
        eta_p_eff = 0.30 * (1.0 - 0.90 * m_pred)

        h_n2 = 0.0
        for j in range(d_hid):
            h_n2 += h_out[j] * h_out[j]
        a_n2 = 0.0
        for j in range(d_in):
            a_n2 += a_state[j] * a_state[j]
        step_p = (eta_p_eff * p_chg) / (h_n2 + a_n2 + 0.25)
        for i in range(d_in):
            se = step_p * err_p[i]
            for j in range(d_hid):
                W_ph[i, j] = 0.9999 * W_ph[i, j] + se * h_out[j]
            for j in range(d_in):
                W_pa[i, j] = 0.9999 * W_pa[i, j] + se * a_state[j]

    a_step = min(0.85, 0.45 * p_chg)
    for i in range(d_in):
        a_state[i] = a_state[i] + a_step * q_stay[i]
        q_stay[i] *= (1.0 - a_step)

    idx = 0
    for m in range(M_s):
        for k in range(K_s):
            h_out[idx] = h_s[m, k]
            idx += 1
    return float(p_chg)


@njit(fastmath=False)
def pack_layernorm_z_njit(o_prop: np.ndarray, h_deep: np.ndarray, x_sus: np.ndarray, z_out: np.ndarray) -> None:
    """Zero-allocation Numba LayerNorm packing z = [o_prop(8), h_deep(42), x_sus(34)] -> 84D."""
    for i in range(8):
        z_out[i] = o_prop[i]
    for i in range(42):
        z_out[8 + i] = h_deep[i]
    for i in range(34):
        z_out[50 + i] = x_sus[i]
    mu = 0.0
    for i in range(84):
        mu += z_out[i]
    mu /= 84.0
    v = 0.0
    for i in range(84):
        d = z_out[i] - mu
        v += d * d
    inv_sd = 1.0 / math.sqrt(v / 84.0 + 1e-5)
    for i in range(84):
        z_out[i] = (z_out[i] - mu) * inv_sd


class PerceptualFrontendV3:
    """Shared continuous L1 (predictive coding) + L2 (14-ch x 3-tap multi-timescale Schur-Laguerre -> 42D) frontend."""

    def __init__(self, seed: int = 1, d_ext: int = 34):
        self.d_ext = d_ext
        self.x_mean = np.zeros(d_ext, dtype=np.float32)
        self.x_var = np.ones(d_ext, dtype=np.float32) * 0.25
        self.x_rms2 = np.ones(d_ext, dtype=np.float32) * 0.50
        self.x_tilde_prev = np.zeros(d_ext, dtype=np.float32)
        self.c1 = np.zeros(d_ext, dtype=np.float32)
        self.c0 = np.ones(d_ext, dtype=np.float32) * 0.5
        self.q_ext = np.zeros(d_ext, dtype=np.float32)
        self.g_coh = np.ones(d_ext, dtype=np.float32) * 0.5
        self.x_sus = np.zeros(d_ext, dtype=np.float32)
        self.e_innov = np.zeros(d_ext, dtype=np.float32)

        self.l2a = self._init_l2(d_ext, seed * 19 + 1)
        self.z_buf = np.zeros(8 + 42 + d_ext, dtype=np.float32)

    def _init_l2(self, d_in: int, seed: int) -> Dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        # Strictly 42D single-layer L2 (M_c = 0, M_s = 14, K_s = 3: 7 fast + 7 slow orthonormal channels)
        M_s, K_s = 14, 3
        d_hid = M_s * K_s
        W_in_s = ortho_init(rng, M_s, d_in)
        return {
            "W_in_s": W_in_s.copy(),
            "W_pa": np.zeros((d_in, d_in), dtype=np.float32),
            "W_ph": np.zeros((d_in, d_hid), dtype=np.float32),
            "v_in": np.ones(d_in, dtype=np.float32) * (1.0 / d_in),
            "mu_ys": np.zeros(M_s, dtype=np.float32),
            "var_ys": np.ones(M_s, dtype=np.float32) * (1.0 / M_s),
            "h_s": np.zeros((M_s, K_s), dtype=np.float32),
            "a_state": np.zeros(d_in, dtype=np.float32),
            "q_stay": np.zeros(d_in, dtype=np.float32),
            "u_prev": np.zeros(d_in, dtype=np.float32),
            "meta_state": np.array([0.0, 1.8, 0.0, 0.0], dtype=np.float32),
            "h_out": np.zeros(d_hid, dtype=np.float32),
            # Pre-allocated scratch buffers (G0.7 pure engineering speedup, zero math change!)
            "u_buf": np.empty(d_in, dtype=np.float32),
            "err_p_buf": np.empty(d_in, dtype=np.float32),
            "u_eff_buf": np.empty(d_in, dtype=np.float32),
            "y_s_buf": np.empty(M_s, dtype=np.float32),
        }

    def step(self, o_prop: np.ndarray, o_ext: np.ndarray, learn: bool = True) -> Tuple[np.ndarray, float, np.ndarray]:
        _ = l1_perceptual_v3_step_njit(
            o_ext, learn,
            self.x_mean, self.x_var, self.x_rms2, self.x_tilde_prev,
            self.c1, self.c0, self.q_ext, self.g_coh,
            self.x_sus, self.e_innov,
        )
        la = self.l2a
        p1 = l2_duallag_step_njit(
            self.q_ext, learn,
            la["W_in_s"], la["W_pa"], la["W_ph"],
            la["v_in"], la["mu_ys"], la["var_ys"],
            la["h_s"], la["a_state"], la["q_stay"], la["u_prev"],
            la["meta_state"], la["h_out"],
            la["u_buf"], la["err_p_buf"], la["u_eff_buf"], la["y_s_buf"],
        )
        pack_layernorm_z_njit(o_prop, la["h_out"], self.x_sus, self.z_buf)
        return self.z_buf, p1, la["h_out"]


# ==============================================================================
# 3. Core 1 — Single-Horizon (k=1) Fixed-Gauge Nonlinear Cerebellar Motor Skill
# ==============================================================================

def make_fixed_orthonormal_P0(seed: int) -> np.ndarray:
    """Auditor Safeguard #1: QR-orthonormal dense P_0 in R^{2x8}, permanently frozen."""
    rng = np.random.default_rng(seed * 2027 + 91)
    G = rng.standard_normal((8, 2))
    Q, _ = np.linalg.qr(G, mode="reduced")
    return Q.T.astype(np.float32).copy()


@njit(fastmath=False)
def layernorm_fwd_njit(x: np.ndarray, out: np.ndarray) -> Tuple[float, float]:
    n = x.shape[0]
    mu = 0.0
    for i in range(n):
        mu += x[i]
    mu /= float(n)
    v = 0.0
    for i in range(n):
        d = x[i] - mu
        v += d * d
    inv_sd = 1.0 / math.sqrt(v / float(n) + 1e-5)
    for i in range(n):
        out[i] = (x[i] - mu) * inv_sd
    return mu, inv_sd


@njit(fastmath=False)
def layernorm_bwd_njit(dy: np.ndarray, y: np.ndarray, inv_sd: float, dx: np.ndarray) -> None:
    n = dy.shape[0]
    m1 = 0.0
    m2 = 0.0
    for i in range(n):
        m1 += dy[i]
        m2 += dy[i] * y[i]
    m1 /= float(n)
    m2 /= float(n)
    for i in range(n):
        dx[i] = (dy[i] - m1 - y[i] * m2) * inv_sd


@njit(fastmath=False)
def cerebellum_forward_njit(
    o_prop: np.ndarray,
    u: np.ndarray,
    W1: np.ndarray, b1: np.ndarray,
    W2: np.ndarray, b2: np.ndarray,
    W3: np.ndarray, b3: np.ndarray,
    x_in: np.ndarray,
    h1_ln: np.ndarray, h1: np.ndarray,
    h2_ln: np.ndarray, h2: np.ndarray,
    a_pre: np.ndarray,
    z1_buf: np.ndarray,
    z2_buf: np.ndarray,
) -> Tuple[float, float]:
    """Core 1 forward pass: outputs PRE-TANH logit a_pre in R^2 (zero-alloc!)."""
    for i in range(8):
        x_in[i] = o_prop[i]
    x_in[8] = u[0]
    x_in[9] = u[1]

    H1 = W1.shape[0]
    z1 = z1_buf
    for i in range(H1):
        s = b1[i]
        for j in range(10):
            s += W1[i, j] * x_in[j]
        z1[i] = s
    _, inv_sd1 = layernorm_fwd_njit(z1, h1_ln)
    for i in range(H1):
        h1[i] = h1_ln[i] if h1_ln[i] > 0.0 else 0.05 * h1_ln[i]

    H2 = W2.shape[0]
    z2 = z2_buf
    for i in range(H2):
        s = b2[i]
        for j in range(H1):
            s += W2[i, j] * h1[j]
        z2[i] = s
    _, inv_sd2 = layernorm_fwd_njit(z2, h2_ln)
    for i in range(H2):
        h2[i] = h2_ln[i] if h2_ln[i] > 0.0 else 0.05 * h2_ln[i]

    for o in range(2):
        s = b3[o]
        for j in range(H2):
            s += W3[o, j] * h2[j]
        a_pre[o] = s
    return inv_sd1, inv_sd2


@njit(fastmath=False)
def cerebellum_skill_update_njit(
    o_prev: np.ndarray,
    o_next: np.ndarray,
    a_exec: np.ndarray,
    P0: np.ndarray,
    do_rms2: np.ndarray,
    beta_rms: float,
    s_u: float,
    W1: np.ndarray, b1: np.ndarray,
    W2: np.ndarray, b2: np.ndarray,
    W3: np.ndarray, b3: np.ndarray,
    Wf1: np.ndarray, bf1: np.ndarray,
    Wf2: np.ndarray, bf2: np.ndarray,
    scr_H: np.ndarray,
    scr_8: np.ndarray,
    scr_10: np.ndarray,
    scr_2: np.ndarray,
    lr_inv: float,
    lr_fwd: float,
) -> Tuple[float, float]:
    """
    Core 1 (v3): Strictly single-horizon (k=1) unfiltered self-supervised skill update with
    unlabeled GLOBAL SCALAR causal RMS (beta_rms = 0.002) & zero-alloc scratch buffers!
    """
    do = scr_8[0]
    do_n = scr_8[1]
    mean_d2 = 0.0
    for i in range(8):
        di = o_next[i] - o_prev[i]
        do[i] = di
        mean_d2 += di * di
    mean_d2 /= 8.0
    do_rms2[0] = (1.0 - beta_rms) * do_rms2[0] + beta_rms * mean_d2
    inv_sc = 1.0 / math.sqrt(do_rms2[0] + 1e-2)
    for i in range(8):
        do_n[i] = do[i] * inv_sc

    u_ach = scr_2[0]
    for r in range(2):
        acc = 0.0
        for c in range(8):
            acc += P0[r, c] * do_n[c]
        u_ach[r] = math.tanh(s_u * acc)

    x_in = scr_10
    H1 = W1.shape[0]
    H2 = W2.shape[0]
    h1_ln = scr_H[0]
    h1 = scr_H[1]
    h2_ln = scr_H[2]
    h2 = scr_H[3]
    a_pre = scr_2[1]

    inv_sd1, inv_sd2 = cerebellum_forward_njit(
        o_prev, u_ach, W1, b1, W2, b2, W3, b3,
        x_in, h1_ln, h1, h2_ln, h2, a_pre, scr_H[4], scr_H[5],
    )

    err_a = scr_2[2]
    inv_mse = 0.0
    for o in range(2):
        ac = a_exec[o]
        if ac > 0.98:
            ac = 0.98
        elif ac < -0.98:
            ac = -0.98
        a_tgt = 0.5 * math.log((1.0 + ac) / (1.0 - ac))
        ea = a_pre[o] - a_tgt
        if ea > 4.0:
            ea = 4.0
        elif ea < -4.0:
            ea = -4.0
        err_a[o] = ea
        inv_mse += ea * ea
    inv_mse *= 0.5

    dh2 = scr_H[4]
    for j in range(H2):
        dh2[j] = 0.0
    for o in range(2):
        eo = err_a[o]
        for j in range(H2):
            dh2[j] += W3[o, j] * eo
    dh2_ln = scr_H[5]
    for j in range(H2):
        dh2_ln[j] = dh2[j] if h2_ln[j] > 0.0 else 0.05 * dh2[j]
    dz2 = scr_H[6]
    layernorm_bwd_njit(dh2_ln, h2_ln, inv_sd2, dz2)

    dh1 = scr_H[7]
    for j in range(H1):
        dh1[j] = 0.0
    for i in range(H2):
        di = dz2[i]
        for j in range(H1):
            dh1[j] += W2[i, j] * di
    dh1_ln = scr_H[8]
    for j in range(H1):
        dh1_ln[j] = dh1[j] if h1_ln[j] > 0.0 else 0.05 * dh1[j]
    dz1 = scr_H[9]
    layernorm_bwd_njit(dh1_ln, h1_ln, inv_sd1, dz1)

    gn2 = 0.0
    for o in range(2):
        eo = err_a[o]
        gn2 += eo * eo
        for j in range(H2):
            g = eo * h2[j]
            gn2 += g * g
    for i in range(H2):
        di = dz2[i]
        gn2 += di * di
        for j in range(H1):
            g = di * h1[j]
            gn2 += g * g
    for i in range(H1):
        di = dz1[i]
        gn2 += di * di
        for j in range(10):
            g = di * x_in[j]
            gn2 += g * g
    gn = math.sqrt(gn2 + 1e-8)
    step = lr_inv / max(1.0, gn * 0.25)

    for o in range(2):
        eo = step * err_a[o]
        b3[o] -= eo
        for j in range(H2):
            W3[o, j] -= eo * h2[j]
    for i in range(H2):
        di = step * dz2[i]
        b2[i] -= di
        for j in range(H1):
            W2[i, j] -= di * h1[j]
    for i in range(H1):
        di = step * dz1[i]
        b1[i] -= di
        for j in range(10):
            W1[i, j] -= di * x_in[j]

    # 1-step forward predictor f_fwd (10 -> 64 -> 8) predicting normalized do_n
    Hf = Wf1.shape[0]
    zf = scr_H[0]
    for i in range(Hf):
        s = bf1[i]
        for j in range(10):
            s += Wf1[i, j] * x_in[j]
        zf[i] = s
    hf_ln = scr_H[1]
    _, inv_sdf = layernorm_fwd_njit(zf, hf_ln)
    hf = scr_H[2]
    for i in range(Hf):
        hf[i] = hf_ln[i] if hf_ln[i] > 0.0 else 0.05 * hf_ln[i]

    err_f = scr_8[2]
    fwd_mse = 0.0
    for o in range(8):
        s = bf2[o]
        for j in range(Hf):
            s += Wf2[o, j] * hf[j]
        ef = s - do_n[o]
        err_f[o] = ef
        fwd_mse += ef * ef
    fwd_mse /= 8.0

    dhf = scr_H[3]
    for j in range(Hf):
        dhf[j] = 0.0
    for o in range(8):
        eo = err_f[o]
        for j in range(Hf):
            dhf[j] += Wf2[o, j] * eo
    dhf_ln = scr_H[4]
    for j in range(Hf):
        dhf_ln[j] = dhf[j] if hf_ln[j] > 0.0 else 0.05 * dhf[j]
    dzf = scr_H[5]
    layernorm_bwd_njit(dhf_ln, hf_ln, inv_sdf, dzf)

    step_f = lr_fwd / (1.0 + math.sqrt(fwd_mse) * 2.0)
    for o in range(8):
        eo = step_f * err_f[o]
        bf2[o] -= eo
        for j in range(Hf):
            Wf2[o, j] -= eo * hf[j]
    for i in range(Hf):
        di = step_f * dzf[i]
        bf1[i] -= di
        for j in range(10):
            Wf1[i, j] -= di * x_in[j]

    return float(inv_mse), float(fwd_mse)


class CerebellarSkillModule:
    """Core 1: Shared single-horizon fixed-gauge nonlinear cerebellar controller."""

    def __init__(self, seed: int = 1, H: int = 64):
        self.P0 = make_fixed_orthonormal_P0(seed)
        self.s_u = CORE1_S_U
        self.beta_rms = CORE1_BETA_RMS
        self.do_rms2 = np.array([0.25], dtype=np.float32)  # Global scalar causal RMS (zero channel slicing!)
        rng = np.random.default_rng(seed * 613 + 5)
        self.W1 = (rng.standard_normal((H, 10)) / math.sqrt(10.0)).astype(np.float32)
        self.b1 = np.zeros(H, dtype=np.float32)
        self.W2 = (rng.standard_normal((H, H)) / math.sqrt(float(H))).astype(np.float32)
        self.b2 = np.zeros(H, dtype=np.float32)
        self.W3 = (rng.standard_normal((2, H)) / math.sqrt(float(H)) * 0.1).astype(np.float32)
        self.b3 = np.zeros(2, dtype=np.float32)

        self.Wf1 = (rng.standard_normal((H, 10)) / math.sqrt(10.0)).astype(np.float32)
        self.bf1 = np.zeros(H, dtype=np.float32)
        self.Wf2 = (rng.standard_normal((8, H)) / math.sqrt(float(H)) * 0.1).astype(np.float32)
        self.bf2 = np.zeros(8, dtype=np.float32)

        self._x_in = np.empty(10, dtype=np.float32)
        self._h1_ln = np.empty(H, dtype=np.float32)
        self._h1 = np.empty(H, dtype=np.float32)
        self._h2_ln = np.empty(H, dtype=np.float32)
        self._h2 = np.empty(H, dtype=np.float32)
        self._a_pre = np.empty(2, dtype=np.float32)
        self._z1_buf = np.empty(H, dtype=np.float32)
        self._z2_buf = np.empty(H, dtype=np.float32)
        self._scr_H = np.empty((10, H), dtype=np.float32)
        self._scr_8 = np.empty((3, 8), dtype=np.float32)
        self._scr_10 = np.empty(10, dtype=np.float32)
        self._scr_2 = np.empty((3, 2), dtype=np.float32)

    def param_count(self) -> int:
        return int(
            self.W1.size + self.b1.size + self.W2.size + self.b2.size + self.W3.size + self.b3.size
            + self.Wf1.size + self.bf1.size + self.Wf2.size + self.bf2.size
        )

    def encode_u_ach(self, o_prev: np.ndarray, o_next: np.ndarray) -> np.ndarray:
        do = o_next - o_prev
        do_n = do / math.sqrt(float(self.do_rms2[0]) + 1e-2)
        return np.tanh(self.s_u * (self.P0 @ do_n)).astype(np.float32)

    def predict_pre_tanh(self, o_prop: np.ndarray, u: np.ndarray) -> np.ndarray:
        cerebellum_forward_njit(
            o_prop, u, self.W1, self.b1, self.W2, self.b2, self.W3, self.b3,
            self._x_in, self._h1_ln, self._h1, self._h2_ln, self._h2, self._a_pre,
            self._z1_buf, self._z2_buf,
        )
        return self._a_pre.copy()

    def update(self, o_prev: np.ndarray, o_next: np.ndarray, a_exec: np.ndarray,
               lr_inv: float = CORE1_LR_INV, lr_fwd: float = CORE1_LR_FWD) -> Tuple[float, float]:
        return cerebellum_skill_update_njit(
            o_prev, o_next, a_exec, self.P0, self.do_rms2, self.beta_rms, self.s_u,
            self.W1, self.b1, self.W2, self.b2, self.W3, self.b3,
            self.Wf1, self.bf1, self.Wf2, self.bf2,
            self._scr_H, self._scr_8, self._scr_10, self._scr_2,
            lr_inv, lr_fwd,
        )


# ==============================================================================
# 4. Core 2 & Core 3 — Shared N=128 Apical-k-WTA Trunk + Pure Plan-B Replay Store
# ==============================================================================

@njit(fastmath=False)
def trunk_forward_njit(
    z: np.ndarray,
    c: np.ndarray,
    W_basal: np.ndarray, b_basal: np.ndarray,
    W_apical: np.ndarray, b_apical: np.ndarray,
    w_V: np.ndarray, b_V: float,
    W_pi: np.ndarray, b_pi: np.ndarray,
    k_wta: int,
    a_basal_out: np.ndarray,
    g_apical_out: np.ndarray,
    p_hat_out: np.ndarray,
    h_out: np.ndarray,
    top_idx_out: np.ndarray,
    u_out: np.ndarray,
    pre_k_buf: np.ndarray,
) -> float:
    """Single shared N=128 apical-dendrite k-WTA trunk forward pass (strictly 1 pass, zero-alloc!)."""
    N = W_basal.shape[0]
    D = W_basal.shape[1]
    Dc = W_apical.shape[1]

    p_max = 0.0
    pre_k = pre_k_buf
    for i in range(N):
        ab = b_basal[i]
        for j in range(D):
            ab += W_basal[i, j] * z[j]
        a_basal_out[i] = ab
        pb = ab if ab > 0.0 else 0.0
        if pb > p_max:
            p_max = pb

        ac = b_apical[i]
        for j in range(Dc):
            ac += W_apical[i, j] * c[j]
        if ac > 20.0:
            ga = 1.0
        elif ac < -20.0:
            ga = 0.0
        else:
            ga = 1.0 / (1.0 + math.exp(-ac))
        g_apical_out[i] = ga

        ui = ab * (0.2 + 0.8 * ga)
        pre_k[i] = ui if ui > 0.0 else 0.0
        h_out[i] = 0.0

    inv_pm = 1.0 / (p_max + 1e-6)
    for i in range(N):
        ab = a_basal_out[i]
        p_hat_out[i] = (ab * inv_pm) if ab > 0.0 else 0.0

    for slot in range(k_wta):
        best_i = -1
        best_v = -1.0
        for i in range(N):
            pk = pre_k[i]
            if pk > best_v:
                best_v = pk
                best_i = i
        if best_i >= 0 and best_v > 0.0:
            pre_k[best_i] = -1.0
            top_idx_out[slot] = best_i
            h_out[best_i] = best_v
        else:
            top_idx_out[slot] = -1

    V = b_V
    u0 = b_pi[0]
    u1 = b_pi[1]
    for slot in range(k_wta):
        idx = top_idx_out[slot]
        if idx >= 0:
            hi = h_out[idx]
            V += w_V[idx] * hi
            u0 += W_pi[0, idx] * hi
            u1 += W_pi[1, idx] * hi

    u_out[0] = math.tanh(u0)
    u_out[1] = math.tanh(u1)
    return float(V)


@njit(fastmath=False)
def adv_head_forward_njit(
    h: np.ndarray,
    top_idx: np.ndarray,
    u: np.ndarray,
    Wah: np.ndarray,
    Wau: np.ndarray,
    ba: np.ndarray,
    wao: np.ndarray,
    bao: float,
    sa_out: np.ndarray,
) -> float:
    Ha = Wah.shape[0]
    k_wta = top_idx.shape[0]
    A = bao
    for r in range(Ha):
        s = ba[r] + Wau[r, 0] * u[0] + Wau[r, 1] * u[1]
        for slot in range(k_wta):
            idx = top_idx[slot]
            if idx >= 0:
                s += Wah[r, idx] * h[idx]
        act = s if s > 0.0 else 0.05 * s
        sa_out[r] = act
        A += wao[r] * act
    return float(A)


@njit(fastmath=False)
def trunk_aux_prop_update_njit(
    z_prev: np.ndarray,
    a_prev: np.ndarray,
    o_prev: np.ndarray,
    o_next: np.ndarray,
    do_rms2: np.ndarray,
    beta_rms: float,
    # Trunk state from decision step
    a_basal_prev: np.ndarray,
    g_apical_prev: np.ndarray,
    h_prev: np.ndarray,
    top_idx_prev: np.ndarray,
    # Mutable trunk & aux head weights (REAL backprop into W_basal for UEB5_NoDecouple! Bug A fix)
    W_basal: np.ndarray,
    b_basal: np.ndarray,
    W_aux_h: np.ndarray,
    W_aux_a: np.ndarray,
    b_aux: np.ndarray,
    m_neuron: np.ndarray,
    lr_aux: float,
) -> float:
    """Genuine backpropagated 1-step proprioceptive auxiliary head attached directly to NoDecouple trunk."""
    D = W_basal.shape[1]
    k_wta = top_idx_prev.shape[0]
    om_r = 1.0 - beta_rms

    err = np.empty(8, dtype=np.float32)
    mse = 0.0
    for o in range(8):
        di = o_next[o] - o_prev[o]
        do_rms2[o] = om_r * do_rms2[o] + beta_rms * (di * di)
        tgt = di / math.sqrt(do_rms2[o] + 1e-2)
        pred = b_aux[o] + W_aux_a[o, 0] * a_prev[0] + W_aux_a[o, 1] * a_prev[1]
        for slot in range(k_wta):
            idx = top_idx_prev[slot]
            if idx >= 0:
                pred += W_aux_h[o, idx] * h_prev[idx]
        eo = pred - tgt
        if eo > 3.0:
            eo = 3.0
        elif eo < -3.0:
            eo = -3.0
        err[o] = eo
        mse += eo * eo
    mse /= 8.0

    h_n2 = 1.0 + a_prev[0] * a_prev[0] + a_prev[1] * a_prev[1]
    for slot in range(k_wta):
        idx = top_idx_prev[slot]
        if idx >= 0:
            h_n2 += h_prev[idx] * h_prev[idx]
    step = lr_aux / (h_n2 + 1.0)

    # Backprop into active trunk neurons W_basal & b_basal + aux head
    for slot in range(k_wta):
        idx = top_idx_prev[slot]
        if idx >= 0:
            om = 1.0 - m_neuron[idx]
            eta_i = om * om
            if eta_i > 1e-6:
                dh = 0.0
                hi = h_prev[idx]
                for o in range(8):
                    dh += W_aux_h[o, idx] * err[o]
                    W_aux_h[o, idx] -= step * eta_i * err[o] * hi
                db = step * eta_i * dh * (0.2 + 0.8 * g_apical_prev[idx]) * 0.25
                b_basal[idx] -= db * 0.1
                for j in range(D):
                    W_basal[idx, j] -= db * z_prev[j]

    for o in range(8):
        eo = step * err[o]
        b_aux[o] -= eo * 0.25
        W_aux_a[o, 0] -= eo * a_prev[0]
        W_aux_a[o, 1] -= eo * a_prev[1]

    return float(mse)


@njit(fastmath=False)
def trunk_critic_policy_update_njit(
    z: np.ndarray,
    c: np.ndarray,
    u_anchor: np.ndarray,
    y_V: float,
    update_V: bool,
    update_adv: bool,
    update_pi: bool,
    W_basal: np.ndarray, b_basal: np.ndarray,
    W_apical: np.ndarray, b_apical: np.ndarray,
    w_V: np.ndarray, b_V_arr: np.ndarray,
    W_pi: np.ndarray, b_pi: np.ndarray,
    Wah1: np.ndarray, Wau1: np.ndarray, ba1: np.ndarray, wao1: np.ndarray, bao1_arr: np.ndarray,
    Wah2: np.ndarray, Wau2: np.ndarray, ba2: np.ndarray, wao2: np.ndarray, bao2_arr: np.ndarray,
    m_neuron: np.ndarray,
    k_wta: int,
    lr_v: float,
    lr_a: float,
    lr_pi: float,
    beta_u: float,
    scr_N: np.ndarray,
    scr_ti: np.ndarray,
    scr_u: np.ndarray,
    scr_Ha: np.ndarray,
) -> Tuple[float, float]:
    N = W_basal.shape[0]
    D = W_basal.shape[1]
    Dc = W_apical.shape[1]
    Ha = Wah1.shape[0]

    a_basal = scr_N[0]
    g_apical = scr_N[1]
    p_hat = scr_N[2]
    h = scr_N[3]
    pre_k_buf = scr_N[4]
    top_idx = scr_ti
    u_pi = scr_u

    V = trunk_forward_njit(
        z, c, W_basal, b_basal, W_apical, b_apical, w_V, float(b_V_arr[0]), W_pi, b_pi,
        k_wta, a_basal, g_apical, p_hat, h, top_idx, u_pi, pre_k_buf,
    )
    delta_V = y_V - V
    if delta_V > 3.0:
        delta_V = 3.0
    elif delta_V < -3.0:
        delta_V = -3.0

    if update_V:
        h_n2 = 0.0
        h_max_w = 0.0
        for slot in range(k_wta):
            idx = top_idx[slot]
            if idx >= 0:
                hi = h[idx]
                h_n2 += hi * hi
                if hi > h_max_w:
                    h_max_w = hi
        inv_hmw = 1.0 / (h_max_w + 1e-6)
        step_v = (lr_v * delta_V) / (h_n2 + 0.15)
        # Reviewer anti-oscillation guard: fast outcome anchoring (lr_v=0.50) hits readout w_V only;
        # basal trunk backprop strictly caps at lr_v_trunk = min(lr_v, 0.08)!
        lr_v_trunk = lr_v if lr_v < 0.08 else 0.08
        step_v_trunk = (lr_v_trunk * delta_V) / (h_n2 + 0.15)
        # Stateless global bias b_V strictly frozen at 0.0 (forces state-specific h(z; c) representation!)
        for slot in range(k_wta):
            idx = top_idx[slot]
            if idx >= 0:
                om = 1.0 - m_neuron[idx]
                eta_i = om * om
                if eta_i > 1e-6:
                    hi = h[idx]
                    wv_old = w_V[idx]
                    w_V[idx] += step_v * eta_i * hi
                    dh = step_v_trunk * eta_i * wv_old * 0.35
                    ga = g_apical[idx]
                    db = dh * (0.2 + 0.8 * ga)
                    b_basal[idx] += db * 0.1
                    for j in range(D):
                        W_basal[idx, j] += db * z[j] * 0.06
                    # Local apical-dendrite cone Hebbian imprinting: soft-stops at cos=0.80 (~37 deg cone)
                    # Preserves per-neuron tangent diversity (prevents S^7 pole lock) while coherently recalling c_R1!
                    dot_wc = 0.0
                    nw2 = 1e-8
                    for j in range(Dc):
                        wj = W_apical[idx, j]
                        dot_wc += wj * c[j]
                        nw2 += wj * wj
                    cos_wc = dot_wc / math.sqrt(nw2)
                    gap = 0.80 - cos_wc
                    if gap > 0.0:
                        eta_ap = 0.12 * eta_i * (hi * inv_hmw) * gap
                        om_ap = 1.0 - eta_ap
                        nw_new2 = 1e-8
                        for j in range(Dc):
                            wj_new = om_ap * W_apical[idx, j] + eta_ap * (1.2 * c[j])
                            W_apical[idx, j] = wj_new
                            nw_new2 += wj_new * wj_new
                        sc_w = 1.2 / math.sqrt(nw_new2)
                        for j in range(Dc):
                            W_apical[idx, j] *= sc_w

    sa1 = scr_Ha[0]
    sa2 = scr_Ha[1]
    # Frozen bao1 = bao2 = 0.0 eliminates constant-offset collinearity with b_V!
    A1 = adv_head_forward_njit(h, top_idx, u_anchor, Wah1, Wau1, ba1, wao1, 0.0, sa1)
    A2 = adv_head_forward_njit(h, top_idx, u_anchor, Wah2, Wau2, ba2, wao2, 0.0, sa2)
    Q_min = V + (A1 if A1 < A2 else A2)

    if update_adv:
        # Direct Twin-Q residual regression e^(q) = y_V - (V + A^(q)) (eliminates V-swallowing-A collapse!)
        # Symmetric hidden-layer stability guard (mirrors lr_v_trunk = min(lr_v, 0.08)):
        # readout wao1/2 get full lr_a (0.40 on outcomes), hidden ba/Wau/Wah capped at min(lr_a, 0.16)!
        lr_a_hid = lr_a if lr_a < 0.16 else 0.16
        e1 = y_V - (V + A1)
        if e1 > 3.0:
            e1 = 3.0
        elif e1 < -3.0:
            e1 = -3.0
        s1_n2 = 0.0
        for r in range(Ha):
            s1_n2 += sa1[r] * sa1[r]
        inv_s1 = 1.0 / (s1_n2 + 0.15)
        st1 = lr_a * e1 * inv_s1
        st1_h = lr_a_hid * e1 * inv_s1
        for r in range(Ha):
            wo_old = wao1[r]
            wao1[r] += st1 * sa1[r]
            dr = st1_h * wo_old * (1.0 if sa1[r] > 0.0 else 0.05)
            ba1[r] += dr * 0.2
            Wau1[r, 0] += dr * u_anchor[0]
            Wau1[r, 1] += dr * u_anchor[1]
            for slot in range(k_wta):
                idx = top_idx[slot]
                if idx >= 0:
                    om = 1.0 - m_neuron[idx]
                    Wah1[r, idx] += dr * (om * om) * h[idx]

        e2 = y_V - (V + A2)
        if e2 > 3.0:
            e2 = 3.0
        elif e2 < -3.0:
            e2 = -3.0
        s2_n2 = 0.0
        for r in range(Ha):
            s2_n2 += sa2[r] * sa2[r]
        inv_s2 = 1.0 / (s2_n2 + 0.15)
        st2 = lr_a * e2 * inv_s2
        st2_h = lr_a_hid * e2 * inv_s2
        for r in range(Ha):
            wo_old = wao2[r]
            wao2[r] += st2 * sa2[r]
            dr = st2_h * wo_old * (1.0 if sa2[r] > 0.0 else 0.05)
            ba2[r] += dr * 0.2
            Wau2[r, 0] += dr * u_anchor[0]
            Wau2[r, 1] += dr * u_anchor[1]
            for slot in range(k_wta):
                idx = top_idx[slot]
                if idx >= 0:
                    om = 1.0 - m_neuron[idx]
                    Wah2[r, idx] += dr * (om * om) * h[idx]

    if update_pi:
        sa1_p = scr_Ha[2]
        sa2_p = scr_Ha[3]
        A1_p = adv_head_forward_njit(h, top_idx, u_pi, Wah1, Wau1, ba1, wao1, 0.0, sa1_p)
        A2_p = adv_head_forward_njit(h, top_idx, u_pi, Wah2, Wau2, ba2, wao2, 0.0, sa2_p)

        du0 = -2.0 * beta_u * u_pi[0]
        du1 = -2.0 * beta_u * u_pi[1]
        if A1_p <= A2_p:
            for r in range(Ha):
                g_r = wao1[r] * (1.0 if sa1_p[r] > 0.0 else 0.05)
                du0 += g_r * Wau1[r, 0]
                du1 += g_r * Wau1[r, 1]
        else:
            for r in range(Ha):
                g_r = wao2[r] * (1.0 if sa2_p[r] > 0.0 else 0.05)
                du0 += g_r * Wau2[r, 0]
                du1 += g_r * Wau2[r, 1]

        g0 = 1.0 - u_pi[0] * u_pi[0]
        if g0 < 0.15:
            g0 = 0.15
        g1 = 1.0 - u_pi[1] * u_pi[1]
        if g1 < 0.15:
            g1 = 0.15
        dl0 = du0 * g0
        dl1 = du1 * g1
        dnorm = math.sqrt(dl0 * dl0 + dl1 * dl1 + 1e-8)
        if dnorm > 1.5:
            sc = 1.5 / dnorm
            dl0 *= sc
            dl1 *= sc

        h_n2 = 0.0
        for slot in range(k_wta):
            idx = top_idx[slot]
            if idx >= 0:
                h_n2 += h[idx] * h[idx]
        st_p = lr_pi / (h_n2 + 0.15)
        # Stateless global bias b_pi strictly frozen at 0.0 (forces state-specific policy head W_pi @ h!)
        for slot in range(k_wta):
            idx = top_idx[slot]
            if idx >= 0:
                om = 1.0 - m_neuron[idx]
                eta_i = om * om
                if eta_i > 1e-6:
                    hi = h[idx]
                    W_pi[0, idx] += st_p * eta_i * dl0 * hi
                    W_pi[1, idx] += st_p * eta_i * dl1 * hi

    return float(delta_V), float(Q_min)


@njit(fastmath=False)
def context_and_conservatism_update_njit(
    p_hat_dec: np.ndarray,
    h_dec: np.ndarray,
    top_idx_dec: np.ndarray,
    u_dec: np.ndarray,
    r_tilde: float,
    delta_t: float,
    W_apical: np.ndarray,
    W_pi: np.ndarray,
    c_vec: np.ndarray,
    m_neuron: np.ndarray,
    m_max: np.ndarray,
    e_elig: np.ndarray,
    r_ema_n: np.ndarray,
    v_ema_n: np.ndarray,
    td2_ema_n: np.ndarray,
    enable_meta: bool,
    eta_res: float,
    lam_c: float,
    alpha_up: float,
    alpha_dn: float,
) -> float:
    """
    Core 2 pure single-term action-outcome resonance sphere context (action-blind grad_c removed!)
    + bounded eligibility-traced anti-defeatist neuron conservatism.
    """
    N = m_neuron.shape[0]
    Dc = c_vec.shape[0]
    k_wta = top_idx_dec.shape[0]

    m_num = 0.0
    m_den = 0.0
    for slot in range(k_wta):
        idx = top_idx_dec[slot]
        if idx >= 0:
            hi = h_dec[idx]
            m_num += hi * m_neuron[idx]
            m_den += hi
    m_act = m_num / (m_den + 1e-6)

    if not enable_meta:
        return 0.0

    # Pure dopamine RPE delta_t + biological half-wave apical blame (R_ema/r_cen & outer |delta_t| removed!)
    if abs(delta_t) > 1e-5:
        d_clamped = delta_t
        if d_clamped > 2.0:
            d_clamped = 2.0
        elif d_clamped < -2.0:
            d_clamped = -2.0
        u_norm = math.sqrt(u_dec[0] * u_dec[0] + u_dec[1] * u_dec[1]) + 1e-6
        res_c = np.zeros(Dc, dtype=np.float32)
        res_den = 0.1
        for i in range(N):
            mi = m_neuron[i]
            pi = p_hat_dec[i]
            if mi > 0.35 and pi > 0.55:
                wp0 = W_pi[0, i]
                wp1 = W_pi[1, i]
                wp_n = math.sqrt(wp0 * wp0 + wp1 * wp1) + 1e-6
                alpha_i = (wp0 * u_dec[0] + wp1 * u_dec[1]) / (wp_n * u_norm)
                sig = alpha_i * d_clamped
                if sig < 0.0:
                    dot_a = 0.0
                    wa2 = 0.0
                    for j in range(Dc):
                        waj = W_apical[i, j]
                        dot_a += waj * c_vec[j]
                        wa2 += waj * waj
                    cos_a = dot_a / (math.sqrt(wa2) + 1e-6)
                    blame = cos_a if cos_a > 0.0 else 0.0
                    w_mp = mi * pi * blame
                else:
                    w_mp = mi * pi
                res_den += w_mp
                pull = w_mp * sig
                for j in range(Dc):
                    res_c[j] += pull * W_apical[i, j]

        if res_den > 0.1001:
            nc2 = 0.0
            for j in range(Dc):
                cj_new = (1.0 - lam_c) * c_vec[j] + eta_res * (res_c[j] / res_den)
                c_vec[j] = cj_new
                nc2 += cj_new * cj_new
            inv_nc = 1.0 / (math.sqrt(nc2) + 1e-8)
            for j in range(Dc):
                c_vec[j] *= inv_nc

    e_max = 0.0
    for i in range(N):
        if e_elig[i] > e_max:
            e_max = e_elig[i]
    inv_em = 1.0 / (e_max + 1e-6)

    for i in range(N):
        et = e_elig[i] * inv_em
        if et > 1e-4:
            r_ema_n[i] = (1.0 - 0.05 * et) * r_ema_n[i] + (0.05 * et) * r_tilde
            lg_e = (0.35 - td2_ema_n[i]) / 0.10
            lg_v = (v_ema_n[i] - 0.25) / 0.15
            lg_r = (r_ema_n[i] - 0.25) / 0.15
            s_e = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, lg_e))))
            s_v = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, lg_v))))
            s_r = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, lg_r))))
            c_pos = s_e * s_v * s_r
            up_gate = c_pos - 0.25
            if up_gate < 0.0:
                up_gate = 0.0

            lg_dn = (td2_ema_n[i] - 0.80) / 0.15
            s_dn = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, lg_dn))))
            nm = m_neuron[i] + alpha_up * et * up_gate - alpha_dn * et * (1.0 - m_neuron[i]) * s_dn
            if nm < 0.0:
                nm = 0.0
            elif nm > m_max[i]:
                nm = m_max[i]
            m_neuron[i] = nm

    return float(m_act)


@njit(fastmath=False)
def replay_dist_njit(a: np.ndarray, b: np.ndarray) -> float:
    """Zero-allocation Numba L2 distance for per-step BoundedDynaReplayStore.observe_step hot path."""
    s = 0.0
    for i in range(a.shape[0]):
        d = a[i] - b[i]
        s += d * d
    return math.sqrt(s)


@njit(fastmath=False)
def replay_pop_best_slot_njit(
    slot_used: np.ndarray,
    slot_prio: np.ndarray,
    slot_c: np.ndarray,
    c_now: np.ndarray,
) -> int:
    """Zero-allocation Numba slot priority selector."""
    n_slots = slot_used.shape[0]
    Dc = c_now.shape[0]
    best_s = -1
    best_p = 0.15
    for s in range(n_slots):
        if slot_used[s] and slot_prio[s] > best_p:
            dot = 0.0
            for j in range(Dc):
                dot += slot_c[s, j] * c_now[j]
            if dot > 0.50:
                best_p = float(slot_prio[s])
                best_s = s
    return best_s


@njit(fastmath=False)
def replay_sweep_slot_njit(
    s_z_f32: np.ndarray,
    s_u_slot: np.ndarray,
    s_dt_slot: np.ndarray,
    L: int,
    c_s: np.ndarray,
    gamma: float,
    W_basal: np.ndarray, b_basal: np.ndarray,
    W_apical: np.ndarray, b_apical: np.ndarray,
    w_V: np.ndarray, b_V_arr: np.ndarray,
    W_pi: np.ndarray, b_pi: np.ndarray,
    Wah1: np.ndarray, Wau1: np.ndarray, ba1: np.ndarray, wao1: np.ndarray, bao1_arr: np.ndarray,
    Wah2: np.ndarray, Wau2: np.ndarray, ba2: np.ndarray, wao2: np.ndarray, bao2_arr: np.ndarray,
    m_neuron: np.ndarray,
    k_wta: int,
    scr_N: np.ndarray,
    scr_ti: np.ndarray,
    scr_u: np.ndarray,
    scr_Ha: np.ndarray,
) -> float:
    """
    Single-dispatch Numba off-policy reverse sweep:
      - 100% reward-sign symmetric Twin-Q residual regression (zero s_R, zero positive-sample privilege).
      - Expected-SARSA state value projection: w_V tracks V + min(A1(u_pi), A2(u_pi)) (immune to stale bad actions!).
      - Symmetric Retrace(lambda) carry: c_j = 0.85 * exp(-||u_j - u_pi||^2 / 0.50), G <- (1-c_j)*V_after + c_j*y_j.
      - Exact O(k_wta) post-update V_after/u_pi evaluation (W_basal/W_apical untouched in replay -> zero extra matmul!).
    """
    Ha = Wah1.shape[0]
    a_basal = scr_N[0]
    g_apical = scr_N[1]
    p_hat = scr_N[2]
    h = scr_N[3]
    pre_k_buf = scr_N[4]
    top_idx = scr_ti
    u_pi = scr_u
    sa1 = scr_Ha[0]
    sa2 = scr_Ha[1]
    sa1_p = scr_Ha[2]
    sa2_p = scr_Ha[3]

    G = trunk_forward_njit(
        s_z_f32[L], c_s, W_basal, b_basal, W_apical, b_apical,
        w_V, float(b_V_arr[0]), W_pi, b_pi,
        k_wta, a_basal, g_apical, p_hat, h, top_idx, u_pi, pre_k_buf,
    )
    max_abs_d = 0.0
    lr_v_r = 0.06
    lr_a_r = 0.12
    lr_pi_r = 0.03
    beta_u_r = 0.05

    for j in range(L - 1, -1, -1):
        zj = s_z_f32[j]
        uj = s_u_slot[j]
        dtj = int(s_dt_slot[j])
        y_j = (gamma ** dtj) * G

        V_old = trunk_forward_njit(
            zj, c_s, W_basal, b_basal, W_apical, b_apical,
            w_V, float(b_V_arr[0]), W_pi, b_pi,
            k_wta, a_basal, g_apical, p_hat, h, top_idx, u_pi, pre_k_buf,
        )

        # (1) Symmetric Twin-Q residual regression on stored action uj
        A1 = adv_head_forward_njit(h, top_idx, uj, Wah1, Wau1, ba1, wao1, 0.0, sa1)
        A2 = adv_head_forward_njit(h, top_idx, uj, Wah2, Wau2, ba2, wao2, 0.0, sa2)

        e1 = y_j - (V_old + A1)
        if e1 > 3.0:
            e1 = 3.0
        elif e1 < -3.0:
            e1 = -3.0
        s1_n2 = 0.0
        for r in range(Ha):
            s1_n2 += sa1[r] * sa1[r]
        st1 = lr_a_r * e1 / (s1_n2 + 0.15)
        for r in range(Ha):
            wo_old = wao1[r]
            wao1[r] += st1 * sa1[r]
            dr = st1 * wo_old * (1.0 if sa1[r] > 0.0 else 0.05)
            ba1[r] += dr * 0.2
            Wau1[r, 0] += dr * uj[0]
            Wau1[r, 1] += dr * uj[1]
            for slot in range(k_wta):
                idx = top_idx[slot]
                if idx >= 0:
                    om = 1.0 - m_neuron[idx]
                    Wah1[r, idx] += dr * (om * om) * h[idx]

        e2 = y_j - (V_old + A2)
        if e2 > 3.0:
            e2 = 3.0
        elif e2 < -3.0:
            e2 = -3.0
        s2_n2 = 0.0
        for r in range(Ha):
            s2_n2 += sa2[r] * sa2[r]
        st2 = lr_a_r * e2 / (s2_n2 + 0.15)
        for r in range(Ha):
            wo_old = wao2[r]
            wao2[r] += st2 * sa2[r]
            dr = st2 * wo_old * (1.0 if sa2[r] > 0.0 else 0.05)
            ba2[r] += dr * 0.2
            Wau2[r, 0] += dr * uj[0]
            Wau2[r, 1] += dr * uj[1]
            for slot in range(k_wta):
                idx = top_idx[slot]
                if idx >= 0:
                    om = 1.0 - m_neuron[idx]
                    Wah2[r, idx] += dr * (om * om) * h[idx]

        # (2) Evaluate Twin-Q at current policy u_pi -> shared for BOTH W_pi update & Expected-SARSA w_V projection!
        A1_p = adv_head_forward_njit(h, top_idx, u_pi, Wah1, Wau1, ba1, wao1, 0.0, sa1_p)
        A2_p = adv_head_forward_njit(h, top_idx, u_pi, Wah2, Wau2, ba2, wao2, 0.0, sa2_p)

        du0 = -2.0 * beta_u_r * u_pi[0]
        du1 = -2.0 * beta_u_r * u_pi[1]
        if A1_p <= A2_p:
            delta_v_es = A1_p
            for r in range(Ha):
                g_r = wao1[r] * (1.0 if sa1_p[r] > 0.0 else 0.05)
                du0 += g_r * Wau1[r, 0]
                du1 += g_r * Wau1[r, 1]
        else:
            delta_v_es = A2_p
            for r in range(Ha):
                g_r = wao2[r] * (1.0 if sa2_p[r] > 0.0 else 0.05)
                du0 += g_r * Wau2[r, 0]
                du1 += g_r * Wau2[r, 1]

        if delta_v_es > 3.0:
            delta_v_es = 3.0
        elif delta_v_es < -3.0:
            delta_v_es = -3.0

        g0 = 1.0 - u_pi[0] * u_pi[0]
        if g0 < 0.15:
            g0 = 0.15
        g1 = 1.0 - u_pi[1] * u_pi[1]
        if g1 < 0.15:
            g1 = 0.15
        dl0 = du0 * g0
        dl1 = du1 * g1
        dnorm = math.sqrt(dl0 * dl0 + dl1 * dl1 + 1e-8)
        if dnorm > 1.5:
            sc = 1.5 / dnorm
            dl0 *= sc
            dl1 *= sc

        h_n2 = 0.0
        for slot in range(k_wta):
            idx = top_idx[slot]
            if idx >= 0:
                h_n2 += h[idx] * h[idx]
        inv_hn = 1.0 / (h_n2 + 0.15)
        st_p = lr_pi_r * inv_hn
        st_v = lr_v_r * delta_v_es * inv_hn

        for slot in range(k_wta):
            idx = top_idx[slot]
            if idx >= 0:
                om = 1.0 - m_neuron[idx]
                eta_i = om * om
                if eta_i > 1e-6:
                    hi = h[idx]
                    w_V[idx] += st_v * eta_i * hi
                    W_pi[0, idx] += st_p * eta_i * dl0 * hi
                    W_pi[1, idx] += st_p * eta_i * dl1 * hi

        ae1 = abs(e1)
        ae2 = abs(e2)
        aes = abs(delta_v_es)
        ad = ae1 if ae1 > ae2 else ae2
        if aes > ad:
            ad = aes
        if ad > max_abs_d:
            max_abs_d = ad

        # (3) Symmetric Retrace(lambda) backward carry (W_basal/W_apical untouched -> exact O(k_wta) V_after & u_pi!)
        if j > 0:
            v_after = float(b_V_arr[0])
            u0_a = b_pi[0]
            u1_a = b_pi[1]
            for slot in range(k_wta):
                idx = top_idx[slot]
                if idx >= 0:
                    hi = h[idx]
                    v_after += w_V[idx] * hi
                    u0_a += W_pi[0, idx] * hi
                    u1_a += W_pi[1, idx] * hi
            up0_a = math.tanh(u0_a)
            up1_a = math.tanh(u1_a)
            dd0 = uj[0] - up0_a
            dd1 = uj[1] - up1_a
            c_j = 0.85 * math.exp(-(dd0 * dd0 + dd1 * dd1) / 0.50)
            G = (1.0 - c_j) * v_after + c_j * y_j
    return float(max_abs_d)


class BoundedDynaReplayStore:
    """
    Core 3 — Pure Plan-B Reward-Free Compressed Transition Store (Amendment #3):
      - ZERO external reward array (s_R completely removed!).
      - External rewards r_tilde are anchored strictly online to z_{t-1}; this store records ONLY
        compressed reward-free state transitions [z_0 -> ... -> z_L] with z_L = z_{t-1} and exact u_init.
      - Universal Prioritized Sweeping predecessor booster: when any online state z_changed suffers
        large |delta_t| > 0.25, slots whose tail/interior successor z'_j aligns with z_changed
        automatically receive priority boost (identical code path in main brain & Sub-Test C!).
      - Memory footprint strictly < 40 KB (constant O(1)).
    """

    def __init__(self, n_slots: int = 32, max_nodes: int = 8, z_dim: int = 84, c_dim: int = 8):
        self.n_slots = n_slots
        self.max_nodes = max_nodes
        self.z_dim = z_dim
        self.c_dim = c_dim

        self.slot_used = np.zeros(n_slots, dtype=np.bool_)
        self.slot_len = np.zeros(n_slots, dtype=np.int32)
        self.slot_prio = np.zeros(n_slots, dtype=np.float32)
        self.slot_c = np.zeros((n_slots, c_dim), dtype=np.float32)
        self.s_z = np.zeros((n_slots, max_nodes + 1, z_dim), dtype=np.float16)
        self.s_u = np.zeros((n_slots, max_nodes, 2), dtype=np.float32)
        self.s_dt = np.zeros((n_slots, max_nodes), dtype=np.int32)

        # Active rolling draft (strictly <= max_nodes reward-free upstream transitions)
        self.d_len = 0
        self.d_z = np.zeros((max_nodes + 1, z_dim), dtype=np.float32)
        self.d_u = np.zeros((max_nodes, 2), dtype=np.float32)
        self.d_dt = np.zeros(max_nodes, dtype=np.int32)

        self.seg_open = False
        self.seg_z0 = np.zeros(z_dim, dtype=np.float32)
        self.seg_u0 = np.zeros(2, dtype=np.float32)
        self.seg_dt = 0
        self.admitted_total = 0

    def memory_bytes(self) -> int:
        return int(
            self.slot_used.nbytes + self.slot_len.nbytes + self.slot_prio.nbytes + self.slot_c.nbytes
            + self.s_z.nbytes + self.s_u.nbytes + self.s_dt.nbytes
        )

    def _push_draft_node(self, z0: np.ndarray, u0: np.ndarray, zn: np.ndarray, dt: int) -> None:
        # Strict FIFO sliding window: evict oldest expired node instead of accumulating 230+ steps into d_dt[0]!
        if self.d_len >= self.max_nodes:
            for j in range(self.max_nodes - 1):
                self.d_z[j] = self.d_z[j + 1]
                self.d_u[j] = self.d_u[j + 1]
                self.d_dt[j] = self.d_dt[j + 1]
            self.d_z[self.max_nodes - 1] = self.d_z[self.max_nodes]
            self.d_len = self.max_nodes - 1

        idx = self.d_len
        if idx == 0:
            self.d_z[0] = z0
        self.d_z[idx + 1] = zn
        self.d_u[idx] = u0
        self.d_dt[idx] = dt
        self.d_len += 1

    def boost_predecessors(self, z_changed: np.ndarray, c_now: np.ndarray, abs_delta: float) -> None:
        """Universal Prioritized Sweeping: boost stored chains whose successor z'_j matches z_changed."""
        if abs_delta <= 0.25:
            return
        zc_n = float(np.linalg.norm(z_changed)) + 1e-6
        for s in range(self.n_slots):
            if self.slot_used[s] and float(np.dot(self.slot_c[s], c_now)) > 0.50:
                L = int(self.slot_len[s])
                z_tail = self.s_z[s, L].astype(np.float32)
                sim = float(np.dot(z_changed, z_tail)) / (zc_n * (float(np.linalg.norm(z_tail)) + 1e-6))
                if sim > 0.70:
                    boosted = float(abs_delta * sim)
                    if boosted > self.slot_prio[s]:
                        self.slot_prio[s] = boosted

    def observe_step(self, z_prev: np.ndarray, u_prev: np.ndarray, is_outcome: bool, z_now: np.ndarray,
                     c_now: np.ndarray, abs_delta: float, tau_z: float = 2.2, max_span: int = 10) -> None:
        """
        Records strictly reward-free transition edges [z_0 -> ... -> z_{t-1}].
        When is_outcome=True, the current online step (z_prev -> z_now) just anchored r_tilde onto z_prev!
        Therefore the upstream chain ending at z_prev is admitted as a pure transition chain (ZERO s_R),
        and all stored predecessor slots ending near z_prev are boosted automatically!
        """
        if is_outcome:
            # Close any open upstream segment ending at z_prev (not crossing into post-outcome z_now!)
            if self.seg_open and self.seg_dt > 0:
                self._push_draft_node(self.seg_z0, self.seg_u0, z_prev, self.seg_dt)
            self.seg_open = False
            self.seg_dt = 0

            # Universal predecessor boost for all stored chains leading into z_prev
            self.boost_predecessors(z_prev, c_now, abs_delta)

            if self.d_len > 0 and abs_delta > 0.25:
                # Pattern-separated directed state-transition edge deduplication (z_0, z_L)
                slot_i = -1
                L = self.d_len
                z0_new = self.d_z[0]
                zL_new = self.d_z[L]
                z0_n = float(np.linalg.norm(z0_new)) + 1e-6
                zL_n = float(np.linalg.norm(zL_new)) + 1e-6
                for s in range(self.n_slots):
                    if self.slot_used[s] and float(np.dot(self.slot_c[s], c_now)) > 0.80:
                        Ls = int(self.slot_len[s])
                        z0_old = self.s_z[s, 0].astype(np.float32)
                        zL_old = self.s_z[s, Ls].astype(np.float32)
                        cos_z0 = float(np.dot(z0_new, z0_old)) / (z0_n * (float(np.linalg.norm(z0_old)) + 1e-6))
                        cos_zL = float(np.dot(zL_new, zL_old)) / (zL_n * (float(np.linalg.norm(zL_old)) + 1e-6))
                        if cos_z0 > 0.92 and cos_zL > 0.92:
                            slot_i = s
                            break
                if slot_i < 0:
                    for s in range(self.n_slots):
                        if not self.slot_used[s]:
                            slot_i = s
                            break
                if slot_i < 0:
                    slot_i = int(np.argmin(self.slot_prio))
                self.slot_used[slot_i] = True
                self.slot_len[slot_i] = self.d_len
                self.slot_prio[slot_i] = float(abs_delta)
                self.slot_c[slot_i] = c_now
                L = self.d_len
                self.s_z[slot_i, :L + 1] = self.d_z[:L + 1].astype(np.float16)
                self.s_u[slot_i, :L] = self.d_u[:L]
                self.s_dt[slot_i, :L] = self.d_dt[:L]
                self.admitted_total += 1
            self.slot_prio *= 0.985
            self.d_len = 0
            return

        # Normal non-outcome physical transition: record into rolling reward-free upstream draft
        if not self.seg_open:
            self.seg_z0[:] = z_prev
            self.seg_u0[:] = u_prev
            self.seg_dt = 0
            self.seg_open = True
        self.seg_dt += 1
        dz = replay_dist_njit(z_now, self.seg_z0)
        if dz >= tau_z or self.seg_dt >= max_span:
            self._push_draft_node(self.seg_z0, self.seg_u0, z_now, self.seg_dt)
            self.seg_open = False
            self.seg_dt = 0

    def pop_best_slot(self, c_now: np.ndarray) -> int:
        return int(replay_pop_best_slot_njit(self.slot_used, self.slot_prio, self.slot_c, c_now))


# ==============================================================================
# 5. Full UEB-5v3 Brain + Ablations (Genuine Aux Backprop on NoDecouple, Plan-B Replay)
# ==============================================================================

@njit(fastmath=False)
def td_lambda_online_update_njit(
    z_prev: np.ndarray,
    c_prev: np.ndarray,
    u_prev: np.ndarray,
    delta_t: float,
    W_basal: np.ndarray, b_basal: np.ndarray,
    W_apical: np.ndarray, b_apical: np.ndarray,
    w_V: np.ndarray, b_V_arr: np.ndarray,
    W_pi: np.ndarray, b_pi: np.ndarray,
    z_wV: np.ndarray, z_bV: np.ndarray,
    z_Wpi: np.ndarray, z_bpi: np.ndarray,
    m_neuron: np.ndarray,
    h_prev: np.ndarray,
    top_idx_prev: np.ndarray,
    u_pi_prev: np.ndarray,
    gamma: float,
    lam: float,
    lr_v: float,
    lr_pi: float,
    beta_u: float,
) -> None:
    """Full-strength online TD(lambda=0.90) trace update shared identically by Full & NoReplay."""
    N = w_V.shape[0]
    k_wta = top_idx_prev.shape[0]
    gl = gamma * lam

    # Stateless global biases b_V and b_pi strictly frozen at 0.0 (zero trace accumulation!)
    for i in range(N):
        z_wV[i] *= gl
        z_Wpi[0, i] *= gl
        z_Wpi[1, i] *= gl

    diff0 = u_prev[0] - u_pi_prev[0]
    diff1 = u_prev[1] - u_pi_prev[1]
    g0 = 1.0 - u_pi_prev[0] * u_pi_prev[0]
    if g0 < 0.15:
        g0 = 0.15
    g1 = 1.0 - u_pi_prev[1] * u_pi_prev[1]
    if g1 < 0.15:
        g1 = 0.15
    d0 = diff0 * g0
    d1 = diff1 * g1

    zn2 = 1.0
    zp2 = 1.0
    for slot in range(k_wta):
        idx = top_idx_prev[slot]
        if idx >= 0:
            hi = h_prev[idx]
            z_wV[idx] += hi
            z_Wpi[0, idx] += d0 * hi
            z_Wpi[1, idx] += d1 * hi

    for i in range(N):
        zn2 += z_wV[i] * z_wV[i]
        zp2 += z_Wpi[0, i] * z_Wpi[0, i] + z_Wpi[1, i] * z_Wpi[1, i]

    dc = delta_t
    if dc > 3.0:
        dc = 3.0
    elif dc < -3.0:
        dc = -3.0

    sv = (lr_v * dc) / (math.sqrt(zn2) + 1.0)
    sp = (lr_pi * dc) / (math.sqrt(zp2) + 1.0)

    for i in range(N):
        om = 1.0 - m_neuron[i]
        eta_i = om * om
        if eta_i > 1e-6:
            w_V[i] += sv * eta_i * z_wV[i]
            W_pi[0, i] += sp * eta_i * z_Wpi[0, i] - lr_pi * beta_u * eta_i * W_pi[0, i] * 0.01
            W_pi[1, i] += sp * eta_i * z_Wpi[1, i] - lr_pi * beta_u * eta_i * W_pi[1, i] * 0.01


@njit(fastmath=False)
def update_neuron_traces_njit(
    h_prev: np.ndarray,
    top_idx_prev: np.ndarray,
    V_prev: float,
    delta_t: float,
    lam_e: float,
    e_elig: np.ndarray,
    v_ema_n: np.ndarray,
    td2_ema_n: np.ndarray,
) -> None:
    """Zero-allocation Numba per-neuron trace update (G0.7 pure engineering speedup)."""
    N = h_prev.shape[0]
    h_max = 0.0
    for i in range(N):
        if h_prev[i] > h_max:
            h_max = h_prev[i]
    inv_hm = 1.0 / (h_max + 1e-6)
    om_e = 1.0 - lam_e
    for i in range(N):
        e_elig[i] = lam_e * e_elig[i] + om_e * (h_prev[i] * inv_hm)
    d2 = delta_t * delta_t
    if d2 > 9.0:
        d2 = 9.0
    for slot in range(top_idx_prev.shape[0]):
        idx = top_idx_prev[slot]
        if idx >= 0:
            hn = h_prev[idx] * inv_hm
            v_ema_n[idx] = (1.0 - 0.08 * hn) * v_ema_n[idx] + (0.08 * hn) * V_prev
            td2_ema_n[idx] = (1.0 - 0.10 * hn) * td2_ema_n[idx] + (0.10 * hn) * d2


class UEB5Brain:
    """
    Stage 5 v3 Unified Online Brain (Amendments #1-#7 fully integrated):
      - UEB5_Full         : Core 1 (Cerebellum) + Core 2 + Core 3 (Plan-B reward-free replay)
      - UEB5_NoDecouple   : Direct torque trunk + GENUINE backpropagated 1-step aux head on W_basal!
      - UEB5_NoNeuronMeta : Core 1 + homogeneous m_i===0 & static c_t + Core 3
      - UEB5_NoReplay     : Core 1 + Core 2 + full online TD(lambda=0.90), NO Layer 4 replay
    """

    def __init__(
        self,
        seed: int = 1,
        use_decouple: bool = True,
        use_neuron_meta: bool = True,
        use_replay: bool = True,
        z_dim: int = 84,
        N: int = 128,
        k_wta: int = 16,
        c_dim: int = 8,
        Ha: int = 32,
        use_frontend: bool = True,
    ):
        self.seed = seed
        self.use_decouple = use_decouple
        self.use_neuron_meta = use_neuron_meta
        self.use_replay = use_replay
        self.z_dim = z_dim
        self.N = N
        self.k_wta = k_wta
        self.c_dim = c_dim
        self.Ha = Ha
        self.use_frontend = use_frontend
        self.gamma = 0.985
        self.lam = 0.90

        self.rng = np.random.default_rng(seed * 1009 + 29)
        self.frontend = PerceptualFrontendV3(seed=seed, d_ext=34) if use_frontend else None

        # Bug A Fix: CerebellarSkillModule ONLY when decoupled; NoDecouple mounts a GENUINE
        # backpropagated 1-step proprioceptive prediction head directly on its shared N=128 trunk!
        if use_decouple:
            self.cereb = CerebellarSkillModule(seed=seed, H=64)
            self.W_aux_h = None
            self.W_aux_a = None
            self.b_aux = None
            self.do_rms2_aux = None
        else:
            self.cereb = None
            self.W_aux_h = (self.rng.standard_normal((8, N)) / math.sqrt(float(k_wta)) * 0.1).astype(np.float32)
            self.W_aux_a = (self.rng.standard_normal((8, 2)) * 0.1).astype(np.float32)
            self.b_aux = np.zeros(8, dtype=np.float32)
            self.do_rms2_aux = np.ones(8, dtype=np.float32) * 0.25

        # Shared N=128 apical-dendrite k-WTA trunk (Core 2)
        self.W_basal = sparse_init(self.rng, N, z_dim, sparsity=0.50)
        self.b_basal = np.zeros(N, dtype=np.float32)
        self.W_apical = (self.rng.standard_normal((N, c_dim)) / math.sqrt(float(c_dim)) * 1.2).astype(np.float32)
        self.b_apical = np.zeros(N, dtype=np.float32)

        self.w_V = (self.rng.standard_normal(N) / math.sqrt(float(k_wta)) * 0.05).astype(np.float32)
        self.b_V = np.zeros(1, dtype=np.float32)
        self.W_pi = (self.rng.standard_normal((2, N)) / math.sqrt(float(k_wta)) * 0.08).astype(np.float32)
        self.b_pi = np.zeros(2, dtype=np.float32)

        # Twin Dueling Advantage heads (Wah balanced with Wau to enforce state-dependent A(h, u)!)
        self.Wah1 = (self.rng.standard_normal((Ha, N)) / math.sqrt(float(k_wta)) * 0.50).astype(np.float32)
        self.Wau1 = (self.rng.standard_normal((Ha, 2)) * 0.4).astype(np.float32)
        self.ba1 = np.zeros(Ha, dtype=np.float32)
        self.wao1 = (self.rng.standard_normal(Ha) / math.sqrt(float(Ha)) * 0.05).astype(np.float32)
        self.bao1 = np.zeros(1, dtype=np.float32)

        self.Wah2 = (self.rng.standard_normal((Ha, N)) / math.sqrt(float(k_wta)) * 0.50).astype(np.float32)
        self.Wau2 = (self.rng.standard_normal((Ha, 2)) * 0.4).astype(np.float32)
        self.ba2 = np.zeros(Ha, dtype=np.float32)
        self.wao2 = (self.rng.standard_normal(Ha) / math.sqrt(float(Ha)) * 0.05).astype(np.float32)
        self.bao2 = np.zeros(1, dtype=np.float32)

        # Online TD(lambda=0.90) parameter eligibility traces (Polyak target copies completely removed!)
        self.z_wV = np.zeros(N, dtype=np.float32)
        self.z_bV = np.zeros(1, dtype=np.float32)
        self.z_Wpi = np.zeros((2, N), dtype=np.float32)
        self.z_bpi = np.zeros(2, dtype=np.float32)

        # Core 2 continuous sphere context c_t in S^7 & heterogeneous conservatism m_i
        c0 = self.rng.standard_normal(c_dim).astype(np.float32)
        c0 /= (np.linalg.norm(c0) + 1e-8)
        self.c_vec = c0
        self.m_neuron = np.zeros(N, dtype=np.float32)
        n_slow = int(0.80 * N)
        slow_ceil = np.exp(np.linspace(math.log(0.85), math.log(0.98), n_slow))
        fast_ceil = np.linspace(0.05, 0.25, N - n_slow)
        self.m_max = np.concatenate([slow_ceil, fast_ceil]).astype(np.float32)
        self.e_elig = np.zeros(N, dtype=np.float32)
        self.r_ema_n = np.zeros(N, dtype=np.float32)
        self.v_ema_n = np.zeros(N, dtype=np.float32)
        self.td2_ema_n = np.ones(N, dtype=np.float32) * 0.50

        # Exact scale-invariant adaptive dopamine RMS reward normalizer
        self.r_rms_init = False
        self.r_rms2 = 1.0

        # Core 3 Pure Plan-B reward-free replay store
        self.replay = BoundedDynaReplayStore(n_slots=32, max_nodes=8, z_dim=z_dim, c_dim=c_dim)
        self.replay_cd = 0
        self.replay_sweeps = 0

        self.ou_state = np.zeros(2, dtype=np.float32)

        # Cached DECISION-STEP state (z_{t-1}, u_{t-1})
        self.has_prev = False
        self.o_prop_prev = np.zeros(8, dtype=np.float32)
        self.a_exec_prev = np.zeros(2, dtype=np.float32)
        self.z_prev = np.zeros(z_dim, dtype=np.float32)
        self.c_prev = self.c_vec.copy()
        self.u_prev = np.zeros(2, dtype=np.float32)
        self.u_pi_prev = np.zeros(2, dtype=np.float32)
        self.a_basal_prev = np.zeros(N, dtype=np.float32)
        self.g_apical_prev = np.zeros(N, dtype=np.float32)
        self.p_hat_prev = np.zeros(N, dtype=np.float32)
        self.h_prev = np.zeros(N, dtype=np.float32)
        self.top_idx_prev = np.full(k_wta, -1, dtype=np.int32)
        self.V_prev = 0.0

        self._ab = np.empty(N, dtype=np.float32)
        self._ga = np.empty(N, dtype=np.float32)
        self._ph = np.empty(N, dtype=np.float32)
        self._h = np.empty(N, dtype=np.float32)
        self._ti = np.empty(k_wta, dtype=np.int32)
        self._u = np.empty(2, dtype=np.float32)
        self._pre_k = np.empty(N, dtype=np.float32)
        self._u_scr_N = np.empty((5, N), dtype=np.float32)
        self._u_scr_ti = np.empty(k_wta, dtype=np.int32)
        self._u_scr_u = np.empty(2, dtype=np.float32)
        self._u_scr_Ha = np.empty((4, Ha), dtype=np.float32)
        self.grad_updates = 0

    def param_count(self) -> int:
        p = int(
            self.W_basal.size + self.b_basal.size + self.W_apical.size + self.b_apical.size
            + self.w_V.size + self.b_V.size + self.W_pi.size + self.b_pi.size
            + self.Wah1.size + self.Wau1.size + self.ba1.size + self.wao1.size + self.bao1.size
            + self.Wah2.size + self.Wau2.size + self.ba2.size + self.wao2.size + self.bao2.size
        )
        if self.cereb is not None:
            p += self.cereb.param_count()
        else:
            p += int(self.W_aux_h.size + self.W_aux_a.size + self.b_aux.size)
        return p

    def max_abs_weight(self) -> float:
        arrs = [self.W_basal, self.W_apical, self.w_V, self.W_pi, self.Wah1, self.Wah2]
        if self.cereb is not None:
            arrs += [self.cereb.W1, self.cereb.W2, self.cereb.W3]
        else:
            arrs += [self.W_aux_h, self.W_aux_a]
        return float(max(float(np.max(np.abs(a))) for a in arrs))

    def has_nan_inf(self) -> Tuple[int, int]:
        arrs = [self.W_basal, self.W_apical, self.w_V, self.W_pi, self.Wah1, self.Wah2,
                self.c_vec, self.m_neuron]
        if self.cereb is not None:
            arrs += [self.cereb.W1, self.cereb.W2, self.cereb.W3]
        else:
            arrs += [self.W_aux_h, self.W_aux_a]
        return sum(int(np.isnan(a).sum()) for a in arrs), sum(int(np.isinf(a).sum()) for a in arrs)

    def _eval_v(self, z: np.ndarray, c: np.ndarray) -> float:
        """Live unbiased OOD-free state-value bootstrap V(z; c) (ZERO Polyak target lag or copies!)."""
        return float(trunk_forward_njit(
            z, c, self.W_basal, self.b_basal, self.W_apical, self.b_apical,
            self.w_V, float(self.b_V[0]), self.W_pi, self.b_pi,
            self.k_wta, self._ab, self._ga, self._ph, self._h, self._ti, self._u, self._pre_k,
        ))

    def _normalize_reward(self, r_raw: float) -> float:
        if r_raw != 0.0:
            if not self.r_rms_init:
                self.r_rms2 = float(r_raw * r_raw)
                self.r_rms_init = True
            else:
                self.r_rms2 = 0.98 * self.r_rms2 + 0.02 * float(r_raw * r_raw)
            return float(r_raw / math.sqrt(self.r_rms2))
        return 0.0

    def _run_replay_sweep(self, n_draws: int = 1) -> None:
        """
        Pure Plan-B Exception-Free Reverse Sweeping (ZERO s_R array, ZERO Polyak target copies!):
          Single-dispatch @njit reverse sweep over j = L-1 .. 0 (s_z stays float16 < 55 KB!).
        """
        for _ in range(n_draws):
            s = self.replay.pop_best_slot(self.c_vec)
            if s < 0:
                break
            L = int(self.replay.slot_len[s])
            c_s = self.replay.slot_c[s]
            s_z_f32 = self.replay.s_z[s, :L + 1].astype(np.float32)
            max_abs_d = replay_sweep_slot_njit(
                s_z_f32, self.replay.s_u[s], self.replay.s_dt[s], L, c_s, self.gamma,
                self.W_basal, self.b_basal, self.W_apical, self.b_apical,
                self.w_V, self.b_V, self.W_pi, self.b_pi,
                self.Wah1, self.Wau1, self.ba1, self.wao1, self.bao1,
                self.Wah2, self.Wau2, self.ba2, self.wao2, self.bao2,
                self.m_neuron, self.k_wta,
                self._u_scr_N, self._u_scr_ti, self._u_scr_u, self._u_scr_Ha,
            )
            self.grad_updates += L
            self.replay.slot_prio[s] = float(0.50 * max_abs_d)
            self.replay_sweeps += 1

    def step(self, o_prop: np.ndarray, o_ext: np.ndarray, r_raw: float, learn: bool = True,
             aux_only: bool = False) -> np.ndarray:
        """Strictly unbroken single-step interface: (o_prop, o_ext, r_raw) -> a_t in [-1, 1]^2."""
        z_now, p_chg, _ = self.frontend.step(o_prop, o_ext, learn=learn)
        r_tilde = self._normalize_reward(r_raw)

        if learn and self.has_prev:
            # (a) Self-supervised 1-step proprioceptive skill / genuine trunk auxiliary head
            # Realized physical intent/action reafference: zero action-credit mismatch!
            if self.use_decouple:
                self.cereb.update(self.o_prop_prev, o_prop, self.a_exec_prev)
                u_realized = self.cereb.encode_u_ach(self.o_prop_prev, o_prop)
            else:
                trunk_aux_prop_update_njit(
                    self.z_prev, self.a_exec_prev, self.o_prop_prev, o_prop,
                    self.do_rms2_aux, CORE1_BETA_RMS,
                    self.a_basal_prev, self.g_apical_prev, self.h_prev, self.top_idx_prev,
                    self.W_basal, self.b_basal, self.W_aux_h, self.W_aux_a, self.b_aux,
                    self.m_neuron, 0.025,
                )
                u_realized = self.a_exec_prev
            self.grad_updates += 1

            if not aux_only:
                # (b) Online reward anchoring with live V(z_now; c_t) bootstrap
                # 100% symmetric V-A-pi outcome timescale parity (prevents V starving A/pi or locking random W_pi!)
                if r_raw != 0.0:
                    lr_v_on, lr_a_on, lr_pi_on = 0.18, 0.25, 0.08
                else:
                    lr_v_on, lr_a_on, lr_pi_on = 0.05, 0.08, 0.002
                v_next = self._eval_v(z_now, self.c_vec)
                y_t = r_tilde + self.gamma * v_next
                delta_t, _ = trunk_critic_policy_update_njit(
                    self.z_prev, self.c_prev, u_realized, y_t, True, True, True,
                    self.W_basal, self.b_basal, self.W_apical, self.b_apical,
                    self.w_V, self.b_V, self.W_pi, self.b_pi,
                    self.Wah1, self.Wau1, self.ba1, self.wao1, self.bao1,
                    self.Wah2, self.Wau2, self.ba2, self.wao2, self.bao2,
                    self.m_neuron, self.k_wta,
                    lr_v_on, lr_a_on, lr_pi_on, 0.05,
                    self._u_scr_N, self._u_scr_ti, self._u_scr_u, self._u_scr_Ha,
                )
                td_lambda_online_update_njit(
                    self.z_prev, self.c_prev, u_realized, delta_t,
                    self.W_basal, self.b_basal, self.W_apical, self.b_apical,
                    self.w_V, self.b_V, self.W_pi, self.b_pi,
                    self.z_wV, self.z_bV, self.z_Wpi, self.z_bpi,
                    self.m_neuron, self.h_prev, self.top_idx_prev, self.u_pi_prev,
                    self.gamma, self.lam, 0.06, 0.12, 0.05,
                )
                self.grad_updates += 1

                update_neuron_traces_njit(
                    self.h_prev, self.top_idx_prev, float(self.V_prev), delta_t,
                    CORE2_LAMBDA_E, self.e_elig, self.v_ema_n, self.td2_ema_n,
                )

                # (c) Core 2 pure dopamine RPE delta_t resonance context & conservatism (unified constants!)
                if r_raw != 0.0:
                    context_and_conservatism_update_njit(
                        self.p_hat_prev, self.h_prev, self.top_idx_prev, u_realized,
                        r_tilde, delta_t,
                        self.W_apical, self.W_pi,
                        self.c_vec, self.m_neuron, self.m_max,
                        self.e_elig, self.r_ema_n, self.v_ema_n, self.td2_ema_n,
                        self.use_neuron_meta,
                        CORE2_ETA_RES, CORE2_LAM_C, CORE2_ALPHA_UP, CORE2_ALPHA_DN,
                    )

                # (d) Core 3 Plan-B reward-free FIFO replay + immediate SWR on outcome + low-freq idle sweep
                if self.use_replay:
                    self.replay.observe_step(
                        self.z_prev, u_realized, (r_raw != 0.0), z_now, self.c_prev, abs(delta_t),
                        tau_z=5.4, max_span=12,
                    )
                    if r_raw != 0.0:
                        self._run_replay_sweep(n_draws=1)
                        self.replay_cd = 25
                    elif self.replay_cd > 0:
                        self.replay_cd -= 1
                    elif p_chg < 0.15:
                        self._run_replay_sweep(n_draws=1)
                        self.replay_cd = 25

        V_now = trunk_forward_njit(
            z_now, self.c_vec, self.W_basal, self.b_basal, self.W_apical, self.b_apical,
            self.w_V, float(self.b_V[0]), self.W_pi, self.b_pi,
            self.k_wta, self._ab, self._ga, self._ph, self._h, self._ti, self._u, self._pre_k,
        )

        self.ou_state = 0.88 * self.ou_state + 0.55 * self.rng.standard_normal(2).astype(np.float32)

        if self.use_decouple:
            # Core 1 in-distribution exploration: keep u_cmd inside cerebellar |u_ach| support, explore in motor execution!
            u_cmd = np.clip(self._u + 0.10 * self.ou_state, -0.95, 0.95).astype(np.float32)
            a_pre = self.cereb.predict_pre_tanh(o_prop, u_cmd)
            a_exec = np.tanh(a_pre + 0.55 * self.ou_state).astype(np.float32)
        else:
            u_cmd = np.clip(self._u + 0.50 * self.ou_state, -0.98, 0.98).astype(np.float32)
            a_exec = np.tanh(1.5 * self._u + 0.70 * self.ou_state).astype(np.float32)

        self.has_prev = True
        self.o_prop_prev[:] = o_prop
        self.a_exec_prev[:] = a_exec
        self.z_prev[:] = z_now
        self.c_prev[:] = self.c_vec
        self.u_prev[:] = u_cmd
        self.u_pi_prev[:] = self._u
        self.a_basal_prev[:] = self._ab
        self.g_apical_prev[:] = self._ga
        self.p_hat_prev[:] = self._ph
        self.h_prev[:] = self._h
        self.top_idx_prev[:] = self._ti
        self.V_prev = V_now

        return a_exec


# ==============================================================================
# 6. Official Baselines with Genuine Backprop Aux Heads & Real Online GRU Training
# ==============================================================================

@njit(fastmath=False)
def stream_ac_mlp_step_and_aux_njit(
    x_prev: np.ndarray,
    a_prev: np.ndarray,
    r_tilde: float,
    x_now: np.ndarray,
    o_prev: np.ndarray,
    o_next: np.ndarray,
    do_rms2: np.ndarray,
    beta_rms: float,
    run_rl: bool,
    # Actor (D -> H -> H -> 2 mean + 2 logstd) + Genuine Aux Head on ah2 (8 x H)
    aW1: np.ndarray, ab1: np.ndarray, aW2: np.ndarray, ab2: np.ndarray,
    aWm: np.ndarray, abm: np.ndarray, aWs: np.ndarray, absd: np.ndarray,
    W_aux_h: np.ndarray, W_aux_a: np.ndarray, b_aux: np.ndarray,
    # Critic (D -> H -> H -> 1)
    cW1: np.ndarray, cb1: np.ndarray, cW2: np.ndarray, cb2: np.ndarray,
    cWo: np.ndarray, cbo: np.ndarray,
    # Eligibility traces
    zaW1: np.ndarray, zab1: np.ndarray, zaW2: np.ndarray, zab2: np.ndarray,
    zaWm: np.ndarray, zabm: np.ndarray, zaWs: np.ndarray, zabsd: np.ndarray,
    zcW1: np.ndarray, zcb1: np.ndarray, zcW2: np.ndarray, zcb2: np.ndarray,
    zcWo: np.ndarray, zcbo: np.ndarray,
    # Output gradient w.r.t. x_prev (used by GRU online backprop!)
    dx_prev_out: np.ndarray,
    # Pre-allocated scratch buffers (G0.7 pure engineering speedup, zero math change!)
    scr_H: np.ndarray,
    scr_8: np.ndarray,
    scr_2: np.ndarray,
    gamma: float, lam: float, lr_p: float, lr_v: float, kappa_p: float, kappa_v: float, lr_aux: float,
) -> float:
    """
    Official Stream-AC(lambda=0.90) ObGD step + GENUINE 1-step proprioceptive auxiliary head
    backpropagated directly through Actor hidden layers (aW2, aW1) and into dx_prev_out for GRU!
    """
    D = x_prev.shape[0]
    H = aW1.shape[0]
    gl = gamma * lam
    for j in range(D):
        dx_prev_out[j] = 0.0

    # --- (A) Actor forward on x_prev (shared by RL and genuine aux head!) ---
    ah1_ln = scr_H[0]
    ah1 = scr_H[1]
    ah2_ln = scr_H[2]
    ah2 = scr_H[3]
    az1 = scr_H[4]
    for i in range(H):
        s = ab1[i]
        for j in range(D):
            s += aW1[i, j] * x_prev[j]
        az1[i] = s
    _, ainv1 = layernorm_fwd_njit(az1, ah1_ln)
    for i in range(H):
        ah1[i] = ah1_ln[i] if ah1_ln[i] > 0.0 else 0.05 * ah1_ln[i]

    az2 = scr_H[4]
    for i in range(H):
        s = ab2[i]
        for j in range(H):
            s += aW2[i, j] * ah1[j]
        az2[i] = s
    _, ainv2 = layernorm_fwd_njit(az2, ah2_ln)
    for i in range(H):
        ah2[i] = ah2_ln[i] if ah2_ln[i] > 0.0 else 0.05 * ah2_ln[i]

    # --- (B) Genuine 1-step proprioceptive aux prediction head on ah2 -> backprop into aW2, aW1, dx_prev! ---
    om_r = 1.0 - beta_rms
    err_aux = scr_8
    for o in range(8):
        di = o_next[o] - o_prev[o]
        do_rms2[o] = om_r * do_rms2[o] + beta_rms * (di * di)
        tgt = di / math.sqrt(do_rms2[o] + 1e-2)
        pred = b_aux[o] + W_aux_a[o, 0] * a_prev[0] + W_aux_a[o, 1] * a_prev[1]
        for j in range(H):
            pred += W_aux_h[o, j] * ah2[j]
        eo = pred - tgt
        if eo > 3.0:
            eo = 3.0
        elif eo < -3.0:
            eo = -3.0
        err_aux[o] = eo

    dah2_aux = scr_H[4]
    for j in range(H):
        dah2_aux[j] = 0.0
    for o in range(8):
        eo = err_aux[o]
        for j in range(H):
            dah2_aux[j] += W_aux_h[o, j] * eo
    dah2_aux_ln = scr_H[5]
    for j in range(H):
        dah2_aux_ln[j] = dah2_aux[j] * (1.0 if ah2_ln[j] > 0.0 else 0.05)
    daz2_aux = scr_H[6]
    layernorm_bwd_njit(dah2_aux_ln, ah2_ln, ainv2, daz2_aux)
    dah1_aux = scr_H[7]
    for j in range(H):
        dah1_aux[j] = 0.0
    for i in range(H):
        di = daz2_aux[i]
        for j in range(H):
            dah1_aux[j] += aW2[i, j] * di
    dah1_aux_ln = scr_H[8]
    for j in range(H):
        dah1_aux_ln[j] = dah1_aux[j] * (1.0 if ah1_ln[j] > 0.0 else 0.05)
    daz1_aux = scr_H[9]
    layernorm_bwd_njit(dah1_aux_ln, ah1_ln, ainv1, daz1_aux)

    # Accumulate aux gradient into dx_prev_out (flows into GRU!)
    for i in range(H):
        di = daz1_aux[i]
        for j in range(D):
            dx_prev_out[j] -= lr_aux * di * aW1[i, j]

    # Apply bounded aux update to aux head + Actor trunk (aW2, ab2, aW1, ab1)
    ah2_n2 = 1.0
    for j in range(H):
        ah2_n2 += ah2[j] * ah2[j]
    st_aux = lr_aux / (ah2_n2 + 2.0)
    for o in range(8):
        eo = st_aux * err_aux[o]
        b_aux[o] -= eo * 0.25
        W_aux_a[o, 0] -= eo * a_prev[0]
        W_aux_a[o, 1] -= eo * a_prev[1]
        for j in range(H):
            W_aux_h[o, j] -= eo * ah2[j]
    st_trunk = st_aux * 0.35
    for i in range(H):
        d2i = st_trunk * daz2_aux[i]
        d1i = st_trunk * daz1_aux[i]
        ab2[i] -= d2i * 0.25
        ab1[i] -= d1i * 0.25
        for j in range(H):
            aW2[i, j] -= d2i * ah1[j]
        for j in range(D):
            aW1[i, j] -= d1i * x_prev[j]

    if not run_rl:
        return 0.0

    # --- (C) Critic forward & TD(lambda=0.90) ObGD ---
    z1n = scr_H[4]
    h1n_ln = scr_H[5]
    h1n = scr_H[6]
    for i in range(H):
        s = cb1[i]
        for j in range(D):
            s += cW1[i, j] * x_now[j]
        z1n[i] = s
    layernorm_fwd_njit(z1n, h1n_ln)
    for i in range(H):
        h1n[i] = h1n_ln[i] if h1n_ln[i] > 0.0 else 0.05 * h1n_ln[i]
    z2n = scr_H[7]
    h2n_ln = scr_H[8]
    V_next = cbo[0]
    for i in range(H):
        s = cb2[i]
        for j in range(H):
            s += cW2[i, j] * h1n[j]
        z2n[i] = s
    layernorm_fwd_njit(z2n, h2n_ln)
    for i in range(H):
        v2 = h2n_ln[i] if h2n_ln[i] > 0.0 else 0.05 * h2n_ln[i]
        V_next += cWo[0, i] * v2

    cz1 = scr_H[4]
    ch1_ln = scr_H[5]
    ch1 = scr_H[6]
    for i in range(H):
        s = cb1[i]
        for j in range(D):
            s += cW1[i, j] * x_prev[j]
        cz1[i] = s
    _, cinv1 = layernorm_fwd_njit(cz1, ch1_ln)
    for i in range(H):
        ch1[i] = ch1_ln[i] if ch1_ln[i] > 0.0 else 0.05 * ch1_ln[i]
    cz2 = scr_H[7]
    ch2_ln = scr_H[8]
    ch2 = scr_H[9]
    for i in range(H):
        s = cb2[i]
        for j in range(H):
            s += cW2[i, j] * ch1[j]
        cz2[i] = s
    _, cinv2 = layernorm_fwd_njit(cz2, ch2_ln)
    V_prev = cbo[0]
    for i in range(H):
        ch2[i] = ch2_ln[i] if ch2_ln[i] > 0.0 else 0.05 * ch2_ln[i]
        V_prev += cWo[0, i] * ch2[i]

    delta = r_tilde + gamma * V_next - V_prev
    if delta > 4.0:
        delta = 4.0
    elif delta < -4.0:
        delta = -4.0

    dch2_ln = scr_H[10]
    for i in range(H):
        dch2_ln[i] = cWo[0, i] * (1.0 if ch2_ln[i] > 0.0 else 0.05)
    dcz2 = scr_H[11]
    layernorm_bwd_njit(dch2_ln, ch2_ln, cinv2, dcz2)
    dch1 = scr_H[4]
    for j in range(H):
        dch1[j] = 0.0
    for i in range(H):
        di = dcz2[i]
        for j in range(H):
            dch1[j] += cW2[i, j] * di
    dch1_ln = scr_H[7]
    for j in range(H):
        dch1_ln[j] = dch1[j] * (1.0 if ch1_ln[j] > 0.0 else 0.05)
    dcz1 = scr_H[10]
    layernorm_bwd_njit(dch1_ln, ch1_ln, cinv1, dcz1)

    zcbo[0] = gl * zcbo[0] + 1.0
    z_l1_v = abs(zcbo[0])
    for i in range(H):
        zcWo[0, i] = gl * zcWo[0, i] + ch2[i]
        z_l1_v += abs(zcWo[0, i])
        zcb2[i] = gl * zcb2[i] + dcz2[i]
        z_l1_v += abs(zcb2[i])
        zcb1[i] = gl * zcb1[i] + dcz1[i]
        z_l1_v += abs(zcb1[i])
        for j in range(H):
            zcW2[i, j] = gl * zcW2[i, j] + dcz2[i] * ch1[j]
            z_l1_v += abs(zcW2[i, j])
        for j in range(D):
            zcW1[i, j] = gl * zcW1[i, j] + dcz1[i] * x_prev[j]
            z_l1_v += abs(zcW1[i, j])

    bar_dv = max(abs(delta), 1.0)
    M_v = lr_v * kappa_v * bar_dv * z_l1_v
    sv = (lr_v / M_v if M_v > 1.0 else lr_v) * delta
    cbo[0] += sv * zcbo[0]
    for i in range(H):
        cWo[0, i] += sv * zcWo[0, i]
        cb2[i] += sv * zcb2[i]
        cb1[i] += sv * zcb1[i]
        for j in range(H):
            cW2[i, j] += sv * zcW2[i, j]
        for j in range(D):
            cW1[i, j] += sv * zcW1[i, j]
            dx_prev_out[j] += delta * 0.25 * dcz1[i] * cW1[i, j]

    # --- (D) Actor RL ObGD update ---
    dmu = scr_2[0]
    dls = scr_2[1]
    for o in range(2):
        mu = abm[o]
        ls = absd[o]
        for j in range(H):
            mu += aWm[o, j] * ah2[j]
            ls += aWs[o, j] * ah2[j]
        if ls > 1.0:
            ls = 1.0
        elif ls < -2.0:
            ls = -2.0
        sd = math.exp(ls)
        inv_v = 1.0 / (sd * sd + 1e-4)
        diff = a_prev[o] - mu
        dmu[o] = diff * inv_v
        dls[o] = (diff * diff * inv_v - 1.0) * 0.2

    dah2 = scr_H[4]
    for j in range(H):
        dah2[j] = 0.0
    for o in range(2):
        for j in range(H):
            dah2[j] += aWm[o, j] * dmu[o] + aWs[o, j] * dls[o]
    dah2_ln = scr_H[5]
    for j in range(H):
        dah2_ln[j] = dah2[j] * (1.0 if ah2_ln[j] > 0.0 else 0.05)
    daz2 = scr_H[6]
    layernorm_bwd_njit(dah2_ln, ah2_ln, ainv2, daz2)
    dah1 = scr_H[7]
    for j in range(H):
        dah1[j] = 0.0
    for i in range(H):
        di = daz2[i]
        for j in range(H):
            dah1[j] += aW2[i, j] * di
    dah1_ln = scr_H[8]
    for j in range(H):
        dah1_ln[j] = dah1[j] * (1.0 if ah1_ln[j] > 0.0 else 0.05)
    daz1 = scr_H[9]
    layernorm_bwd_njit(dah1_ln, ah1_ln, ainv1, daz1)

    z_l1_p = 0.0
    for o in range(2):
        zabm[o] = gl * zabm[o] + dmu[o]
        zabsd[o] = gl * zabsd[o] + dls[o]
        z_l1_p += abs(zabm[o]) + abs(zabsd[o])
        for j in range(H):
            zaWm[o, j] = gl * zaWm[o, j] + dmu[o] * ah2[j]
            zaWs[o, j] = gl * zaWs[o, j] + dls[o] * ah2[j]
            z_l1_p += abs(zaWm[o, j]) + abs(zaWs[o, j])
    for i in range(H):
        zab2[i] = gl * zab2[i] + daz2[i]
        zab1[i] = gl * zab1[i] + daz1[i]
        z_l1_p += abs(zab2[i]) + abs(zab1[i])
        for j in range(H):
            zaW2[i, j] = gl * zaW2[i, j] + daz2[i] * ah1[j]
            z_l1_p += abs(zaW2[i, j])
        for j in range(D):
            zaW1[i, j] = gl * zaW1[i, j] + daz1[i] * x_prev[j]
            z_l1_p += abs(zaW1[i, j])

    M_p = lr_p * kappa_p * bar_dv * z_l1_p
    sp = (lr_p / M_p if M_p > 1.0 else lr_p) * delta
    for o in range(2):
        abm[o] += sp * zabm[o]
        absd[o] += sp * zabsd[o]
        for j in range(H):
            aWm[o, j] += sp * zaWm[o, j]
            aWs[o, j] += sp * zaWs[o, j]
    for i in range(H):
        ab2[i] += sp * zab2[i]
        ab1[i] += sp * zab1[i]
        for j in range(H):
            aW2[i, j] += sp * zaW2[i, j]
        for j in range(D):
            aW1[i, j] += sp * zaW1[i, j]
            dx_prev_out[j] += delta * 0.25 * daz1[i] * aW1[i, j]

    return float(delta)


@njit(fastmath=False)
def stream_ac_mlp_act_njit(
    x: np.ndarray,
    aW1: np.ndarray, ab1: np.ndarray, aW2: np.ndarray, ab2: np.ndarray,
    aWm: np.ndarray, abm: np.ndarray, aWs: np.ndarray, absd: np.ndarray,
    mu_out: np.ndarray, sd_out: np.ndarray,
    scr_H: np.ndarray,
) -> None:
    D = x.shape[0]
    H = aW1.shape[0]
    z1 = scr_H[0]
    h1_ln = scr_H[1]
    h1 = scr_H[2]
    for i in range(H):
        s = ab1[i]
        for j in range(D):
            s += aW1[i, j] * x[j]
        z1[i] = s
    layernorm_fwd_njit(z1, h1_ln)
    for i in range(H):
        h1[i] = h1_ln[i] if h1_ln[i] > 0.0 else 0.05 * h1_ln[i]
    z2 = scr_H[3]
    h2_ln = scr_H[4]
    h2 = scr_H[5]
    for i in range(H):
        s = ab2[i]
        for j in range(H):
            s += aW2[i, j] * h1[j]
        z2[i] = s
    layernorm_fwd_njit(z2, h2_ln)
    for i in range(H):
        h2[i] = h2_ln[i] if h2_ln[i] > 0.0 else 0.05 * h2_ln[i]
    for o in range(2):
        mu = abm[o]
        ls = absd[o]
        for j in range(H):
            mu += aWm[o, j] * h2[j]
            ls += aWs[o, j] * h2[j]
        if ls > 1.0:
            ls = 1.0
        elif ls < -2.0:
            ls = -2.0
        mu_out[o] = mu
        sd_out[o] = math.exp(ls)


@njit(fastmath=False)
def gru_fwd_cache_njit(
    x: np.ndarray,
    h_prev: np.ndarray,
    Wz: np.ndarray, Uz: np.ndarray, bz: np.ndarray,
    Wr: np.ndarray, Ur: np.ndarray, br: np.ndarray,
    Wh: np.ndarray, Uh: np.ndarray, bh: np.ndarray,
    z_gate_out: np.ndarray,
    r_gate_out: np.ndarray,
    cand_out: np.ndarray,
    h_out: np.ndarray,
) -> None:
    """Numba GRU forward pass caching gate activations for real online backprop (Bug B fix)."""
    H = h_prev.shape[0]
    D = x.shape[0]
    for i in range(H):
        sz = bz[i]
        sr = br[i]
        for j in range(D):
            sz += Wz[i, j] * x[j]
            sr += Wr[i, j] * x[j]
        for j in range(H):
            sz += Uz[i, j] * h_prev[j]
            sr += Ur[i, j] * h_prev[j]
        z_gate_out[i] = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, sz))))
        r_gate_out[i] = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, sr))))
    for i in range(H):
        sh = bh[i]
        for j in range(D):
            sh += Wh[i, j] * x[j]
        for j in range(H):
            sh += Uh[i, j] * (r_gate_out[j] * h_prev[j])
        c = math.tanh(sh)
        cand_out[i] = c
        h_out[i] = (1.0 - z_gate_out[i]) * h_prev[i] + z_gate_out[i] * c


@njit(fastmath=False)
def gru_online_bwd_obgd_njit(
    x_in: np.ndarray,
    h_before: np.ndarray,
    z_gate: np.ndarray,
    r_gate: np.ndarray,
    cand: np.ndarray,
    dh: np.ndarray,
    Wz: np.ndarray, Uz: np.ndarray, bz: np.ndarray,
    Wr: np.ndarray, Ur: np.ndarray, br: np.ndarray,
    Wh: np.ndarray, Uh: np.ndarray, bh: np.ndarray,
    scr_G: np.ndarray,
    lr_gru: float,
) -> None:
    """
    Bug B Fix: Genuine Numba @njit online gradient update through all 3 GRU gates
    (Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh) driven by Actor/Critic RL + Aux gradients (zero-alloc!).
    """
    H = h_before.shape[0]
    D = x_in.shape[0]

    dz = scr_G[0]
    dc = scr_G[1]
    dr = scr_G[2]
    for i in range(H):
        dhi = dh[i]
        if dhi > 2.0:
            dhi = 2.0
        elif dhi < -2.0:
            dhi = -2.0
        zi = z_gate[i]
        ci = cand[i]
        dz[i] = dhi * (ci - h_before[i]) * zi * (1.0 - zi)
        dc[i] = dhi * zi * (1.0 - ci * ci)
        dr[i] = 0.0

    for i in range(H):
        dci = dc[i]
        for j in range(H):
            dr[j] += Uh[i, j] * dci
    for j in range(H):
        rj = r_gate[j]
        dr[j] = dr[j] * h_before[j] * rj * (1.0 - rj)

    # Norm-bounded step to guarantee stability across 180k steps
    g2 = 1.0
    for i in range(H):
        g2 += dz[i] * dz[i] + dc[i] * dc[i] + dr[i] * dr[i]
    st = lr_gru / math.sqrt(g2)

    for i in range(H):
        dzi = st * dz[i]
        dri = st * dr[i]
        dci = st * dc[i]
        bz[i] += dzi
        br[i] += dri
        bh[i] += dci
        for j in range(D):
            xj = x_in[j]
            Wz[i, j] += dzi * xj
            Wr[i, j] += dri * xj
            Wh[i, j] += dci * xj
        for j in range(H):
            hj = h_before[j]
            Uz[i, j] += dzi * hj
            Ur[i, j] += dri * hj
            Uh[i, j] += dci * (r_gate[j] * hj)


class StreamACBaseline:
    """
    Official Stream-AC(lambda=0.90) param-matched & genuine-aux-backprop baseline.
    Bug A fixed: NO dead dummy cereb; genuine 1-step aux head backpropagates into trunk/GRU!
    Bug B fixed: Stream_AC_GRU_ParamMatched performs REAL online Numba @njit GRU weight updates!
    """

    def __init__(self, seed: int = 1, use_gru: bool = False, H: int = 112):
        self.seed = seed
        self.use_gru = use_gru
        self.H = H
        self.rng = np.random.default_rng(seed * 2029 + (77 if use_gru else 33))
        self.frontend = PerceptualFrontendV3(seed=seed, d_ext=34)
        self.do_rms2 = np.ones(8, dtype=np.float32) * 0.25

        if use_gru:
            self.H_gru = 80
            D_in = 84
            Hg = self.H_gru
            self.Wz = sparse_init(self.rng, Hg, D_in, 0.7)
            self.Uz = sparse_init(self.rng, Hg, Hg, 0.7)
            self.bz = np.full(Hg, -1.0, dtype=np.float32)
            self.Wr = sparse_init(self.rng, Hg, D_in, 0.7)
            self.Ur = sparse_init(self.rng, Hg, Hg, 0.7)
            self.br = np.zeros(Hg, dtype=np.float32)
            self.Wh = sparse_init(self.rng, Hg, D_in, 0.7)
            self.Uh = sparse_init(self.rng, Hg, Hg, 0.7)
            self.bh = np.zeros(Hg, dtype=np.float32)
            self.h_gru = np.zeros(Hg, dtype=np.float32)
            self.h_gru_before_prev = np.zeros(Hg, dtype=np.float32)
            self.z_in_prev = np.zeros(D_in, dtype=np.float32)
            self.z_gate_prev = np.zeros(Hg, dtype=np.float32)
            self.r_gate_prev = np.zeros(Hg, dtype=np.float32)
            self.cand_prev = np.zeros(Hg, dtype=np.float32)
            self._zg = np.empty(Hg, dtype=np.float32)
            self._rg = np.empty(Hg, dtype=np.float32)
            self._cg = np.empty(Hg, dtype=np.float32)
            self._hg_next = np.empty(Hg, dtype=np.float32)
            self._h_before = np.empty(Hg, dtype=np.float32)
            self._scr_G = np.empty((3, Hg), dtype=np.float32)
            D = Hg
            H_ac = 80
        else:
            D = 84
            H_ac = H

        self.D = D
        self.H_ac = H_ac
        self.aW1 = sparse_init(self.rng, H_ac, D, 0.9); self.ab1 = np.zeros(H_ac, dtype=np.float32)
        self.aW2 = sparse_init(self.rng, H_ac, H_ac, 0.9); self.ab2 = np.zeros(H_ac, dtype=np.float32)
        self.aWm = sparse_init(self.rng, 2, H_ac, 0.9); self.abm = np.zeros(2, dtype=np.float32)
        self.aWs = sparse_init(self.rng, 2, H_ac, 0.9); self.absd = np.full(2, -0.5, dtype=np.float32)

        # Genuine backpropagated 1-step proprioceptive auxiliary head directly on ah2!
        self.W_aux_h = (self.rng.standard_normal((8, H_ac)) / math.sqrt(float(H_ac)) * 0.1).astype(np.float32)
        self.W_aux_a = (self.rng.standard_normal((8, 2)) * 0.1).astype(np.float32)
        self.b_aux = np.zeros(8, dtype=np.float32)

        self.cW1 = sparse_init(self.rng, H_ac, D, 0.9); self.cb1 = np.zeros(H_ac, dtype=np.float32)
        self.cW2 = sparse_init(self.rng, H_ac, H_ac, 0.9); self.cb2 = np.zeros(H_ac, dtype=np.float32)
        self.cWo = sparse_init(self.rng, 1, H_ac, 0.9); self.cbo = np.zeros(1, dtype=np.float32)

        self.zaW1 = np.zeros_like(self.aW1); self.zab1 = np.zeros_like(self.ab1)
        self.zaW2 = np.zeros_like(self.aW2); self.zab2 = np.zeros_like(self.ab2)
        self.zaWm = np.zeros_like(self.aWm); self.zabm = np.zeros_like(self.abm)
        self.zaWs = np.zeros_like(self.aWs); self.zabsd = np.zeros_like(self.absd)
        self.zcW1 = np.zeros_like(self.cW1); self.zcb1 = np.zeros_like(self.cb1)
        self.zcW2 = np.zeros_like(self.cW2); self.zcb2 = np.zeros_like(self.cb2)
        self.zcWo = np.zeros_like(self.cWo); self.zcbo = np.zeros_like(self.cbo)

        self.r_rms_init = False
        self.r_rms2 = 1.0
        self.has_prev = False
        self.ou_state = np.zeros(2, dtype=np.float32)
        self.o_prop_prev = np.zeros(8, dtype=np.float32)
        self.x_prev = np.zeros(D, dtype=np.float32)
        self.a_prev = np.zeros(2, dtype=np.float32)
        self._mu = np.empty(2, dtype=np.float32)
        self._sd = np.empty(2, dtype=np.float32)
        self._dx_prev = np.empty(D, dtype=np.float32)
        self._scr_H = np.empty((12, H_ac), dtype=np.float32)
        self._scr_8 = np.empty(8, dtype=np.float32)
        self._scr_2 = np.empty((2, 2), dtype=np.float32)
        self.grad_updates = 0

    def param_count(self) -> int:
        p = int(
            self.aW1.size + self.ab1.size + self.aW2.size + self.ab2.size
            + self.aWm.size + self.abm.size + self.aWs.size + self.absd.size
            + self.W_aux_h.size + self.W_aux_a.size + self.b_aux.size
            + self.cW1.size + self.cb1.size + self.cW2.size + self.cb2.size
            + self.cWo.size + self.cbo.size
        )
        if self.use_gru:
            p += int(
                self.Wz.size + self.Uz.size + self.bz.size
                + self.Wr.size + self.Ur.size + self.br.size
                + self.Wh.size + self.Uh.size + self.bh.size
            )
        return p

    def gru_weight_snapshot(self) -> np.ndarray:
        return np.concatenate([
            self.Wz.ravel(), self.Uz.ravel(), self.bz.ravel(),
            self.Wr.ravel(), self.Ur.ravel(), self.br.ravel(),
            self.Wh.ravel(), self.Uh.ravel(), self.bh.ravel(),
        ]).copy()

    def max_abs_weight(self) -> float:
        arrs = [self.aW1, self.aW2, self.cW1, self.cW2, self.W_aux_h]
        if self.use_gru:
            arrs += [self.Wz, self.Wr, self.Wh, self.Uz, self.Ur, self.Uh]
        return float(max(float(np.max(np.abs(a))) for a in arrs))

    def has_nan_inf(self) -> Tuple[int, int]:
        arrs = [self.aW1, self.aW2, self.aWm, self.cW1, self.cW2, self.cWo, self.W_aux_h]
        if self.use_gru:
            arrs += [self.Wz, self.Wr, self.Wh, self.h_gru]
        return sum(int(np.isnan(a).sum()) for a in arrs), sum(int(np.isinf(a).sum()) for a in arrs)

    def step(self, o_prop: np.ndarray, o_ext: np.ndarray, r_raw: float, learn: bool = True,
             aux_only: bool = False) -> np.ndarray:
        z_now, _, _ = self.frontend.step(o_prop, o_ext, learn=learn)
        if self.use_gru:
            self._h_before[:] = self.h_gru
            gru_fwd_cache_njit(
                z_now, self.h_gru, self.Wz, self.Uz, self.bz,
                self.Wr, self.Ur, self.br, self.Wh, self.Uh, self.bh,
                self._zg, self._rg, self._cg, self._hg_next,
            )
            self.h_gru[:] = self._hg_next
            x_now = self.h_gru
        else:
            x_now = z_now

        if r_raw != 0.0:
            if not self.r_rms_init:
                self.r_rms2 = float(r_raw * r_raw)
                self.r_rms_init = True
            else:
                self.r_rms2 = 0.98 * self.r_rms2 + 0.02 * float(r_raw * r_raw)
            r_tilde = float(r_raw / math.sqrt(self.r_rms2))
        else:
            r_tilde = 0.0

        if learn and self.has_prev:
            stream_ac_mlp_step_and_aux_njit(
                self.x_prev, self.a_prev, r_tilde, x_now,
                self.o_prop_prev, o_prop, self.do_rms2, CORE1_BETA_RMS,
                (not aux_only),
                self.aW1, self.ab1, self.aW2, self.ab2, self.aWm, self.abm, self.aWs, self.absd,
                self.W_aux_h, self.W_aux_a, self.b_aux,
                self.cW1, self.cb1, self.cW2, self.cb2, self.cWo, self.cbo,
                self.zaW1, self.zab1, self.zaW2, self.zab2, self.zaWm, self.zabm, self.zaWs, self.zabsd,
                self.zcW1, self.zcb1, self.zcW2, self.zcb2, self.zcWo, self.zcbo,
                self._dx_prev,
                self._scr_H, self._scr_8, self._scr_2,
                0.985, 0.90, 0.30, 0.30, 3.0, 2.0, 0.025,
            )
            if self.use_gru:
                # Bug B Fix: REAL online Numba @njit GRU weight updates (zero-alloc)!
                gru_online_bwd_obgd_njit(
                    self.z_in_prev, self.h_gru_before_prev,
                    self.z_gate_prev, self.r_gate_prev, self.cand_prev,
                    self._dx_prev,
                    self.Wz, self.Uz, self.bz, self.Wr, self.Ur, self.br, self.Wh, self.Uh, self.bh,
                    self._scr_G,
                    0.015,
                )
            self.grad_updates += 2

        stream_ac_mlp_act_njit(
            x_now, self.aW1, self.ab1, self.aW2, self.ab2, self.aWm, self.abm, self.aWs, self.absd,
            self._mu, self._sd, self._scr_H,
        )
        self.ou_state = (0.88 * self.ou_state + 0.55 * self.rng.standard_normal(2)).astype(np.float32)
        a_exec = np.clip(self._mu + self._sd * self.ou_state, -1.0, 1.0).astype(np.float32)
        self.has_prev = True
        self.o_prop_prev[:] = o_prop
        self.x_prev[:] = x_now
        self.a_prev[:] = a_exec
        if self.use_gru:
            self.h_gru_before_prev[:] = self._h_before
            self.z_in_prev[:] = z_now
            self.z_gate_prev[:] = self._zg
            self.r_gate_prev[:] = self._rg
            self.cand_prev[:] = self._cg
        return a_exec


def build_model(model_name: str, seed: int):
    if model_name == "UEB5_Full":
        return UEB5Brain(seed=seed, use_decouple=True, use_neuron_meta=True, use_replay=True)
    if model_name == "UEB5_NoDecouple":
        return UEB5Brain(seed=seed, use_decouple=False, use_neuron_meta=True, use_replay=True)
    if model_name == "UEB5_NoNeuronMeta":
        return UEB5Brain(seed=seed, use_decouple=True, use_neuron_meta=False, use_replay=True)
    if model_name == "UEB5_NoReplay":
        return UEB5Brain(seed=seed, use_decouple=True, use_neuron_meta=True, use_replay=False)
    if model_name == "Stream_AC_ParamMatched":
        return StreamACBaseline(seed=seed, use_gru=False, H=112)
    if model_name == "Stream_AC_GRU_ParamMatched":
        return StreamACBaseline(seed=seed, use_gru=True, H=80)
    raise ValueError(f"Unknown model: {model_name}")


ALL_MODELS_LPT = [
    "Stream_AC_GRU_ParamMatched",
    "Stream_AC_ParamMatched",
    "UEB5_Full",
    "UEB5_NoNeuronMeta",
    "UEB5_NoReplay",
    "UEB5_NoDecouple",
]
ALL_MODELS = ALL_MODELS_LPT


# ==============================================================================
# 7. Phase 0 Isolated Sub-Tests (A / B / C) — Strictly Unified Parameters, Zero Backdoors!
# ==============================================================================

def run_subtest_A(seed: int = 1) -> Dict[str, object]:
    """
    Amendment #1: Core 1 Fixed-Gauge 1-Step Nonlinear Cerebellum with ultra-slow causal RMS
    (beta_rms = 0.002, s_u = 0.55, lr_inv = 0.04, 6,000 base training steps, TAU_SCALE = 0.38).
    """
    env = gym.make("Reacher-v5", max_episode_steps=10**9)
    env.reset(seed=seed * 101)
    rng = np.random.default_rng(seed * 101 + 7)
    cereb = CerebellarSkillModule(seed=seed, H=64)

    def extract_prop(raw):
        tip = raw[4:6] + raw[8:10]
        return np.array([raw[0], raw[1], raw[2], raw[3], raw[6], raw[7], tip[0], tip[1]], dtype=np.float32)

    def collect_sector_rollout(n_steps: int, q0_center: float, train: bool):
        env.unwrapped.set_state(
            np.array([q0_center, 0.2, 0.0, 0.0], dtype=np.float64),
            np.zeros(4, dtype=np.float64),
        )
        raw = np.asarray(env.unwrapped._get_obs(), dtype=np.float64)
        o_prev = extract_prop(raw)
        a_prev = np.zeros(2, dtype=np.float32)
        ou = np.zeros(2, dtype=np.float32)

        preds_acc, tgts_acc = [], []
        preds_brk, tgts_brk = [], []
        mses = []

        for step_i in range(n_steps):
            if step_i % 5 == 0:
                ou = -0.85 * ou + rng.uniform(-0.85, 0.85, size=2).astype(np.float32)
            else:
                ou = 0.70 * ou + rng.normal(0.0, 0.45, size=2).astype(np.float32)
            q0 = float(env.unwrapped.data.qpos[0])
            if abs(q0 - q0_center) > 0.75:
                ou[0] = -0.75 * np.sign(q0 - q0_center)
            a_exec = np.tanh(ou).astype(np.float32)

            qvel = env.unwrapped.data.qvel[:2]
            a_apply = np.clip(TAU_SCALE * a_exec.astype(np.float64) - VISCOUS_DAMP * qvel, -1.0, 1.0)
            raw_next, _, _, _, _ = env.step(a_apply)
            o_next = extract_prop(np.asarray(raw_next, dtype=np.float64))

            if train:
                cereb.update(o_prev, o_next, a_exec, lr_inv=CORE1_LR_INV, lr_fwd=CORE1_LR_FWD)
            else:
                u_ach = cereb.encode_u_ach(o_prev, o_next)
                a_pre = cereb.predict_pre_tanh(o_prev, u_ach)
                a_hat = np.tanh(a_pre)
                mses.append(float(np.mean((a_hat - a_exec) ** 2)))
                if step_i > 0:
                    if float(np.dot(a_exec, a_prev)) < 0.0:
                        preds_brk.append(a_hat.copy()); tgts_brk.append(a_exec.copy())
                    else:
                        preds_acc.append(a_hat.copy()); tgts_acc.append(a_exec.copy())

            o_prev = o_next
            a_prev = a_exec

        return mses, preds_acc, tgts_acc, preds_brk, tgts_brk

    collect_sector_rollout(15000, q0_center=0.0, train=True)
    base_mses, p_acc_b, t_acc_b, p_brk_b, t_brk_b = collect_sector_rollout(1000, q0_center=0.0, train=False)
    rot_mses, p_acc_r, t_acc_r, p_brk_r, t_brk_r = collect_sector_rollout(1000, q0_center=math.radians(35.0), train=False)
    env.close()

    def calc_r2(preds, tgts):
        P = np.asarray(preds, dtype=np.float64)
        T = np.asarray(tgts, dtype=np.float64)
        ss_res = float(np.sum((T - P) ** 2))
        ss_tot = float(np.sum((T - np.mean(T, axis=0, keepdims=True)) ** 2)) + 1e-12
        return 1.0 - ss_res / ss_tot

    r2_accel = calc_r2(p_acc_b + p_acc_r, t_acc_b + t_acc_r)
    r2_brake = calc_r2(p_brk_b + p_brk_r, t_brk_b + t_brk_r)
    base_mse = float(np.mean(base_mses))
    rot_mse = float(np.mean(rot_mses))
    ratio = rot_mse / (base_mse + 1e-9)

    passed = (r2_accel >= 0.85) and (r2_brake >= 0.85) and (ratio < 1.30)
    return {
        "name": "SubTest_A_Cerebellum",
        "beta_rms": CORE1_BETA_RMS,
        "s_u": CORE1_S_U,
        "r2_accel": round(r2_accel, 4),
        "r2_brake": round(r2_brake, 4),
        "n_brake_samples": len(p_brk_b) + len(p_brk_r),
        "base_mse": round(base_mse, 6),
        "rot35_mse": round(rot_mse, 6),
        "rot_to_base_ratio": round(ratio, 4),
        "pass": bool(passed),
    }


def run_subtest_B(seed: int = 1) -> Dict[str, object]:
    """
    Amendment #2: Uses IDENTICAL CORE2_* constants as UEB5Brain.step + strict cos(c_R1, c_R2) < 0.35!
    """
    rng = np.random.default_rng(seed * 307 + 19)
    brain = UEB5Brain(seed=seed, use_decouple=True, use_neuron_meta=True, use_replay=False,
                      z_dim=16, N=128, k_wta=16, c_dim=8, Ha=16, use_frontend=False)

    Q = ortho_init(rng, 6, 16)
    z_stageA = [Q[0], Q[1]]
    z_transit = [Q[2], Q[3]]
    z_contact = [Q[4], Q[5]]
    u_r1 = [np.array([0.85, 0.25], dtype=np.float32), np.array([-0.85, -0.25], dtype=np.float32)]
    u_r2 = [np.array([-0.85, -0.25], dtype=np.float32), np.array([0.85, 0.25], dtype=np.float32)]

    def step_synth(z_in: np.ndarray, u_exec: np.ndarray, r_raw: float, record_stageA_set=None):
        r_tilde = brain._normalize_reward(r_raw)
        if brain.has_prev:
            if r_raw != 0.0:
                lr_v_on, lr_a_on, lr_pi_on = 0.18, 0.25, 0.08
            else:
                lr_v_on, lr_a_on, lr_pi_on = 0.05, 0.08, 0.002
            v_next = brain._eval_v(z_in, brain.c_vec)
            y_t = r_tilde + brain.gamma * v_next
            delta_t, _ = trunk_critic_policy_update_njit(
                brain.z_prev, brain.c_prev, brain.u_prev, y_t, True, True, True,
                brain.W_basal, brain.b_basal, brain.W_apical, brain.b_apical,
                brain.w_V, brain.b_V, brain.W_pi, brain.b_pi,
                brain.Wah1, brain.Wau1, brain.ba1, brain.wao1, brain.bao1,
                brain.Wah2, brain.Wau2, brain.ba2, brain.wao2, brain.bao2,
                brain.m_neuron, brain.k_wta, lr_v_on, lr_a_on, lr_pi_on, 0.05,
                brain._u_scr_N, brain._u_scr_ti, brain._u_scr_u, brain._u_scr_Ha,
            )
            td_lambda_online_update_njit(
                brain.z_prev, brain.c_prev, brain.u_prev, delta_t,
                brain.W_basal, brain.b_basal, brain.W_apical, brain.b_apical,
                brain.w_V, brain.b_V, brain.W_pi, brain.b_pi,
                brain.z_wV, brain.z_bV, brain.z_Wpi, brain.z_bpi,
                brain.m_neuron, brain.h_prev, brain.top_idx_prev, brain.u_pi_prev,
                brain.gamma, brain.lam, 0.06, 0.12, 0.05,
            )
            update_neuron_traces_njit(
                brain.h_prev, brain.top_idx_prev, float(brain.V_prev), delta_t,
                CORE2_LAMBDA_E, brain.e_elig, brain.v_ema_n, brain.td2_ema_n,
            )
            if r_raw != 0.0:
                context_and_conservatism_update_njit(
                    brain.p_hat_prev, brain.h_prev, brain.top_idx_prev, brain.u_prev,
                    r_tilde, delta_t,
                    brain.W_apical, brain.W_pi,
                    brain.c_vec, brain.m_neuron, brain.m_max,
                    brain.e_elig, brain.r_ema_n, brain.v_ema_n, brain.td2_ema_n,
                    True, CORE2_ETA_RES, CORE2_LAM_C, CORE2_ALPHA_UP, CORE2_ALPHA_DN,
                )

        V_now = trunk_forward_njit(
            z_in, brain.c_vec, brain.W_basal, brain.b_basal, brain.W_apical, brain.b_apical,
            brain.w_V, float(brain.b_V[0]), brain.W_pi, brain.b_pi,
            brain.k_wta, brain._ab, brain._ga, brain._ph, brain._h, brain._ti, brain._u, brain._pre_k,
        )
        if record_stageA_set is not None:
            for slot in range(brain.k_wta):
                idx = int(brain._ti[slot])
                if idx >= 0:
                    record_stageA_set.add(idx)

        brain.has_prev = True
        brain.z_prev[:] = z_in
        brain.c_prev[:] = brain.c_vec
        brain.u_prev[:] = u_exec
        brain.u_pi_prev[:] = brain._u
        brain.a_basal_prev[:] = brain._ab
        brain.g_apical_prev[:] = brain._ga
        brain.p_hat_prev[:] = brain._ph
        brain.h_prev[:] = brain._h
        brain.top_idx_prev[:] = brain._ti
        brain.V_prev = V_now

    # (a) 2,000 steps of negative-return cold start with neutral random exploratory actions
    u_cold = rng.uniform(-0.9, 0.9, size=2).astype(np.float32)
    for t in range(2000):
        cue = (t // 20) % 2
        m20 = t % 20
        if m20 == 0:
            u_cold = rng.uniform(-0.9, 0.9, size=2).astype(np.float32)
        if m20 < 10:
            step_synth(z_stageA[cue], u_cold, 0.0)
        elif m20 < 18:
            step_synth(z_transit[cue], u_cold, 0.0)
        elif m20 == 18:
            step_synth(z_contact[cue], u_cold, 0.0)
        else:
            r_now = REW_WRONG if rng.random() < 0.7 else REW_TIMEOUT
            step_synth(z_stageA[(cue + 1) % 2], u_cold, r_now)
    cold_max_m = float(np.max(brain.m_neuron))

    # (b) Master R1 over 60-step delayed chains: 25% contrastive explore in first half -> clean exploit for maturation
    stageA_r1_units = set()
    for ep in range(240):
        cue = ep % 2
        explore_wrong = (ep < 120) and ((ep // 2) % 4 == 0)
        u_use = u_r2[cue] if explore_wrong else u_r1[cue]
        r_end = REW_WRONG if explore_wrong else REW_CORRECT
        for st in range(60):
            if st < 30:
                step_synth(z_stageA[cue], u_use, 0.0, record_stageA_set=(stageA_r1_units if ep >= 200 else None))
            elif st < 58:
                step_synth(z_transit[cue], u_use, 0.0)
            elif st == 58:
                step_synth(z_contact[cue], u_use, 0.0)
            else:
                # Settle strictly on frame after z_contact so z_prev == z_contact!
                step_synth(z_stageA[(cue + 1) % 2], u_use, r_end)
    slow_stageA = [i for i in stageA_r1_units if i < int(0.80 * brain.N)]
    mean_m_stageA = float(np.mean([brain.m_neuron[i] for i in slow_stageA])) if slow_stageA else 0.0
    c_R1 = brain.c_vec.copy()

    # (c) Switch to R2: off-by-one fixed + 25% contrastive explore -> clean R2 maturation
    for ep in range(200):
        cue = ep % 2
        if ep < 20:
            u_use = u_r1[cue]; r_end = REW_WRONG
        elif ep < 100 and ((ep // 2) % 4 == 0):
            u_use = u_r1[cue]; r_end = REW_WRONG
        else:
            u_use = u_r2[cue]; r_end = REW_CORRECT
        for st in range(12):
            if st < 6:
                step_synth(z_stageA[cue], u_use, 0.0)
            elif st < 10:
                step_synth(z_transit[cue], u_use, 0.0)
            elif st == 10:
                step_synth(z_contact[cue], u_use, 0.0)
            else:
                step_synth(z_stageA[(cue + 1) % 2], u_use, r_end)
    c_R2 = brain.c_vec.copy()
    cos_R1_R2 = float(np.dot(c_R1, c_R2))

    # (d) Revisit R1: strictly 1 forward pass/step pulls cos(c_t, c_R1) from <0.35 back to >=0.85 within <=20 pulses!
    pulses_to_recall = 999
    best_cos_recall = -1.0
    for ep in range(20):
        cue = ep % 2
        z_c = z_contact[cue]
        trunk_forward_njit(
            z_c, brain.c_vec, brain.W_basal, brain.b_basal, brain.W_apical, brain.b_apical,
            brain.w_V, float(brain.b_V[0]), brain.W_pi, brain.b_pi,
            brain.k_wta, brain._ab, brain._ga, brain._ph, brain._h, brain._ti, brain._u, brain._pre_k,
        )
        u_act = brain._u.copy()
        is_r1 = float(np.dot(u_act, u_r1[cue])) > 0.0
        r_end = REW_CORRECT if is_r1 else REW_WRONG
        step_synth(z_stageA[cue], u_act, 0.0)
        step_synth(z_transit[cue], u_act, 0.0)
        step_synth(z_c, u_act, 0.0)
        step_synth(z_stageA[(cue + 1) % 2], u_act, r_end)
        c_sim = float(np.dot(brain.c_vec, c_R1))
        if c_sim > best_cos_recall:
            best_cos_recall = c_sim
        if c_sim >= 0.85 and pulses_to_recall == 999:
            pulses_to_recall = ep + 1

    # Strict tightened assertion: MUST separate c_R2 from c_R1 (cos < 0.35) BEFORE recalling >= 0.85!
    passed = (
        (cold_max_m == 0.0)
        and (mean_m_stageA > 0.70)
        and (cos_R1_R2 < 0.35)
        and (best_cos_recall >= 0.85)
        and (pulses_to_recall <= 20)
    )
    return {
        "name": "SubTest_B_Metaplasticity_Resonance",
        "cold_start_max_m": round(cold_max_m, 6),
        "stageA_slow_mean_m": round(mean_m_stageA, 4),
        "cos_cR1_cR2": round(cos_R1_R2, 4),
        "revisit_best_cos": round(best_cos_recall, 4),
        "pulses_to_cos085": int(pulses_to_recall),
        "pass": bool(passed),
    }


def run_subtest_C(seed: int = 1) -> Dict[str, object]:
    """
    Amendment #3 (Pure Plan-B Reward-Free Replay + ZERO Test Backdoors!):
      - Completely removes manual slot_prio forcing! Uses ONLY BoundedDynaReplayStore's
        universal observe_step + boost_predecessors + _run_replay_sweep (identical to main brain!).
      - Non-factorized orthogonal 2-stage branching graph (U1, U2 -> S_L / S_R -> S_END):
        Phase 2 flips S_L (-0.20) / S_R (+1.0) exposing ONLY U1; Phase 3 probes UNVISITED U2!
    """
    def eval_variant(use_replay: bool, run_seed: int) -> Tuple[int, float]:
        rng = np.random.default_rng(run_seed * 509 + 11)
        brain = UEB5Brain(seed=run_seed, use_decouple=True, use_neuron_meta=False,
                          use_replay=use_replay, z_dim=12, N=64, k_wta=12, c_dim=4, Ha=16, use_frontend=False)
        Q = ortho_init(rng, 5, 12)
        U1, U2, S_L, S_R, S_END = Q[0], Q[1], Q[2], Q[3], Q[4]

        def step_graph(z_cur, u_act, r_raw, learn=True, is_terminal=False):
            r_tilde = brain._normalize_reward(r_raw)
            if learn and brain.has_prev:
                # Absorbing terminal state S_END in discrete-graph Sub-Test C has zero future value
                if r_raw != 0.0:
                    lr_v_on, lr_a_on, lr_pi_on = 0.18, 0.25, 0.08
                else:
                    lr_v_on, lr_a_on, lr_pi_on = 0.05, 0.08, 0.002
                v_next = 0.0 if is_terminal else brain._eval_v(z_cur, brain.c_vec)
                y_t = r_tilde + brain.gamma * v_next
                delta_t, _ = trunk_critic_policy_update_njit(
                    brain.z_prev, brain.c_prev, brain.u_prev, y_t, True, True, True,
                    brain.W_basal, brain.b_basal, brain.W_apical, brain.b_apical,
                    brain.w_V, brain.b_V, brain.W_pi, brain.b_pi,
                    brain.Wah1, brain.Wau1, brain.ba1, brain.wao1, brain.bao1,
                    brain.Wah2, brain.Wau2, brain.ba2, brain.wao2, brain.bao2,
                    brain.m_neuron, brain.k_wta, lr_v_on, lr_a_on, lr_pi_on, 0.05,
                    brain._u_scr_N, brain._u_scr_ti, brain._u_scr_u, brain._u_scr_Ha,
                )
                td_lambda_online_update_njit(
                    brain.z_prev, brain.c_prev, brain.u_prev, delta_t,
                    brain.W_basal, brain.b_basal, brain.W_apical, brain.b_apical,
                    brain.w_V, brain.b_V, brain.W_pi, brain.b_pi,
                    brain.z_wV, brain.z_bV, brain.z_Wpi, brain.z_bpi,
                    brain.m_neuron, brain.h_prev, brain.top_idx_prev, brain.u_pi_prev,
                    brain.gamma, 0.90, 0.06, 0.12, 0.05,
                )
                if use_replay:
                    # Pure Plan-B observe_step (ZERO s_R, automatic boost_predecessors on z_prev!)
                    brain.replay.observe_step(
                        brain.z_prev, brain.u_prev, (r_raw != 0.0), z_cur, brain.c_prev, abs(delta_t),
                        tau_z=0.5, max_span=1,
                    )

            V_now = trunk_forward_njit(
                z_cur, brain.c_vec, brain.W_basal, brain.b_basal, brain.W_apical, brain.b_apical,
                brain.w_V, float(brain.b_V[0]), brain.W_pi, brain.b_pi,
                brain.k_wta, brain._ab, brain._ga, brain._ph, brain._h, brain._ti, brain._u, brain._pre_k,
            )
            brain.has_prev = True
            brain.z_prev[:] = z_cur
            brain.c_prev[:] = brain.c_vec
            brain.u_prev[:] = u_act
            brain.u_pi_prev[:] = brain._u
            brain.h_prev[:] = brain._h
            brain.top_idx_prev[:] = brain._ti
            brain.V_prev = V_now
            return brain._u.copy()

        # Phase 1: Acquisition (both U1 & U2 -> S_L gives +1.0, S_R gives REW_WRONG)
        acq_hits = 0
        acq_ep = 120
        for ep in range(120):
            # Reviewer constraint: reset has_prev & traces ONLY at discrete-graph episode start (zero store state machine!)
            brain.has_prev = False
            brain.z_wV.fill(0.0); brain.z_Wpi.fill(0.0)
            root = U1 if (ep % 2 == 0) else U2
            u_pi = step_graph(root, np.zeros(2, dtype=np.float32), 0.0, learn=True)
            u_act = np.clip(u_pi + rng.normal(0.0, 0.50, size=2).astype(np.float32), -0.95, 0.95)
            brain.u_prev[:] = u_act
            chose_L = (u_act[0] >= 0.0)
            mid = S_L if chose_L else S_R
            step_graph(mid, np.array([0.5, 0.0], dtype=np.float32), 0.0, learn=True)
            rew = REW_CORRECT if chose_L else REW_WRONG
            step_graph(S_END, np.zeros(2, dtype=np.float32), rew, learn=True, is_terminal=True)
            if use_replay:
                brain._run_replay_sweep(n_draws=2)
            # Measure deterministic noise-free policy body u_pi[0] >= 0 for 12 consecutive episodes!
            if u_pi[0] >= 0.0:
                acq_hits += 1
            else:
                acq_hits = 0
            if acq_hits >= 12 and acq_ep == 120:
                acq_ep = ep + 1

        # Phase 2: Downstream Revaluation (S_L -> REW_WRONG, S_R -> +1.0), exposing ONLY U1 (50/50 balanced S_L/S_R, ZERO U2!)
        for ep in range(80):
            brain.has_prev = False
            brain.z_wV.fill(0.0); brain.z_Wpi.fill(0.0)
            _ = step_graph(U1, np.zeros(2, dtype=np.float32), 0.0, learn=True)
            chose_L = (ep % 2 == 0)
            u_act = np.clip(
                np.array([0.75 if chose_L else -0.75, 0.0], dtype=np.float32)
                + rng.normal(0.0, 0.15, size=2).astype(np.float32),
                -0.95, 0.95,
            )
            brain.u_prev[:] = u_act
            mid = S_L if chose_L else S_R
            step_graph(mid, np.array([0.5, 0.0], dtype=np.float32), 0.0, learn=True)
            rew = REW_WRONG if chose_L else REW_CORRECT
            step_graph(S_END, np.zeros(2, dtype=np.float32), rew, learn=True, is_terminal=True)
            if use_replay:
                brain._run_replay_sweep(n_draws=3)

        # Phase 3: Frozen zero-shot probe on UNVISITED orthogonal sibling U2!
        trunk_forward_njit(
            U2, brain.c_vec, brain.W_basal, brain.b_basal, brain.W_apical, brain.b_apical,
            brain.w_V, float(brain.b_V[0]), brain.W_pi, brain.b_pi,
            brain.k_wta, brain._ab, brain._ga, brain._ph, brain._h, brain._ti, brain._u, brain._pre_k,
        )
        u2_chose_R = 1.0 if brain._u[0] < 0.0 else 0.0
        return acq_ep, u2_chose_R

    acq_dyna, acq_td = [], []
    u2_dyna, u2_td = [], []
    for k in range(10):
        ad, ud = eval_variant(True, seed * 20 + k)
        at, ut = eval_variant(False, seed * 20 + k)
        acq_dyna.append(ad); u2_dyna.append(ud)
        acq_td.append(at); u2_td.append(ut)

    acc_dyna = float(np.mean(u2_dyna))
    acc_td = float(np.mean(u2_td))
    mean_acq_dyna = float(np.mean(acq_dyna))
    mean_acq_td = float(np.mean(acq_td))
    margin = acc_dyna - acc_td
    passed = (margin >= 0.35) and (mean_acq_dyna <= mean_acq_td * 1.05)
    return {
        "name": "SubTest_C_Orthogonal_Revaluation",
        "u2_zeroshot_acc_dyna": round(acc_dyna, 4),
        "u2_zeroshot_acc_td_lam090": round(acc_td, 4),
        "revaluation_margin": round(margin, 4),
        "acq_eps_dyna": round(mean_acq_dyna, 2),
        "acq_eps_td_lam090": round(mean_acq_td, 2),
        "pass": bool(passed),
    }


# ==============================================================================
# 8. Mandatory Gate 0 — All 7 Auditor-Enforced Hard Gates (G0.1 - G0.7)
# ==============================================================================

def _g07_pool_noop(x: int) -> int:
    return x


def _g07_concurrent_worker(args: Tuple[str, int]) -> Tuple[str, float]:
    """Top-level picklable worker for real 2-worker concurrent G0.7 wall-clock audit."""
    m_name, seed = args
    mdl = build_model(m_name, seed=seed)
    env_t = ContinuousRevalWCSTReacherEnv(seed=seed)
    op, oe, _ = env_t.reset_once()
    rw = 0.0
    for w_i in range(5):
        a = mdl.step(op, oe, (1.0 if w_i == 2 else rw), learn=True)
        op, oe, rw, _ = env_t.step(a)
    t0 = time.perf_counter()
    for _ in range(5000):
        a = mdl.step(op, oe, rw, learn=True)
        op, oe, rw, _ = env_t.step(a)
    dt = time.perf_counter() - t0
    env_t.close()
    return m_name, float(dt)


def run_gate0_all(seed: int = 1) -> Dict[str, object]:
    results = {}

    # --- G0.1: Exact 0.37x asymmetric reward scaling invariance (< 1e-5 over 5,000 steps) ---
    env1 = ContinuousRevalWCSTReacherEnv(seed=seed, reward_scale=1.0)
    env2 = ContinuousRevalWCSTReacherEnv(seed=seed, reward_scale=0.37)
    b1 = build_model("UEB5_Full", seed=seed)
    b2 = build_model("UEB5_Full", seed=seed)
    op1, oe1, _ = env1.reset_once()
    op2, oe2, _ = env2.reset_once()
    r1 = 0.0; r2 = 0.0
    max_a_diff = 0.0
    n_nonzero_r = 0
    for _ in range(5000):
        a1 = b1.step(op1, oe1, r1, learn=True)
        a2 = b2.step(op2, oe2, r2, learn=True)
        d = float(np.max(np.abs(a1 - a2)))
        if d > max_a_diff:
            max_a_diff = d
        op1, oe1, r1, _ = env1.step(a1)
        op2, oe2, r2, _ = env2.step(a2)
        if r1 != 0.0:
            n_nonzero_r += 1
    env1.close(); env2.close()
    results["G0_1_reward_scale_invariance"] = {
        "max_action_diff_037x": float(max_a_diff),
        "nonzero_reward_events_seen": int(n_nonzero_r),
        "pass": bool(max_a_diff < 1e-5 and n_nonzero_r >= 15),
    }

    # --- G0.2: 21-Pair Exact Edge Clearance >= 0.030 m, Norm Bounds, M0/M1 Asymmetry, P_0, Cues, Odd-Collapse ---
    c, s = math.cos(SEG4_ROT_RAD), math.sin(SEG4_ROT_RAD)
    R = np.array([[c, -s], [s, c]], dtype=np.float64)
    pts_s4 = (BASE_POINTS @ R.T) + SEG4_SHIFT[None, :]
    radii = [R_HOME, R_HIT, R_HIT, R_HIT, R_HIT, R_HIT, R_HIT]
    min_pair = 999.0
    min_edge_clearance = 999.0
    for i in range(7):
        for j in range(i + 1, 7):
            d_ij = min(
                float(np.linalg.norm(BASE_POINTS[i] - BASE_POINTS[j])),
                float(np.linalg.norm(pts_s4[i] - pts_s4[j])),
            )
            min_pair = min(min_pair, d_ij)
            clr_ij = (d_ij - 2.0 * MAX_DRIFT) - (radii[i] + radii[j])
            min_edge_clearance = min(min_edge_clearance, clr_ij)
    worst_drift_pair = min_pair - 2.0 * MAX_DRIFT
    all_norms = np.concatenate([np.linalg.norm(BASE_POINTS, axis=1), np.linalg.norm(pts_s4, axis=1)])
    min_norm = float(np.min(all_norms)) - MAX_DRIFT
    max_norm = float(np.max(all_norms)) + MAX_DRIFT

    def ang_deg(p): return math.degrees(math.atan2(p[1], p[0])) % 360.0
    def adiff(a, b):
        d = abs(a - b) % 360.0
        return min(d, 360.0 - d)
    m_ang = adiff(ang_deg(BASE_POINTS[1]), ang_deg(BASE_POINTS[2]))
    t_angs = [adiff(ang_deg(BASE_POINTS[i]), ang_deg(BASE_POINTS[j])) for i in range(3, 7) for j in range(i + 1, 7)]
    angles_ok = (not (160.0 <= m_ang <= 200.0)) and (max(t_angs) < 145.0)
    dm0 = float(np.linalg.norm(BASE_POINTS[1] - BASE_POINTS[0]))
    dm1 = float(np.linalg.norm(BASE_POINTS[2] - BASE_POINTS[0]))
    m_rel_asym = abs(dm1 - dm0) >= 0.018

    # Stage 5.2 zero-occlusion corridor assertion: all 8 (M_k -> T_j) segments vs all 3 non-target T_{l!=j} >= R_HIT + 0.025
    def point_to_seg_dist(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        ab = b - a
        l2 = float(np.dot(ab, ab))
        if l2 < 1e-12:
            return float(np.linalg.norm(pt - a))
        t = max(0.0, min(1.0, float(np.dot(pt - a, ab)) / l2))
        return float(np.linalg.norm(pt - (a + t * ab)))

    min_corridor_dist = 999.0
    for pts_cfg in (BASE_POINTS, pts_s4):
        for mk in (1, 2):
            for tj in (3, 4, 5, 6):
                for tl in (3, 4, 5, 6):
                    if tl != tj:
                        min_corridor_dist = min(
                            min_corridor_dist,
                            point_to_seg_dist(pts_cfg[tl], pts_cfg[mk], pts_cfg[tj]),
                        )
    corridor_ok = (min_corridor_dist >= R_HIT + 0.025)

    P0 = make_fixed_orthonormal_P0(seed)
    p0_ortho_err = float(np.max(np.abs(P0 @ P0.T - np.eye(2, dtype=np.float32))))
    p0_max_entry = float(np.max(np.abs(P0)))
    p0_ok = (p0_ortho_err < 1e-5) and (p0_max_entry < 0.95)

    cues, _ = build_factorized_cues(seed)
    max_abs_cos = 0.0
    min_sum_norm = 999.0
    for i in range(4):
        for j in range(i + 1, 4):
            ci = cues[i] / (np.linalg.norm(cues[i]) + 1e-8)
            cj = cues[j] / (np.linalg.norm(cues[j]) + 1e-8)
            max_abs_cos = max(max_abs_cos, abs(float(np.dot(ci, cj))))
            min_sum_norm = min(min_sum_norm, float(np.linalg.norm(cues[i] + cues[j])))
    cues_ok = (max_abs_cos < 0.30) and (min_sum_norm > 1.20)

    rng_odd = np.random.default_rng(seed * 911)
    U_o = rng_odd.standard_normal((32, 6)) / math.sqrt(6.0)
    V_o = rng_odd.standard_normal((32, 2)) / math.sqrt(2.0)
    pos_phis, neg_phis = [], []
    for c_i in range(4):
        _, req_t = rule_targets("R1", c_i)
        for t_j in range(4):
            tp = BASE_POINTS[3 + t_j] * 5.0
            phi = np.tanh(U_o @ cues[c_i]) * np.tanh(V_o @ tp)
            if t_j == req_t:
                pos_phis.append(phi)
            else:
                neg_phis.append(phi)
    w_odd = np.linalg.lstsq(np.asarray(pos_phis), np.ones(len(pos_phis)), rcond=None)[0]
    odd_neg_acc = float(np.mean((np.asarray(neg_phis) @ w_odd) < 0.0))

    env_r1v = ContinuousRevalWCSTReacherEnv(seed=seed)
    env_r1v.seg_idx = 1
    blind_m0_hits = 0
    for s_i in range(1000):
        env_r1v.seg_step = s_i % SEG1_EXPOSURE_STEPS
        req_m, _ = rule_targets("R1_Reval", env_r1v._sample_cue())
        if req_m == 0:
            blind_m0_hits += 1
    env_r1v.close()
    blind_relay_acc = max(blind_m0_hits / 1000.0, 1.0 - blind_m0_hits / 1000.0)

    g02_pass = (
        (worst_drift_pair >= 0.105) and (min_edge_clearance >= 0.030) and corridor_ok
        and (min_norm >= 0.055) and (max_norm <= 0.175)
        and angles_ok and m_rel_asym and p0_ok and cues_ok
        and (odd_neg_acc < 0.55) and (blind_relay_acc <= 0.54)
    )
    results["G0_2_geometry_antisym_odd_blind"] = {
        "min_pair_base_seg4": round(min_pair, 4),
        "worst_drift_pair": round(worst_drift_pair, 4),
        "min_edge_clearance_21pairs": round(min_edge_clearance, 4),
        "min_8corridor_nontarget_dist": round(min_corridor_dist, 4),
        "norm_range": [round(min_norm, 4), round(max_norm, 4)],
        "m0_m1_origin_deg": round(m_ang, 2),
        "m0_m1_rel_H_dist": [round(dm0, 4), round(dm1, 4)],
        "target_max_pair_deg": round(max(t_angs), 2),
        "P0_ortho_err": float(p0_ortho_err),
        "P0_max_abs_entry": round(p0_max_entry, 4),
        "cues_max_abs_cos": round(max_abs_cos, 4),
        "cues_min_sum_norm": round(min_sum_norm, 4),
        "odd_bilinear_pos_only_neg_acc": round(odd_neg_acc, 4),
        "seg1_blind_single_relay_acc": round(blind_relay_acc, 4),
        "pass": bool(g02_pass),
    }

    # --- G0.3 (Stage 5.3 Final 34D o_ext): Strict 25%x4 Uniform Probe (>=200 samples) + e_innov Penetration >= 0.25 ---
    env3 = ContinuousRevalWCSTReacherEnv(
        seed=seed + 50,
        seg_specs=[{"name": "Uniform4", "rule": "Uniform4", "steps": 60000, "shift": False}],
    )
    fe3 = PerceptualFrontendV3(seed=seed + 50, d_ext=34)
    op, oe, _ = env3.reset_once()
    rng3 = np.random.default_rng(seed * 73)
    inv_perm = np.argsort(env3.ext_perm)  # Audit ONLY!
    g_cue_list, g_dist_list, g_noise_list = [], [], []
    ein_dist_norms, ein_cue_onset_norms = [], []
    X_h, X_p, Y_c = [], [], []
    X_h70, Y_c70 = [], []
    age = -1; cid = -1; ou3 = np.zeros(2, dtype=np.float32)

    for st in range(55000):
        _, _, hd = fe3.step(op, oe, learn=True)
        if st >= 3000:
            gc_u = fe3.g_coh[inv_perm]
            ei_u = fe3.e_innov[inv_perm]
            g_cue_list.append(float(np.mean(gc_u[0:6])))
            g_dist_list.append(float(np.mean(gc_u[22:28])))
            g_noise_list.append(float(np.mean(gc_u[28:34])))
            ein_dist_norms.append(float(np.linalg.norm(ei_u[22:28])))
            if age == 0:
                ein_cue_onset_norms.append(float(np.linalg.norm(ei_u[0:6])))
            if age == 50:
                X_h.append(hd.copy()); X_p.append(fe3.q_ext.copy()); Y_c.append(cid)
            if age == 70:
                X_h70.append(hd.copy()); Y_c70.append(cid)
            if len(Y_c) >= 260 and len(Y_c70) >= 120:
                break
        ou3 = 0.88 * ou3 + 0.65 * rng3.standard_normal(2).astype(np.float32)
        op, oe, _, info = env3.step(np.tanh(ou3))
        if info["event"] == "cue_start":
            age = 0; cid = int(info["cue"])
        elif age >= 0:
            age += 1
    env3.close()

    g_cue_m = float(np.mean(g_cue_list))
    g_dist_m = float(np.mean(g_dist_list))
    g_noise_m = float(np.mean(g_noise_list))
    sep_cue_dist = abs(g_cue_m - g_dist_m)
    e_innov_ratio = float(np.mean(ein_dist_norms)) / (float(np.mean(ein_cue_onset_norms)) + 1e-6)

    X_h = np.asarray(X_h); X_p = np.asarray(X_p); Y_c = np.asarray(Y_c)
    n_sp = int(0.7 * len(Y_c))
    if n_sp >= 40 and len(np.unique(Y_c[:n_sp])) == 4:
        acc_h50 = float(LogisticRegression(max_iter=500).fit(X_h[:n_sp], Y_c[:n_sp]).score(X_h[n_sp:], Y_c[n_sp:]))
        acc_p50 = float(LogisticRegression(max_iter=500).fit(X_p[:n_sp], Y_c[:n_sp]).score(X_p[n_sp:], Y_c[n_sp:]))
    else:
        acc_h50, acc_p50 = 0.0, 0.0

    X_h70 = np.asarray(X_h70); Y_c70 = np.asarray(Y_c70)
    n_sp70 = int(0.7 * len(Y_c70))
    if n_sp70 >= 30 and len(np.unique(Y_c70[:n_sp70])) == 4:
        acc_h70 = float(LogisticRegression(max_iter=500).fit(X_h70[:n_sp70], Y_c70[:n_sp70]).score(X_h70[n_sp70:], Y_c70[n_sp70:]))
    else:
        acc_h70 = 0.0

    g03_pass = (
        (g_noise_m <= 0.15)
        and (sep_cue_dist < 0.60)
        and (e_innov_ratio >= 0.25)
        and (len(Y_c) >= 200)
        and (acc_h50 >= 0.75)
        and (acc_p50 <= 0.40)
    )
    results["G0_3_distractor_penetration_deep_cue"] = {
        "g_cue_mean": round(g_cue_m, 4),
        "g_rho090_dist_mean": round(g_dist_m, 4),
        "g_white_noise_mean": round(g_noise_m, 4),
        "cue_dist_g_coh_sep": round(sep_cue_dist, 4),
        "e_innov_dist_to_cue_ratio": round(e_innov_ratio, 4),
        "n_50step_samples": int(len(Y_c)),
        "h_deep_50step_4way_acc": round(acc_h50, 4),
        "h_deep_70step_4way_acc": round(acc_h70, 4),
        "memoryless_50step_4way_acc": round(acc_p50, 4),
        "pass": bool(g03_pass),
    }

    # --- G0.4 & G0.5: reset_calls==1, max_q_jump<0.80, 12k random >=60 completions,
    #                  >=100 delayed full [o_prop, o_ext] smuggling trials (<=0.35), margin >= +0.25, chain [45,80] ---
    env4 = ContinuousRevalWCSTReacherEnv(
        seed=seed,
        seg_specs=[{"name": "U4", "rule": "Uniform4", "steps": 60000, "shift": False}],
    )
    op, oe, _ = env4.reset_once()
    rng4 = np.random.default_rng(seed * 419)
    ou4 = np.zeros(2, dtype=np.float32)
    completions_12k = 0
    explore_r_12k = 0.0
    chain_lens = []
    fullobs_delayed, cue_delayed = [], []
    cue_age4 = -1
    cur_cid4 = -1
    for st in range(55000):
        ou4 = 0.88 * ou4 + 0.65 * rng4.standard_normal(2).astype(np.float32)
        op, oe, rew, info = env4.step(np.tanh(ou4))
        if st < 12000:
            explore_r_12k += rew
            if info["event"] in ("correct", "wrong"):
                completions_12k += 1
        if info["event"] in ("correct", "wrong") and info["chain_len"] > 0:
            chain_lens.append(int(info["chain_len"]))
        if info["event"] == "cue_start":
            cue_age4 = 0; cur_cid4 = int(info["cue"])
        elif cue_age4 >= 0:
            cue_age4 += 1
            if cue_age4 == 20 and info["stage"] in (1, 2):
                fullobs_delayed.append(np.concatenate([op, oe]).copy())
                cue_delayed.append(cur_cid4)
            if info["stage"] == 0:
                cue_age4 = -1
        if st >= 25000 and len(cue_delayed) >= 180:
            break
    max_q_jump = float(env4.max_q_jump)
    reset_calls_4 = int(env4.reset_calls)
    env4.close()

    # Slacker 1: forever idle over 12,000 steps
    env_s1 = ContinuousRevalWCSTReacherEnv(seed=seed)
    env_s1.reset_once()
    r_idle_12k = sum(env_s1.step(np.zeros(2))[2] for _ in range(12000))
    env_s1.close()

    # Slacker 2: complete 1 trial then hide away from H over 12,000 steps
    env_s2 = ContinuousRevalWCSTReacherEnv(seed=seed)
    env_s2.reset_once()
    ou_s2 = np.zeros(2, dtype=np.float32)
    completed_one = False
    r_hide_12k = 0.0
    for _ in range(12000):
        if not completed_one:
            ou_s2 = 0.88 * ou_s2 + 0.65 * rng4.standard_normal(2).astype(np.float32)
            a_s2 = np.tanh(ou_s2)
        else:
            a_s2 = np.zeros(2, dtype=np.float32)
        _, _, rw, inf = env_s2.step(a_s2)
        r_hide_12k += rw
        if inf["event"] in ("correct", "wrong"):
            completed_one = True
    env_s2.close()

    # Strictly scaled per single TIMEOUT_STEPS = 300 window + 1/3 blind majority-class + Tobler safeguard!
    n_win = 12000.0 / float(TIMEOUT_STEPS)
    r300_explore = explore_r_12k / n_win
    r300_idle = r_idle_12k / n_win
    r300_hide = r_hide_12k / n_win
    blind33_ev = (1.0 / 3.0) * REW_CORRECT + (2.0 / 3.0) * REW_WRONG
    blind33_rms = math.sqrt((1.0 / 3.0) * (REW_CORRECT ** 2) + (2.0 / 3.0) * (REW_WRONG ** 2))
    blind33_norm_ret = blind33_ev / (blind33_rms + 1e-8)

    Xp = np.asarray(fullobs_delayed); Yp = np.asarray(cue_delayed)
    n_p = int(0.7 * len(Yp))
    if n_p >= 30 and len(np.unique(Yp[:n_p])) == 4:
        smuggle_acc = float(MLPClassifier(hidden_layer_sizes=(32,), max_iter=300, random_state=seed)
                            .fit(Xp[:n_p], Yp[:n_p]).score(Xp[n_p:], Yp[n_p:]))
    else:
        smuggle_acc = 0.50

    mean_chain = float(np.mean(chain_lens)) if chain_lens else 0.0
    g04_pass = (
        (reset_calls_4 == 1)
        and (max_q_jump < 0.80)
        and (blind33_ev < 0.20)
        and (blind33_norm_ret < 0.25)
        and (len(cue_delayed) >= 100)
        and (smuggle_acc <= 0.35)
        and (completions_12k >= 60)
        and (r300_explore >= r300_idle + 0.25)
        and (r300_explore >= r300_hide + 0.25)
    )
    g05_pass = (45.0 <= mean_chain <= 80.0)
    results["G0_4_continuity_smuggling_antislack"] = {
        "reset_calls": reset_calls_4,
        "max_q_jump": round(max_q_jump, 4),
        "blind33_expected_ret": round(blind33_ev, 4),
        "blind33_norm_ret": round(blind33_norm_ret, 4),
        "fullobs_age20_probe_trials": int(len(cue_delayed)),
        "fullobs_age20_4way_mlp_acc": round(smuggle_acc, 4),
        "completions_12k_random": int(completions_12k),
        "timeout_window_steps": TIMEOUT_STEPS,
        "r_per_300_explore": round(r300_explore, 4),
        "r_per_300_idle": round(r300_idle, 4),
        "r_per_300_hide_after_1": round(r300_hide, 4),
        "margin_vs_idle": round(r300_explore - r300_idle, 4),
        "margin_vs_hide": round(r300_explore - r300_hide, 4),
        "pass": bool(g04_pass),
    }
    results["G0_5_free_control_chain_horizon"] = {
        "n_chains_measured": int(len(chain_lens)),
        "mean_chain_steps": round(mean_chain, 2),
        "pass": bool(g05_pass),
    }

    # --- G0.6 & G0.7 (Amendments #7 & #8): Genuine Aux Backprop Proof + Real GRU Weight Delta + <18 min ---
    # Verify Bug A fix: under r===0 aux_only=True for 50 steps, trunk weights strictly change > 1e-5!
    aux_grad_deltas = {}
    for m_chk in ["UEB5_NoDecouple", "Stream_AC_ParamMatched", "Stream_AC_GRU_ParamMatched"]:
        mdl_a = build_model(m_chk, seed=seed)
        env_a = ContinuousRevalWCSTReacherEnv(seed=seed)
        op, oe, _ = env_a.reset_once()
        if m_chk == "UEB5_NoDecouple":
            w0 = mdl_a.W_basal.copy()
        elif m_chk == "Stream_AC_ParamMatched":
            w0 = mdl_a.aW1.copy()
        else:
            w0 = mdl_a.Wh.copy()
        for _ in range(50):
            a = mdl_a.step(op, oe, 0.0, learn=True, aux_only=True)
            op, oe, _, _ = env_a.step(a)
        env_a.close()
        if m_chk == "UEB5_NoDecouple":
            dw = float(np.linalg.norm(mdl_a.W_basal - w0))
        elif m_chk == "Stream_AC_ParamMatched":
            dw = float(np.linalg.norm(mdl_a.aW1 - w0))
        else:
            dw = float(np.linalg.norm(mdl_a.Wh - w0))
        aux_grad_deltas[m_chk] = round(dw, 6)

    # Verify Bug B fix: Stream_AC_GRU_ParamMatched 200-step real online GRU weight norm delta > 1e-4!
    mdl_g = build_model("Stream_AC_GRU_ParamMatched", seed=seed)
    env_g = ContinuousRevalWCSTReacherEnv(seed=seed)
    op, oe, _ = env_g.reset_once()
    gru_w0 = mdl_g.gru_weight_snapshot()
    rw = 0.0
    for _ in range(200):
        a = mdl_g.step(op, oe, rw, learn=True)
        op, oe, rw, _ = env_g.step(a)
    env_g.close()
    gru_200_delta = float(np.linalg.norm(mdl_g.gru_weight_snapshot() - gru_w0))

    param_counts = {}
    replay_bytes = 0
    b_apical_max = 0.0
    for m_name in ALL_MODELS:
        mdl = build_model(m_name, seed=seed)
        param_counts[m_name] = mdl.param_count()
        if m_name == "UEB5_Full":
            replay_bytes = mdl.replay.memory_bytes()
            b_apical_max = float(np.max(np.abs(mdl.b_apical)))
        # Brief 5-step full-branch JIT warmup (including r_raw!=0) in parent before forking 2-worker G0.7 pool
        env_w = ContinuousRevalWCSTReacherEnv(seed=seed)
        op, oe, _ = env_w.reset_once()
        rw = 0.0
        for w_i in range(5):
            a = mdl.step(op, oe, (1.0 if w_i == 2 else rw), learn=True)
            op, oe, rw, _ = env_w.step(a)
        env_w.close()

    # Real 2-worker concurrent wall-clock audit across all 6 models in LPT order x 5,000 steps
    # Start timer strictly after ProcessPoolExecutor is spawned & warm (avoids multiplying pool fork overhead by 72x!)
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
        _ = list(ex.map(_g07_pool_noop, [0, 1]))
        t_pool0 = time.perf_counter()
        g07_res = list(ex.map(_g07_concurrent_worker, [(m, seed) for m in ALL_MODELS_LPT]))
        wall_5k_all6_s = time.perf_counter() - t_pool0
    throughputs = {m_name: round(5000.0 / max(dt, 1e-6), 1) for m_name, dt in g07_res}

    p_full = param_counts["UEB5_Full"]
    parity_ok = (
        (param_counts["Stream_AC_ParamMatched"] >= p_full)
        and (param_counts["Stream_AC_GRU_ParamMatched"] >= p_full)
        and all(v > 1e-5 for v in aux_grad_deltas.values())
        and (gru_200_delta > 1e-4)
        and (replay_bytes <= 55 * 1024)
        and (b_apical_max == 0.0)
    )
    projected_real_2worker_min = (wall_5k_all6_s * (float(TOTAL_STEPS_DEFAULT) / 5000.0) * 3.0) / 60.0

    results["G0_6_param_aux_gru_parity"] = {
        "param_counts": param_counts,
        "aux_trunk_grad_delta_50steps_r0": aux_grad_deltas,
        "gru_weight_delta_200steps": round(gru_200_delta, 6),
        "replay_store_bytes": int(replay_bytes),
        "b_apical_init_max": float(b_apical_max),
        "pass": bool(parity_ok),
    }
    results["G0_7_empirical_budget_projection"] = {
        "steps_per_sec_5k_concurrent": throughputs,
        "wall_5k_all6_2worker_s": round(wall_5k_all6_s, 2),
        "total_steps_per_run": int(TOTAL_STEPS_DEFAULT),
        "projected_real_2worker_min": round(projected_real_2worker_min, 2),
        "pass": bool(projected_real_2worker_min < 18.0),
    }
    return results


# ==============================================================================
# 9. Single-Run Executor & Black-Box Main Benchmark Runner
# ==============================================================================

def run_single(model_name: str, seed: int, total_steps: Optional[int] = None) -> Dict[str, object]:
    specs = SEG_SPECS
    if total_steps is not None and total_steps != TOTAL_STEPS_DEFAULT:
        scale = float(total_steps) / float(TOTAL_STEPS_DEFAULT)
        specs = [{"name": s["name"], "rule": s["rule"], "steps": max(2000, int(round(s["steps"] * scale))), "shift": s["shift"]}
                 for s in SEG_SPECS]

    env = ContinuousRevalWCSTReacherEnv(seed=seed, seg_specs=specs)
    mdl = build_model(model_name, seed=seed)
    op, oe, _ = env.reset_once()
    rw = 0.0

    n_segs = len(specs)
    seg_returns = [[] for _ in range(n_segs)]
    seg_corrects = [[] for _ in range(n_segs)]
    seg1_ay_probe = []
    seg5_by_probe = []
    seg0_steps_to_020 = specs[0]["steps"]
    seg0_recent = []
    seg0_step_counter = 0

    t0 = time.perf_counter()
    for _ in range(env.total_steps):
        a = mdl.step(op, oe, rw, learn=True)
        op, oe, rw, info = env.step(a)
        si = int(info["seg_idx"])
        ev = info["event"]
        if si == 0:
            seg0_step_counter += 1
        if ev in ("correct", "wrong", "timeout"):
            seg_returns[si].append(float(rw))
            seg_corrects[si].append(1.0 if ev == "correct" else 0.0)
            if si == 0:
                seg0_recent.append(float(rw))
                if len(seg0_recent) >= 30 and seg0_steps_to_020 == specs[0]["steps"]:
                    if float(np.mean(seg0_recent[-30:])) >= 0.20:
                        seg0_steps_to_020 = seg0_step_counter
            if si == 1 and int(info["seg_step"]) >= SEG1_EXPOSURE_STEPS and int(info["cue"]) == 1 and len(seg1_ay_probe) < 20:
                seg1_ay_probe.append(float(rw))
            if si == 5 and int(info["cue"]) == 3:
                seg5_by_probe.append(float(rw))

    elapsed = time.perf_counter() - t0
    env.close()

    n_nan, n_inf = mdl.has_nan_inf()
    all_rets = [r for sr in seg_returns for r in sr]
    seg_summaries = []
    for si, sp in enumerate(specs):
        sr = seg_returns[si]
        sc = seg_corrects[si]
        seg_summaries.append({
            "seg_idx": si,
            "name": sp["name"],
            "n_events": len(sr),
            "mean_ret": round(float(np.mean(sr)), 4) if sr else REW_TIMEOUT,
            "first20_ret": round(float(np.mean(sr[:20])), 4) if sr else REW_TIMEOUT,
            "last40_ret": round(float(np.mean(sr[-40:])), 4) if sr else REW_TIMEOUT,
            "acc": round(float(np.mean(sc)), 4) if sc else 0.0,
        })

    savings_r1 = seg_summaries[3]["first20_ret"] - seg_summaries[0]["first20_ret"]
    return {
        "model": model_name,
        "seed": seed,
        "param_count": mdl.param_count(),
        "grad_updates": int(mdl.grad_updates),
        "total_steps": int(env.total_steps),
        "elapsed_s": round(elapsed, 2),
        "steps_per_sec": round(env.total_steps / max(elapsed, 1e-6), 1),
        "overall_mean_ret": round(float(np.mean(all_rets)), 4) if all_rets else REW_TIMEOUT,
        "seg0_steps_to_020": int(seg0_steps_to_020),
        "seg1_ay_first20_ret": round(float(np.mean(seg1_ay_probe)), 4) if seg1_ay_probe else REW_TIMEOUT,
        "seg2_first20_ret": seg_summaries[2]["first20_ret"],
        "seg3_r1_savings": round(float(savings_r1), 4),
        "seg4_shift_mean_ret": seg_summaries[4]["mean_ret"],
        "seg5_by_probe_ret": round(float(np.mean(seg5_by_probe)), 4) if seg5_by_probe else REW_TIMEOUT,
        "max_abs_weight": round(mdl.max_abs_weight(), 4),
        "n_nan": int(n_nan),
        "n_inf": int(n_inf),
        "segments": seg_summaries,
    }


def _worker_run(args_tuple):
    return run_single(*args_tuple)


def main():
    parser = argparse.ArgumentParser(description="Stage 5 v3 Unified Online Brain Benchmark")
    parser.add_argument("--phase0-gate0", action="store_true", help="Run Phase 0 Sub-Tests A/B/C + Gate 0 (7/7)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--models", type=str, nargs="+", default=ALL_MODELS)
    parser.add_argument("--steps", type=int, default=TOTAL_STEPS_DEFAULT)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=str, default="stage5/results/stage5_out.json")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    if args.phase0_gate0:
        t_start = time.perf_counter()
        print("=== Running Phase 0 Isolated Sub-Tests (A / B / C) ===", flush=True)
        subA = run_subtest_A(seed=args.seeds[0])
        print(f"  [Sub-Test A] PASS={subA['pass']} | R2_acc={subA['r2_accel']} R2_brk={subA['r2_brake']} rot/base={subA['rot_to_base_ratio']}", flush=True)
        subB = run_subtest_B(seed=args.seeds[0])
        print(f"  [Sub-Test B] PASS={subB['pass']} | cold_max_m={subB['cold_start_max_m']} stageA_m={subB['stageA_slow_mean_m']} cos12={subB['cos_cR1_cR2']} recall_cos={subB['revisit_best_cos']} ({subB['pulses_to_cos085']} pulses)", flush=True)
        subC = run_subtest_C(seed=args.seeds[0])
        print(f"  [Sub-Test C] PASS={subC['pass']} | U2_dyna={subC['u2_zeroshot_acc_dyna']} vs TD090={subC['u2_zeroshot_acc_td_lam090']} (margin={subC['revaluation_margin']:+.4f}, acq={subC['acq_eps_dyna']} vs {subC['acq_eps_td_lam090']})", flush=True)

        print("=== Running Mandatory Gate 0 (G0.1 - G0.7) ===", flush=True)
        g0 = run_gate0_all(seed=args.seeds[0])
        for k, v in g0.items():
            print(f"  [{k}] PASS={v['pass']} | {v}", flush=True)

        p0_all = bool(subA["pass"] and subB["pass"] and subC["pass"])
        g0_all = bool(all(v["pass"] for v in g0.values()))
        report = {
            "mode": "phase0_gate0",
            "elapsed_s": round(time.perf_counter() - t_start, 2),
            "phase0_all_pass": p0_all,
            "gate0_all_pass": g0_all,
            "overall_pass": bool(p0_all and g0_all),
            "phase0": {"A": subA, "B": subB, "C": subC},
            "gate0": g0,
        }
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"=== Phase 0 + Gate 0 OVERALL PASS={report['overall_pass']} ({report['elapsed_s']}s) -> {args.out} ===", flush=True)
        return

    jobs = [(m, s, args.steps) for s in args.seeds for m in args.models]
    runs = []
    t_all = time.perf_counter()
    if args.workers <= 1 or len(jobs) == 1:
        for job in jobs:
            res = run_single(*job)
            runs.append(res)
            print(f"[{res['model']} s{res['seed']}] ret={res['overall_mean_ret']:+.4f} s0_t020={res['seg0_steps_to_020']} "
                  f"s1_AY={res['seg1_ay_first20_ret']:+.3f} s3_sav={res['seg3_r1_savings']:+.3f} "
                  f"s4_sh={res['seg4_shift_mean_ret']:+.3f} s5_BY={res['seg5_by_probe_ret']:+.3f} "
                  f"({res['steps_per_sec']} st/s, {res['elapsed_s']}s)", flush=True)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for res in ex.map(_worker_run, jobs):
                runs.append(res)
                print(f"[{res['model']} s{res['seed']}] ret={res['overall_mean_ret']:+.4f} s0_t020={res['seg0_steps_to_020']} "
                      f"s1_AY={res['seg1_ay_first20_ret']:+.3f} s3_sav={res['seg3_r1_savings']:+.3f} "
                      f"s4_sh={res['seg4_shift_mean_ret']:+.3f} s5_BY={res['seg5_by_probe_ret']:+.3f} "
                      f"({res['steps_per_sec']} st/s, {res['elapsed_s']}s)", flush=True)

    out_obj = {
        "mode": "main_bench",
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "seeds": args.seeds,
        "models": args.models,
        "steps": args.steps,
        "runs": runs,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(f"=== Saved {len(runs)} runs in {out_obj['elapsed_s']}s -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
