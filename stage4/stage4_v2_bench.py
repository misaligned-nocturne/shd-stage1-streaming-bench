#!/usr/bin/env python3
"""
Stage 4 v2 Unified Online Brain: Heterogeneous Learning Timing (Metaplasticity)
===============================================================================
Locked Arena & 4 Hard Lines: 100% IDENTICAL to Stage 4 v1.5b (DelayedReversalReacher-v5,
reused verbatim from stage4_brain_bench.py for guaranteed apples-to-apples comparison).

Key Architectural Breakthroughs vs Stage 4 v1.5b:
  1. Drift-Free L1+L2 via Competence-Earned Conservatism + Permanent Fast Subpopulation:
     - L1 competitive prototypes split into 12 consolidatable (m_max=0.98) + 4 permanent fast
       (m_max=0.25) units; conservatism m_i rises ONLY when cosine alignment a_i > 0.88 (never
       by step-count age!), gating eta_eff = eta * (1 - m_i)^2 + obsolete-elder recycling.
     - L2 Schur-Laguerre running stats & NLMS predictor gated by self-consistency residual
       conservatism m_stat / m_pred (prevents 6,000-trial coordinate rotation without premature lock).
     - Full L1 + L2 hot paths compiled to zero-allocation Numba @njit (~3x speedup, <20 min 3-seed).
  2. Zero-Matrix-Inversion, Zero-Glue Heterogeneous Cortical-Striatal Microcolumns (L3):
     - Eliminates 99x99 RLS covariance matrices and all procedural if-lock state machines.
     - K=6 isomorphic microcolumns: 5 consolidatable (m_max=0.98) + 1 permanent fast (m_max=0.20).
     - Strictly O(M) local diagonal-precision zero-bias odd-function cross-modal outcome predictors
       cm = tanh(U @ hm_n) * tanh(V @ ob_n) (zero constant bias -> zero class-imbalance collapse).
     - Dual-competence conservatism m_i gates ALL synapses of column i via (1 - m_i)^2 (Actor,
       Critic, Outcome Predictor, and Replay!).
     - All-elder min-error major-shift signal M_global (NE), hippocampal fast-column seeding into
       a single blank column, permanent continuous lateral inhibition target suppressed_id[i],
       and use-it-or-lose-it obsolete-elder recycling.
  3. Metaplasticity-Gated Tiny-Capacity (<=32) Reverse lambda-Return Replay (L4):
     - Replay updates naturally scale by (1 - m_k)^2: young/newly woken columns absorb calibrated
       reverse replay rapidly (kappa_p=10, kappa_v=6, lr=0.70, K_rep=2, cooldown=8, dpsd=0),
       while mature elders become automatically immune.
"""

import argparse
import concurrent.futures
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from numba import njit
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage4_brain_bench as s4


# ==============================================================================
# 1. Full Numba @njit Kernels for L1 (Heterogeneous Metaplastic Sensory) & L2
# ==============================================================================

@njit(fastmath=False)
def l1_sensory_v2_step_njit(
    obs: np.ndarray,
    a_prev: np.ndarray,
    learn: bool,
    # Efference-copy state
    W_eff: np.ndarray,
    o_prop_prev: np.ndarray,
    eff_flags: np.ndarray,       # [initialized(0/1), o_go_prev, v_prop, last_was_jump(0/1)]
    # External tonic & lag-1 coherence state
    x_mean: np.ndarray,
    x_var: np.ndarray,
    x_tilde_prev: np.ndarray,
    c1: np.ndarray,
    c0: np.ndarray,
    q_ext: np.ndarray,
    g_coh: np.ndarray,
    # Heterogeneous competitive prototype state (M_p=16: 0..11 slow m_max=0.98, 12..15 fast m_max=0.25)
    W1: np.ndarray,
    W2: np.ndarray,
    win_counts: np.ndarray,
    m_proto: np.ndarray,
    m_max_proto: np.ndarray,
    u_proto: np.ndarray,
    sens_state: np.ndarray,      # [r_short]
    # Pre-allocated outputs
    p_out: np.ndarray,
) -> Tuple[float, float, float]:
    """Zero-allocation Numba @njit Layer 1 with competence-earned conservatism & fast subpopulation."""
    # --- (1) Efference-copy proprioceptive predictor ---
    o_go = float(obs[16])
    if eff_flags[0] < 0.5:
        for i in range(8):
            o_prop_prev[i] = obs[i]
        eff_flags[0] = 1.0
        eff_flags[1] = o_go
        eff_flags[3] = 0.0
        s_prop = 0.0
    else:
        phi = np.empty(12, dtype=np.float32)
        for i in range(8):
            phi[i] = o_prop_prev[i]
        phi[8] = a_prev[0]
        phi[9] = a_prev[1]
        phi[10] = eff_flags[1]
        phi[11] = 1.0

        err = np.empty(8, dtype=np.float32)
        err2 = 0.0
        for r in range(8):
            pred = 0.0
            for c in range(12):
                pred += W_eff[r, c] * phi[c]
            e = (obs[r] - o_prop_prev[r]) - pred
            err[r] = e
            err2 += e * e

        was_jump = 1.0 if err2 >= 2.0 else 0.0
        eff_flags[3] = was_jump
        if was_jump < 0.5:
            eff_flags[2] = 0.995 * eff_flags[2] + 0.005 * err2
        s_prop = err2 / (eff_flags[2] + 1e-4)

        if learn and err2 < 0.8:
            p2 = 0.0
            for c in range(12):
                p2 += phi[c] * phi[c]
            step_e = 0.25 / (p2 + 1e-3)
            for r in range(8):
                er = step_e * err[r]
                for c in range(12):
                    W_eff[r, c] += er * phi[c]

        for i in range(8):
            o_prop_prev[i] = obs[i]
        eff_flags[1] = o_go

    # --- (2) External 8-ch tonic desensitization + lag-1 temporal coherence noise gate ---
    beta_ton = 0.002
    beta_rho = 0.006
    beta_q = 0.45
    q_norm2 = 0.0
    for i in range(8):
        xi = float(obs[8 + i])
        if learn:
            x_mean[i] = (1.0 - beta_ton) * x_mean[i] + beta_ton * xi
            df = xi - x_mean[i]
            x_var[i] = (1.0 - beta_ton) * x_var[i] + beta_ton * df * df
        else:
            df = xi - x_mean[i]
        xt = df / math.sqrt(x_var[i] + 1e-3)
        if xt > 6.0:
            xt = 6.0
        elif xt < -6.0:
            xt = -6.0

        if learn:
            c1[i] = (1.0 - beta_rho) * c1[i] + beta_rho * (xt * x_tilde_prev[i])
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
        qi = (1.0 - beta_q) * q_ext[i] + beta_q * (gc * xt)
        q_ext[i] = qi
        q_norm2 += qi * qi

    q_norm = math.sqrt(q_norm2)
    s_ext = q_norm

    # --- (3) Heterogeneous W1-W2 competitive sparse prototype coding (M_p=16, k=2) ---
    M_p = W1.shape[0]
    for m in range(M_p):
        p_out[m] = 0.0
        u_proto[m] *= 0.9995

    M_sens = 0.0
    if q_norm >= 0.45:
        inv_qn = 1.0 / (q_norm + 1e-6)
        s_hat = np.empty(8, dtype=np.float32)
        for i in range(8):
            s_hat[i] = q_ext[i] * inv_qn

        h = np.empty(M_p, dtype=np.float32)
        # Find top-2 for output
        b1 = -1; b2 = -1; v1 = -1e9; v2 = -1e9
        for m in range(M_p):
            wn2 = 0.0
            dot = 0.0
            for i in range(8):
                wi = W1[m, i] - W2[m, i]
                wn2 += wi * wi
                dot += wi * s_hat[i]
            hm = dot / (math.sqrt(wn2) + 1e-6)
            h[m] = hm
            if hm > v1:
                v2 = v1; b2 = b1; v1 = hm; b1 = m
            elif hm > v2:
                v2 = hm; b2 = m

        if b1 >= 0 and v1 > 0.10:
            p_out[b1] = v1
        if b2 >= 0 and v2 > 0.10:
            p_out[b2] = v2

        if learn:
            # Global sensory mismatch M_sens from best prototype residual
            best_res = 1.0 - v1
            sens_state[0] = 0.92 * sens_state[0] + 0.08 * best_res
            ms_lg = (sens_state[0] - 0.45) / 0.10
            if ms_lg > 20.0:
                M_sens = 1.0
            elif ms_lg < -20.0:
                M_sens = 0.0
            else:
                M_sens = 1.0 / (1.0 + math.exp(-ms_lg))

            # Top-2 learning winners (with novelty recruit bias)
            lw1 = -1; lw2 = -1; lv1 = -1e9; lv2 = -1e9
            for m in range(M_p):
                rec = 0.25 * math.exp(-win_counts[m] / 6.0)
                hl = h[m] + rec
                if hl > lv1:
                    lv2 = lv1; lw2 = lw1; lv1 = hl; lw1 = m
                elif hl > lv2:
                    lv2 = hl; lw2 = m

            for m in range(M_p):
                is_win = (m == lw1) or (m == lw2)
                if is_win:
                    win_counts[m] += 1.0
                    u_proto[m] += 0.0005
                    # Competence-earned conservatism m_proto[m] in [0, m_max_proto[m]]
                    align = float(h[m])
                    up = 0.04 * (align - 0.88) if align > 0.88 else 0.0
                    dn = 0.25 * (0.65 - align) if align < 0.65 else 0.0
                    nm = m_proto[m] + up - dn - 0.20 * M_sens
                    if nm < 0.0:
                        nm = 0.0
                    elif nm > m_max_proto[m]:
                        nm = m_max_proto[m]
                    m_proto[m] = nm

                    om = 1.0 - m_proto[m]
                    e1 = 0.08 * om * om
                    for i in range(8):
                        W1[m, i] = (1.0 - e1) * W1[m, i] + e1 * s_hat[i]
                else:
                    om = 1.0 - m_proto[m]
                    e2 = 0.008 * om * om
                    for i in range(8):
                        W2[m, i] = (1.0 - e2) * W2[m, i] + e2 * s_hat[i]

            # Use-it-or-lose-it obsolete-elder recycling if major sensory anomaly & <2 young slow units
            if M_sens > 0.70:
                n_young = 0
                for m in range(12):
                    if m_proto[m] < 0.30:
                        n_young += 1
                if n_young < 2:
                    r_idx = 0
                    r_u = 1e9
                    for m in range(12):
                        if u_proto[m] < r_u:
                            r_u = u_proto[m]
                            r_idx = m
                    m_proto[r_idx] = 0.0

    return float(s_ext), float(s_prop), float(M_sens)


@njit(fastmath=False)
def l2_duallag_v2_step_njit(
    raw_u: np.ndarray,
    learn: bool,
    W_in_c: np.ndarray,
    W_in_s: np.ndarray,
    W_pa: np.ndarray,
    W_ph: np.ndarray,
    v_in: np.ndarray,
    mu_yc: np.ndarray,
    var_yc: np.ndarray,
    mu_ys: np.ndarray,
    var_ys: np.ndarray,
    h_c: np.ndarray,
    h_s: np.ndarray,
    a_state: np.ndarray,
    q_stay: np.ndarray,
    u_prev: np.ndarray,
    meta_state: np.ndarray,  # [m_stat, e_stat_ema, m_pred, r2_ema]
    h_out: np.ndarray,
) -> None:
    """
    Zero-allocation Numba @njit Stage 1.8 Event-Clocked Dual-Subspace Schur-Laguerre Layer
    with Competence-Gated Basis Stability (m_stat, m_pred). Identical hyperparams in L1 & L2.
    """
    d_in = raw_u.shape[0]
    M_c = h_c.shape[0]
    M_s = h_s.shape[0]
    K_s = h_s.shape[1]
    d_hid = M_c + M_s * K_s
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

    u = np.empty(d_in, dtype=np.float32)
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

    # Pack current h_flat into h_out
    for i in range(M_c):
        h_out[i] = h_c[i]
    idx = M_c
    for m in range(M_s):
        for k in range(K_s):
            h_out[idx] = h_s[m, k]
            idx += 1

    # Exact silence freeze
    if psi < 1e-4:
        return

    # Causal prior prediction + coherent CUSUM
    bq = 0.55 * psi
    d_stay2 = 0.0
    d_next2 = 0.0
    err_p = np.empty(d_in, dtype=np.float32)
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
    surp_mult = 0.22 + 0.78 * (rho * rho)
    gamma = p_chg * surp_mult

    # Projection into content & episodic subspaces
    u_eff = np.empty(d_in, dtype=np.float32)
    for i in range(d_in):
        u_eff[i] = a_state[i] + 1.45 * q_stay[i]

    y_c = np.empty(M_c, dtype=np.float32)
    for m in range(M_c):
        acc = 0.0
        for i in range(d_in):
            acc += W_in_c[m, i] * u_eff[i]
        y_c[m] = acc
    y_s = np.empty(M_s, dtype=np.float32)
    for m in range(M_s):
        acc = 0.0
        for i in range(d_in):
            acc += W_in_s[m, i] * u_eff[i]
        y_s[m] = acc

    eps_yc = 0.05 / float(M_c)
    eps_ys = 0.05 / float(M_s)
    if learn and psi > 0.30:
        # Measure local variance self-consistency (E[ratio_v] = 1.0 under stationary match)
        ratio_mean = 0.0
        for m in range(M_c):
            dc = y_c[m] - mu_yc[m]
            ratio_mean += (dc * dc) / (var_yc[m] + eps_yc)
        ratio_mean /= float(M_c)
        r_var_ema = 0.95 * float(meta_state[1]) + 0.05 * ratio_mean
        meta_state[1] = r_var_ema
        dev_stat = abs(r_var_ema - 1.0)

        # Competence-driven m_stat: rises ONLY when smoothed variance ratio matches ~1.0!
        if dev_stat < 0.18:
            m_stat = min(0.97, m_stat + 0.004 * (0.18 - dev_stat))
        elif dev_stat > 0.40:
            m_stat = max(0.0, m_stat - 0.08 * (dev_stat - 0.40))
        meta_state[0] = m_stat
        om_s = 1.0 - m_stat
        beta_stat = 0.008 * om_s * om_s + 1e-5

        for m in range(M_c):
            mu_yc[m] = (1.0 - beta_stat) * mu_yc[m] + beta_stat * y_c[m]
            dc = y_c[m] - mu_yc[m]
            var_yc[m] = (1.0 - beta_stat) * var_yc[m] + beta_stat * (dc * dc)
        for m in range(M_s):
            mu_ys[m] = (1.0 - beta_stat) * mu_ys[m] + beta_stat * y_s[m]
            ds = y_s[m] - mu_ys[m]
            var_ys[m] = (1.0 - beta_stat) * var_ys[m] + beta_stat * (ds * ds)

    inv_sq_mc = 1.0 / math.sqrt(float(M_c))
    inv_sq_ms = 1.0 / math.sqrt(float(M_s))
    g_c = 0.65 * p_chg
    if g_c > 0.95:
        g_c = 0.95
    for m in range(M_c):
        vc = math.tanh(((y_c[m] - mu_yc[m]) / math.sqrt(var_yc[m] + eps_yc) * inv_sq_mc) * 1.5)
        h_c[m] = (1.0 - g_c) * h_c[m] + g_c * vc

    g_s = 0.65 * gamma
    if g_s > 0.95:
        g_s = 0.95
    if g_s > 1e-6:
        c_rot = 1.0 - g_s
        s_rot = math.sqrt(max(0.0, 1.0 - c_rot * c_rot))
        in_scale = math.sqrt(g_s / max(1e-6, 2.0 - g_s))
        hs_n2 = 0.0
        for m in range(M_s):
            vs = math.tanh(((y_s[m] - mu_ys[m]) / math.sqrt(var_ys[m] + eps_ys) * inv_sq_ms) * 1.5)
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

    # Competence-gated online causal predictor NLMS update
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

    # Advance anchor state a toward coherent input
    a_step = 0.45 * p_chg
    if a_step > 0.85:
        a_step = 0.85
    for i in range(d_in):
        a_state[i] = a_state[i] + a_step * q_stay[i]
        q_stay[i] *= (1.0 - a_step)

    # Write updated h_out
    for i in range(M_c):
        h_out[i] = h_c[i]
    idx = M_c
    for m in range(M_s):
        for k in range(K_s):
            h_out[idx] = h_s[m, k]
            idx += 1


class MetaplasticFrontendV2:
    """Full Numba-compiled L1 + L2 (never reset across trials!)."""

    def __init__(self, seed: int = 1, use_deep_mem: bool = True):
        self.use_deep_mem = use_deep_mem
        rng = np.random.default_rng(seed * 313 + 7)

        # L1 state arrays
        self.W_eff = np.zeros((8, 12), dtype=np.float32)
        self.o_prop_prev = np.zeros(8, dtype=np.float32)
        self.eff_flags = np.array([0.0, 0.0, 0.01, 0.0], dtype=np.float32)
        self.x_mean = np.zeros(8, dtype=np.float32)
        self.x_var = np.ones(8, dtype=np.float32) * 0.25
        self.x_tilde_prev = np.zeros(8, dtype=np.float32)
        self.c1 = np.zeros(8, dtype=np.float32)
        self.c0 = np.ones(8, dtype=np.float32) * 0.5
        self.q_ext = np.zeros(8, dtype=np.float32)
        self.g_coh = np.ones(8, dtype=np.float32) * 0.5

        M_p = 16
        W1 = rng.uniform(0.1, 1.1, size=(M_p, 8)).astype(np.float32)
        W1 /= np.linalg.norm(W1, axis=1, keepdims=True) + 1e-6
        self.W1 = W1
        self.W2 = np.zeros_like(W1)
        self.win_counts = np.zeros(M_p, dtype=np.float32)
        self.m_proto = np.zeros(M_p, dtype=np.float32)
        self.m_max_proto = np.array([0.98] * 12 + [0.25] * 4, dtype=np.float32)
        self.u_proto = np.zeros(M_p, dtype=np.float32)
        self.sens_state = np.array([0.2], dtype=np.float32)
        self.p_out = np.zeros(M_p, dtype=np.float32)

        if use_deep_mem:
            self.mem_dim = 24
            self.l2a = self._init_l2_layer(16, seed * 17 + 1)
            self.l2b = self._init_l2_layer(24, seed * 17 + 2)
        else:
            self.mem_dim = 16
            self.l2a = None
            self.l2b = None

    def _init_l2_layer(self, d_in: int, seed: int) -> Dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        M_c, M_s, K_s = 8, 4, 4
        d_hid = M_c + M_s * K_s
        W_j = s4.ortho_init_np(rng, M_c + M_s, d_in)
        return {
            "W_in_c": W_j[:M_c].copy(),
            "W_in_s": W_j[M_c:].copy(),
            "W_pa": np.zeros((d_in, d_in), dtype=np.float32),
            "W_ph": np.zeros((d_in, d_hid), dtype=np.float32),
            "v_in": np.ones(d_in, dtype=np.float32) * (1.0 / d_in),
            "mu_yc": np.zeros(M_c, dtype=np.float32),
            "var_yc": np.ones(M_c, dtype=np.float32) * (1.0 / M_c),
            "mu_ys": np.zeros(M_s, dtype=np.float32),
            "var_ys": np.ones(M_s, dtype=np.float32) * (1.0 / M_s),
            "h_c": np.zeros(M_c, dtype=np.float32),
            "h_s": np.zeros((M_s, K_s), dtype=np.float32),
            "a_state": np.zeros(d_in, dtype=np.float32),
            "q_stay": np.zeros(d_in, dtype=np.float32),
            "u_prev": np.zeros(d_in, dtype=np.float32),
            "meta_state": np.array([0.0, 1.8, 0.0, 0.0], dtype=np.float32),
            "h_out": np.zeros(d_hid, dtype=np.float32),
        }

    @property
    def last_was_jump(self) -> bool:
        return bool(self.eff_flags[3] > 0.5)

    def step(self, obs: np.ndarray, a_prev: np.ndarray, learn: bool = True) -> Tuple[np.ndarray, float, float, np.ndarray]:
        s_ext, s_prop, _ = l1_sensory_v2_step_njit(
            obs, a_prev, learn,
            self.W_eff, self.o_prop_prev, self.eff_flags,
            self.x_mean, self.x_var, self.x_tilde_prev, self.c1, self.c0, self.q_ext, self.g_coh,
            self.W1, self.W2, self.win_counts, self.m_proto, self.m_max_proto, self.u_proto, self.sens_state,
            self.p_out,
        )
        if not self.use_deep_mem:
            return self.p_out, s_ext, s_prop, self.p_out

        la = self.l2a
        l2_duallag_v2_step_njit(
            self.p_out, learn,
            la["W_in_c"], la["W_in_s"], la["W_pa"], la["W_ph"],
            la["v_in"], la["mu_yc"], la["var_yc"], la["mu_ys"], la["var_ys"],
            la["h_c"], la["h_s"], la["a_state"], la["q_stay"], la["u_prev"],
            la["meta_state"], la["h_out"],
        )
        lb = self.l2b
        l2_duallag_v2_step_njit(
            la["h_out"], learn,
            lb["W_in_c"], lb["W_in_s"], lb["W_pa"], lb["W_ph"],
            lb["v_in"], lb["mu_yc"], lb["var_yc"], lb["mu_ys"], lb["var_ys"],
            lb["h_c"], lb["h_s"], lb["a_state"], lb["q_stay"], lb["u_prev"],
            lb["meta_state"], lb["h_out"],
        )
        return lb["h_out"], s_ext, s_prop, self.p_out


# ==============================================================================
# 2. Zero-Matrix-Inversion O(M) Odd-Function Cross-Modal Predictor & L3 Microcolumns
# ==============================================================================

@njit(fastmath=False)
def build_zero_bias_cm_phi_njit(
    h_mem: np.ndarray,
    o_body: np.ndarray,
    U_mem: np.ndarray,
    V_body: np.ndarray,
    phi_out: np.ndarray,
) -> None:
    """Strictly zero-bias odd-function cross-modal bilinear features (ZERO constant bias!)."""
    mem_d = h_mem.shape[0]
    body_d = o_body.shape[0]
    n_cm = U_mem.shape[0]

    hm2 = 0.0
    for j in range(mem_d):
        hm2 += float(h_mem[j]) * float(h_mem[j])
    inv_hm = 1.0 / (math.sqrt(hm2 / float(mem_d) + 1e-6) + 0.25)

    ob2 = 0.0
    for j in range(body_d):
        ob2 += float(o_body[j]) * float(o_body[j])
    inv_ob = 1.0 / (math.sqrt(ob2 / float(body_d) + 1e-6) + 0.25)

    hm_n = np.empty(mem_d, dtype=np.float64)
    for j in range(mem_d):
        hm_n[j] = float(h_mem[j]) * inv_hm
    ob_n = np.empty(body_d, dtype=np.float64)
    for j in range(body_d):
        ob_n[j] = float(o_body[j]) * inv_ob

    for i in range(n_cm):
        au = 0.0
        for j in range(mem_d):
            au += U_mem[i, j] * hm_n[j]
        av = 0.0
        for j in range(body_d):
            av += V_body[i, j] * ob_n[j]
        phi_out[i] = math.tanh(au) * math.tanh(av)

    for j in range(mem_d):
        phi_out[n_cm + j] = 0.35 * hm_n[j]
    for j in range(body_d):
        phi_out[n_cm + mem_d + j] = 0.35 * ob_n[j]


@njit(fastmath=False)
def diag_prec_update_njit(
    w: np.ndarray,
    d: np.ndarray,
    phi: np.ndarray,
    y: float,
    eta: float,
    decay_d: float,
    d_init: float,
) -> float:
    """Strictly O(M) local diagonal-precision NLMS/Diagonal-RLS update (ZERO matrix inversion!)."""
    M = phi.shape[0]
    pred = 0.0
    for j in range(M):
        pred += w[j] * phi[j]
    err = y - pred
    if decay_d > 0.0:
        om = 1.0 - decay_d
        di = decay_d * d_init
        for j in range(M):
            d[j] = om * d[j] + di
    if eta <= 1e-7:
        return err * err
    den = 1.0
    for j in range(M):
        den += (phi[j] * phi[j]) / d[j]
    scale = (eta * err) / den
    for j in range(M):
        pj = phi[j]
        w[j] += scale * (pj / d[j])
        d[j] += eta * (pj * pj)
    return err * err


class MicrocolumnModule:
    """Single isomorphic cortical-striatal microcolumn (can run raw or with lateral inhibition)."""

    def __init__(self, n_in: int, n_act: int, H: int, seed: int):
        # Reuse exact InhibitoryPathway container (when suppressed_id == -1, acts as pure Excitatory via aWalt!)
        self.p = s4.InhibitoryPathway(n_in=n_in, n_act=n_act, H=H, seed=seed)
        self.suppressed_id = -1  # Permanent continuous lateral-inhibition target (-1 => pure output)

    def reset_weights(self, seed: int) -> None:
        self.p = s4.InhibitoryPathway(n_in=self.p.n_in, n_act=self.p.n_act, H=self.p.H, seed=seed)
        self.suppressed_id = -1

    def flat_actor_weights(self) -> np.ndarray:
        p = self.p
        return np.concatenate([
            p.aW1.ravel(), p.ab1.ravel(), p.aW2.ravel(), p.ab2.ravel(),
            p.aWg.ravel(), p.abg.ravel(), p.aWalt.ravel(), p.abalt.ravel(),
            p.aWsd.ravel(), p.absd.ravel(),
        ]).astype(np.float64)


class MetaplasticMicrocolumnLayer:
    """
    Zero-Matrix-Inversion, Zero-Glue Heterogeneous Learning Timing L3:
      - K=6 isomorphic microcolumns: 0..4 consolidatable (m_max=0.98), 5 permanent fast (m_max=0.20).
      - Strictly O(M) zero-bias odd-function cross-modal diagonal-precision outcome predictors.
      - Unified competence-earned conservatism m_i gates ALL synapses via eta_i = (1 - m_i)^2.
      - All-elder min-error major-shift signal M_global (NE), hippocampal fast-column seeding into
        1 sleeping blank column, continuous lateral inhibition suppressed_id[i], and obsolete-elder recycling.
    """

    def __init__(self, n_in: int, mem_dim: int, body_dim: int = 10, H: int = 64, K_slow: int = 5, seed: int = 1):
        self.K_slow = K_slow
        self.K = K_slow + 1  # Last index (K_slow = 5) is permanent fast subpopulation
        self.fast_idx = K_slow
        self.mem_dim = mem_dim
        self.body_dim = body_dim
        self.n_cm = 64
        self.M = self.n_cm + mem_dim + body_dim  # Strictly ZERO constant bias!
        self.seed = seed

        rng = np.random.default_rng(seed * 977 + 31)
        scales = np.concatenate([
            np.full(self.n_cm // 3, 0.8),
            np.full(self.n_cm // 3, 1.3),
            np.full(self.n_cm - 2 * (self.n_cm // 3), 2.0),
        ])
        self.U_mem = (rng.standard_normal((self.n_cm, mem_dim)) / math.sqrt(float(mem_dim)) * scales[:, None]).astype(np.float64)
        self.V_body = (rng.standard_normal((self.n_cm, body_dim)) / math.sqrt(float(body_dim)) * scales[:, None]).astype(np.float64)
        self.phi_buf = np.empty(self.M, dtype=np.float64)

        self.cols = [MicrocolumnModule(n_in=n_in, n_act=2, H=H, seed=seed * 53 + 10 + i) for i in range(self.K)]
        self.d_init = 1.0
        self.W_pred = np.zeros((self.K, self.M), dtype=np.float64)
        self.D_prec = np.ones((self.K, self.M), dtype=np.float64) * self.d_init

        self.m = np.zeros(self.K, dtype=np.float64)
        self.m_max = np.array([0.98] * K_slow + [0.20], dtype=np.float64)
        self.r_ema = np.zeros(self.K, dtype=np.float64)
        self.s = np.zeros(self.K, dtype=np.float64)
        self.u = np.zeros(self.K, dtype=np.float64)
        self.awake = np.zeros(self.K, dtype=bool)
        self.awake[0] = True  # Initial symmetry-broken seed column
        self.awake[self.fast_idx] = True

        self.active_k = 0
        self.L_short = 0.0
        self.L_long = 0.0
        self.M_global = 0.0
        self.fast_dom_ema = 0.0
        self.n_recruits = 0
        self.n_switches = 0
        self.n_recycles = 0
        self.recycle_seed_ctr = 0

    def eta_eff(self, k: int) -> float:
        om = 1.0 - float(self.m[k])
        return om * om

    def active_slow_count(self) -> int:
        return int(np.sum(self.awake[:self.K_slow]))

    def observe_terminal(self, h_mem: np.ndarray, o_body: np.ndarray, r_term: float) -> Tuple[int, bool]:
        """Purely local O(M) terminal metaplastic update (ZERO matrix inversion, ZERO procedural lock glue!)."""
        build_zero_bias_cm_phi_njit(h_mem, o_body, self.U_mem, self.V_body, self.phi_buf)
        phi = self.phi_buf
        prev_k = self.active_k
        sig2 = 0.50

        # 1) Score all K columns locally
        errs = np.empty(self.K, dtype=np.float64)
        for i in range(self.K):
            pred = float(np.dot(self.W_pred[i], phi))
            errs[i] = (r_term - pred) ** 2

        # 2) All-elder min-error major-shift signal M_global (immune to fast-column premature extinguish!)
        elder_min = 1e9
        has_elder = False
        best_elder_k = -1
        for i in range(self.K_slow):
            if self.m[i] > 0.50:
                has_elder = True
                w_err = float(self.m[i]) * float(errs[i])
                if w_err < elder_min:
                    elder_min = w_err
                    best_elder_k = i
        L_shock = elder_min if has_elder else 0.0
        self.L_short = 0.65 * self.L_short + 0.35 * L_shock
        self.L_long = 0.98 * self.L_long + 0.02 * L_shock
        mg_lg = (self.L_short - max(0.90, self.L_long + 0.50)) / 0.25
        self.M_global = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, mg_lg))))

        # 3) Update active column's dual-competence conservatism m[prev_k] (performance-earned ONLY!)
        self.r_ema[prev_k] = 0.95 * self.r_ema[prev_k] + 0.05 * r_term
        sig_e = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, (0.45 - errs[prev_k]) / 0.12))))
        sig_r = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, (self.r_ema[prev_k] - 0.55) / 0.10))))
        good = sig_e * sig_r
        self.m[prev_k] = min(self.m_max[prev_k], self.m[prev_k] + 0.007 * good)

        # 4) Competitive O(M) diagonal-precision prediction updates:
        #    - Active column updates with its own metaplastic gate (1 - m[prev_k])^2 (elders naturally freeze!)
        #    - Permanent fast column always tracks with gentle forgetting (decay_d=0.06)
        eta_prev = self.eta_eff(prev_k)
        if prev_k < self.K_slow:
            diag_prec_update_njit(self.W_pred[prev_k], self.D_prec[prev_k], phi, r_term, eta_prev, 0.0, self.d_init)
        eta_fast = self.eta_eff(self.fast_idx)
        diag_prec_update_njit(self.W_pred[self.fast_idx], self.D_prec[self.fast_idx], phi, r_term, eta_fast, 0.06, self.d_init)

        # 5) Check whether any awake consolidatable column is currently immature (single-wakeup guard)
        has_growing_slow = False
        for i in range(self.K_slow):
            if self.awake[i] and self.m[i] < 0.50:
                has_growing_slow = True
                break

        # 6) Update leaky local support potentials s[i] for awake columns + fast column
        lam_s = 0.78
        for i in range(self.K):
            if self.awake[i]:
                occ = 0.45 if i == self.fast_idx else 0.0
                ll = -0.5 * min(6.0, errs[i]) / sig2 - occ
                self.s[i] = lam_s * self.s[i] + (1.0 - lam_s) * ll
            else:
                self.s[i] = -10.0

        # Track whether permanent fast column is outperforming all awake slow columns under major shift
        best_awake_slow = max(range(self.K_slow), key=lambda i: self.s[i] if self.awake[i] else -1e9)
        fast_adv = float(self.s[self.fast_idx] - self.s[best_awake_slow])
        if (not has_growing_slow) and (self.M_global > 0.55) and (fast_adv > 0.15):
            self.fast_dom_ema = 0.75 * self.fast_dom_ema + 0.25 * 1.0
        else:
            self.fast_dom_ema *= 0.75

        switched = False
        # 7) Hippocampal fast-column seeding into 1 blank consolidatable column (or obsolete-elder recycle!)
        if (not has_growing_slow) and (self.M_global > 0.65) and (self.fast_dom_ema > 0.55):
            # Find first sleeping blank consolidatable column
            target_j = -1
            for i in range(self.K_slow):
                if not self.awake[i]:
                    target_j = i
                    break
            # Obsolete-elder recycling if all consolidatable slots are elders!
            if target_j < 0:
                min_u = 1e9
                for i in range(self.K_slow):
                    if i != prev_k and self.u[i] < min_u:
                        min_u = self.u[i]
                        target_j = i
                if target_j >= 0:
                    self.recycle_seed_ctr += 1
                    self.cols[target_j].reset_weights(self.seed * 701 + self.recycle_seed_ctr)
                    self.m[target_j] = 0.0
                    self.r_ema[target_j] = 0.0
                    self.n_recycles += 1

            if target_j >= 0:
                # Seed fresh cortical column from fast column's prediction & set permanent lateral inhibition target!
                self.awake[target_j] = True
                self.W_pred[target_j] = self.W_pred[self.fast_idx].copy()
                self.D_prec[target_j] = np.ones(self.M, dtype=np.float64) * 1.5
                self.m[target_j] = 0.0
                self.r_ema[target_j] = 0.0
                self.s[target_j] = float(self.s[self.fast_idx]) + 0.45
                # Record permanent continuous lateral inhibition target (the failing elder!)
                sup_k = prev_k if (prev_k < self.K_slow and self.m[prev_k] > 0.50) else best_elder_k
                self.cols[target_j].suppressed_id = int(sup_k)
                self.active_k = target_j
                self.fast_dom_ema = 0.0
                self.n_recruits += 1
                self.n_switches += 1
                switched = True

        # 8) Natural same-layer competition with cortical self-excitation hysteresis (eliminates single-trial noise jitter!)
        if not switched:
            # Winner among awake slow columns (permanent fast column acts as agile sensor/seeder, not permanent policy)
            cand_k = best_awake_slow
            # With sig2=0.50, lam_s=0.78: single-trial noise shift ~0.40 << 0.85, true reversal shift ~0.73/trial -> 4-6 trial switch!
            if cand_k != self.active_k and (self.s[cand_k] > self.s[self.active_k] + 0.85):
                # Do not abandon an immature growing column unless switching to a clearly accurate MATURE elder
                if (self.m[self.active_k] >= 0.50) or (self.m[cand_k] >= 0.50 and errs[cand_k] < 0.70):
                    self.active_k = cand_k
                    self.n_switches += 1
                    switched = True

        # 9) Usage EMA update (use-it-or-lose-it)
        self.u *= 0.998
        self.u[self.active_k] += 0.002

        return self.active_k, switched


# ==============================================================================
# 3. Unified V2 Streaming Agent Runner (Supports All 6 Models + --models Filter)
# ==============================================================================

MODELS_V2 = [
    "Stream_AC",
    "Stream_AC_DeepMem",
    "UEB_v2_NoReplay",
    "UEB_v2_NoInhib",
    "UEB_v2_NoDeepMem",
    "UEB_v2_Full",
]


def run_agent_v2(
    model_name: str,
    seed: int,
    seg_trials: int = 1000,
    verbose: bool = True,
) -> Dict[str, object]:
    t0 = time.time()
    env = s4.DelayedReversalReacherEnv(seg_trials=seg_trials, seed=seed)
    rng = np.random.default_rng(seed * 4099 + 19)

    use_l1l2 = model_name in ("Stream_AC_DeepMem", "UEB_v2_NoReplay", "UEB_v2_NoInhib", "UEB_v2_Full")
    use_l1_only = (model_name == "UEB_v2_NoDeepMem")
    use_meta_l3 = model_name in ("UEB_v2_NoReplay", "UEB_v2_NoDeepMem", "UEB_v2_Full")
    use_replay = model_name in ("UEB_v2_NoInhib", "UEB_v2_NoDeepMem", "UEB_v2_Full")

    frontend: Optional[MetaplasticFrontendV2] = None
    if use_l1l2:
        frontend = MetaplasticFrontendV2(seed=seed, use_deep_mem=True)
        n_in = 8 + 24
    elif use_l1_only:
        frontend = MetaplasticFrontendV2(seed=seed, use_deep_mem=False)
        n_in = 8 + 16
    else:
        n_in = 17

    H = 64
    gamma = 0.98
    lamda = 0.85
    lr_p = 1.0
    lr_v = 1.0
    kappa_p = 3.0
    kappa_v = 2.0
    entropy_coeff = 0.015

    prop_norm = s4.CausalNormalizer(8)
    raw_norm = s4.CausalNormalizer(17)

    # For meta-L3 models use K=6 isomorphic microcolumns; for single-column baselines use exact ExcitatoryPathway
    l3_meta: Optional[MetaplasticMicrocolumnLayer] = None
    single_E: Optional[s4.ExcitatoryPathway] = None
    if use_meta_l3:
        mem_d = frontend.mem_dim if frontend is not None else 17
        l3_meta = MetaplasticMicrocolumnLayer(n_in=n_in, mem_dim=mem_d, body_dim=10, H=H, K_slow=5, seed=seed)
    else:
        single_E = s4.ExcitatoryPathway(n_in=n_in, n_act=2, H=H, seed=seed * 53 + 1)

    replay = s4.BoundedCompressedReplayStore(max_slots=32 if use_replay else 0, max_nodes=8)

    # Pre-allocated buffers
    mu_sup_buf = np.empty(2, dtype=np.float32)
    sd_sup_buf = np.empty(2, dtype=np.float32)
    mu_eff_buf = np.empty(2, dtype=np.float32)
    sd_eff_buf = np.empty(2, dtype=np.float32)
    g_buf = np.empty(2, dtype=np.float32)
    mu_alt_buf = np.empty(2, dtype=np.float32)
    o_body_buf = np.empty(10, dtype=np.float32)

    K_track = l3_meta.K_slow if l3_meta is not None else 1
    trial_returns: List[float] = []
    trial_outcomes: List[str] = []
    trial_ctxs: List[int] = []
    seg_ctx_counts = [[0] * K_track for _ in range(len(s4.SCHEDULE))]

    W_E_seg1_start: Optional[np.ndarray] = None
    W_E_seg1_end: Optional[np.ndarray] = None
    n_recruits_at_seg2_start = -1

    active_k = 0
    replay_cooldown = 0
    n_nan = 0; n_inf = 0; total_steps = 0; n_replay_triggers = 0
    s_prop_hold_sum = 0.0; s_prop_hold_cnt = 0
    s_prop_reach_sum = 0.0; s_prop_reach_cnt = 0
    s_prop_rep_sum = 0.0

    a_prev = np.zeros(2, dtype=np.float32)
    a_ema = np.zeros(2, dtype=np.float32)

    def encode_state(obs_v: np.ndarray, a_p: np.ndarray, learn_fe: bool) -> Tuple[np.ndarray, np.ndarray, float, float]:
        if frontend is not None:
            h_mem, s_ext, s_prop, _ = frontend.step(obs_v, a_p, learn=learn_fe)
            op_n = prop_norm.norm(obs_v[0:8], update=learn_fe)
            z_out = np.empty(n_in, dtype=np.float32)
            z_out[0:8] = op_n
            z_out[8:] = h_mem
            return z_out, h_mem.copy(), s_ext, s_prop
        else:
            z_v = raw_norm.norm(obs_v, update=learn_fe)
            return z_v, z_v, 0.0, 0.0

    def forward_column(z_v: np.ndarray, k_id: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (mu_eff, sd_eff, mu_sup_snap) for column k_id."""
        if not use_meta_l3:
            s4.actor_forward_params(
                z_v,
                single_E.aW1, single_E.ab1, single_E.aW2, single_E.ab2,
                single_E.aWmu, single_E.abmu, single_E.aWsd, single_E.absd,
                mu_eff_buf, sd_eff_buf,
            )
            return mu_eff_buf, sd_eff_buf, np.zeros(2, dtype=np.float32)

        col = l3_meta.cols[k_id]
        p = col.p
        sup_id = col.suppressed_id
        if sup_id < 0:
            # Pure output via aWalt/aWsd (equivalent to ExcitatoryPathway)
            s4.actor_forward_params(
                z_v,
                p.aW1, p.ab1, p.aW2, p.ab2,
                p.aWalt, p.abalt, p.aWsd, p.absd,
                mu_eff_buf, sd_eff_buf,
            )
            return mu_eff_buf, sd_eff_buf, np.zeros(2, dtype=np.float32)
        else:
            # Compute suppressed elder's output (strict stop-gradient + tanh inside kernel!)
            sp = l3_meta.cols[sup_id].p
            s4.actor_forward_params(
                z_v,
                sp.aW1, sp.ab1, sp.aW2, sp.ab2,
                sp.aWalt, sp.abalt, sp.aWsd, sp.absd,
                mu_sup_buf, sd_sup_buf,
            )
            s4.inhib_actor_forward_params(
                z_v, mu_sup_buf,
                p.aW1, p.ab1, p.aW2, p.ab2,
                p.aWg, p.abg, p.aWalt, p.abalt, p.aWsd, p.absd,
                mu_eff_buf, sd_eff_buf, g_buf, mu_alt_buf,
            )
            return mu_eff_buf, sd_eff_buf, mu_sup_buf.copy()

    def critic_val(z_v: np.ndarray, k_id: int) -> float:
        if not use_meta_l3:
            return s4.critic_forward(z_v, single_E.cW1, single_E.cb1, single_E.cW2, single_E.cb2, single_E.cWo, single_E.cbo)
        p = l3_meta.cols[k_id].p
        return s4.critic_forward(z_v, p.cW1, p.cb1, p.cW2, p.cb2, p.cWo, p.cbo)

    def update_column(
        k_id: int,
        z_v: np.ndarray,
        mu_sup_v: np.ndarray,
        act_v: np.ndarray,
        rew_v: float,
        z_next_v: np.ndarray,
        dm_v: float,
        reset_tr: bool,
        g_eff_v: float,
        lam_v: float,
        lr_p_eff: float,
        lr_v_eff: float,
        kp_v: float,
        kv_v: float,
        act_w: float,
        use_tr: bool,
    ) -> Tuple[float, int, int]:
        if not use_meta_l3:
            return s4.stream_ac_update_step(
                z_v, act_v, rew_v, z_next_v, dm_v, reset_tr,
                g_eff_v, lam_v, lr_p_eff, lr_v_eff, kp_v, kv_v, entropy_coeff, act_w, use_tr,
                single_E.aW1, single_E.ab1, single_E.aW2, single_E.ab2,
                single_E.aWmu, single_E.abmu, single_E.aWsd, single_E.absd,
                single_E.eaW1, single_E.eab1, single_E.eaW2, single_E.eab2,
                single_E.eaWmu, single_E.eabmu, single_E.eaWsd, single_E.eabsd,
                single_E.cW1, single_E.cb1, single_E.cW2, single_E.cb2, single_E.cWo, single_E.cbo,
                single_E.ecW1, single_E.ecb1, single_E.ecW2, single_E.ecb2, single_E.ecWo, single_E.ecbo,
            )
        col = l3_meta.cols[k_id]
        p = col.p
        if col.suppressed_id < 0:
            return s4.stream_ac_update_step(
                z_v, act_v, rew_v, z_next_v, dm_v, reset_tr,
                g_eff_v, lam_v, lr_p_eff, lr_v_eff, kp_v, kv_v, entropy_coeff, act_w, use_tr,
                p.aW1, p.ab1, p.aW2, p.ab2, p.aWalt, p.abalt, p.aWsd, p.absd,
                p.eaW1, p.eab1, p.eaW2, p.eab2, p.eaWalt, p.eabalt, p.eaWsd, p.eabsd,
                p.cW1, p.cb1, p.cW2, p.cb2, p.cWo, p.cbo,
                p.ecW1, p.ecb1, p.ecW2, p.ecb2, p.ecWo, p.ecbo,
            )
        else:
            return s4.inhib_ac_update_step(
                z_v, mu_sup_v, act_v, rew_v, z_next_v, dm_v, reset_tr,
                g_eff_v, lam_v, lr_p_eff, lr_v_eff, kp_v, kv_v, entropy_coeff, act_w, use_tr,
                p.aW1, p.ab1, p.aW2, p.ab2,
                p.aWg, p.abg, p.aWalt, p.abalt, p.aWsd, p.absd,
                p.eaW1, p.eab1, p.eaW2, p.eab2,
                p.eaWg, p.eabg, p.eaWalt, p.eabalt, p.eaWsd, p.eabsd,
                p.cW1, p.cb1, p.cW2, p.cb2, p.cWo, p.cbo,
                p.ecW1, p.ecb1, p.ecW2, p.ecb2, p.ecWo, p.ecbo,
            )

    def replay_one_slot(slot_idx: int) -> Tuple[int, int]:
        """Metaplasticity-gated Reverse lambda-Return positive-surprise self-imitation replay."""
        sl = replay.slots[slot_idx]
        nodes = sl["nodes"]
        c_slot = int(sl["c"])
        # Natural metaplastic gate: elders (m -> 0.98) automatically immune, young columns (m ~ 0) absorb full speed!
        eta_meta = l3_meta.eta_eff(c_slot) if use_meta_l3 else 1.0
        if eta_meta < 0.01:
            replay.update_after_replay(slot_idx, 0.0)
            return 0, 0

        lam_rep = 0.85
        G_next = 0.0
        max_pos_adv = 0.0
        nn_tot = 0; ni_tot = 0
        for j in range(len(nodes) - 1, -1, -1):
            nd = nodes[j]
            z_j = nd["z"]; a_j = nd["a"]; lp_old = float(nd["log_pi"])
            r_j = float(nd["r"]); zp_j = nd["z_next"]; dt_j = int(nd["dt"])
            done_j = bool(nd["done"]); c_j = int(nd["c"])
            if use_meta_l3 and c_j != active_k:
                continue
            g_eff = gamma ** dt_j
            if done_j:
                G_j = r_j
            else:
                v_next = critic_val(zp_j, c_j)
                G_j = r_j + g_eff * ((1.0 - lam_rep) * v_next + lam_rep * G_next)
            G_next = G_j

            v_curr = critic_val(z_j, c_j)
            adv_j = G_j - v_curr
            if adv_j <= 0.15:
                continue
            if adv_j > max_pos_adv:
                max_pos_adv = adv_j

            mu_c, sd_c, mu_sup_c = forward_column(z_j, c_j)
            lp_cur = s4.gaussian_log_prob(a_j, mu_c, sd_c)
            ratio = math.exp(max(-6.0, min(6.0, lp_cur - lp_old)))
            is_w = (min(1.0, ratio) / math.sqrt(float(max(1, dt_j)))) if ratio >= 0.35 else 0.0
            # Calibrated trace-free ObGD (gentle damping: kappa_p=15, kappa_v=9, lr=0.55 * eta_meta, dpsd=0)
            _, nn, ni = update_column(
                c_j, z_j, mu_sup_c, a_j, G_j, zp_j, 0.0, False,
                g_eff, 0.0, 0.55 * lr_p * eta_meta, 0.55 * lr_v * eta_meta,
                15.0, 9.0, is_w, False,
            )
            nn_tot += nn; ni_tot += ni
        replay.update_after_replay(slot_idx, max_pos_adv)
        return nn_tot, ni_tot

    # --- Main Continuous Single-Pass Lifetime Loop ---
    for trial in range(env.total_trials):
        seg_idx = min(trial // seg_trials, len(s4.SCHEDULE) - 1)
        if seg_idx == 1 and W_E_seg1_start is None:
            W_E_seg1_start = l3_meta.cols[0].flat_actor_weights() if use_meta_l3 else single_E.flat_actor_weights()
        if seg_idx == 2 and n_recruits_at_seg2_start < 0:
            n_recruits_at_seg2_start = int(l3_meta.n_recruits if use_meta_l3 else 0)

        obs, _ = env.reset_trial(first=(trial == 0))
        z_curr, h_curr, s_ext, s_prop = encode_state(obs, a_prev, learn_fe=True)
        replay.reset_draft()
        if use_meta_l3:
            for col in l3_meta.cols:
                col.p.zero_traces()
        else:
            single_E.zero_traces()

        ep_ret = 0.0
        last_outcome = "timeout"

        while True:
            total_steps += 1
            if replay_cooldown > 0:
                replay_cooldown -= 1

            is_go = (float(obs[16]) > 0.5)
            was_jump = frontend.last_was_jump if frontend is not None else False
            if not is_go:
                if not was_jump:
                    s_prop_hold_sum += s_prop; s_prop_hold_cnt += 1
            else:
                if not was_jump:
                    s_prop_reach_sum += s_prop; s_prop_reach_cnt += 1

            # Purely internal dual-surprise quiescent-gap replay (ZERO t, ZERO is_go!)
            if use_replay and replay_cooldown == 0 and (s_ext < 0.15) and (s_prop < 0.60):
                replayed_any = False
                for _ in range(2):
                    sl_idx = replay.select_slot_index(active_k)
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
                mu_c, sd_c, mu_sup_snap = forward_column(z_curr, active_k)
                eps = rng.standard_normal(2).astype(np.float32)
                act = (mu_c + sd_c * eps).astype(np.float32)
                log_pi = float(s4.gaussian_log_prob(act, mu_c, sd_c))
            else:
                act = np.zeros(2, dtype=np.float32)
                log_pi = 0.0
                mu_sup_snap = np.zeros(2, dtype=np.float32)

            obs_next, rew, terminated, truncated, info = env.step(act)
            done = terminated or truncated
            ep_ret += rew
            a_clip = np.clip(act, -1.0, 1.0).astype(np.float32)
            a_ema = (0.75 * a_ema + 0.25 * a_clip).astype(np.float32) if is_go else (0.90 * a_ema).astype(np.float32)

            z_next, h_next, s_ext_next, s_prop_next = encode_state(obs_next, a_clip, learn_fe=True)

            if use_replay and is_go:
                replay.record_online_step(z_curr, act, log_pi, rew, z_next, done, active_k)

            prev_k = active_k
            switched = False
            if done:
                last_outcome = str(info["outcome"])  # Evaluation logging ONLY (never read by agent)
                if use_meta_l3 and abs(rew) > 0.75:
                    op_end_n = prop_norm.norm(obs_next[0:8], update=False)
                    o_body_buf[0:8] = op_end_n
                    o_body_buf[8:10] = a_ema
                    active_k, switched = l3_meta.observe_terminal(h_next, o_body_buf, rew)

            # Online column update naturally gated by eta_eff = (1 - m[prev_k])^2 (ZERO manual if-lock!)
            delta_step = 0.0
            eta_online = l3_meta.eta_eff(prev_k) if use_meta_l3 else 1.0
            if is_go:
                dm = 0.0 if done else 1.0
                if eta_online > 1e-5:
                    delta_step, nn, ni = update_column(
                        prev_k, z_curr, mu_sup_snap, act, rew, z_next, dm, done,
                        gamma, lamda, lr_p * eta_online, lr_v * eta_online,
                        kappa_p, kappa_v, 1.0, True,
                    )
                    n_nan += nn; n_inf += ni
                else:
                    delta_step = rew - critic_val(z_curr, prev_k)
                    if done and use_meta_l3:
                        l3_meta.cols[prev_k].p.zero_traces()

            if done:
                if use_replay:
                    if (not switched) and (eta_online > 0.05) and (rew > 0.75) and (delta_step > 0.25):
                        replay.commit_terminal(float(delta_step), prev_k, theta_admit=0.25)
                    else:
                        replay.reset_draft()
                obs = obs_next
                a_prev = a_clip
                break
            else:
                obs = obs_next; z_curr = z_next; h_curr = h_next
                s_ext = s_ext_next; s_prop = s_prop_next; a_prev = a_clip

        trial_returns.append(float(ep_ret))
        trial_outcomes.append(last_outcome)
        trial_ctxs.append(active_k)
        seg_ctx_counts[seg_idx][active_k] += 1

        if seg_idx == 1 and (trial + 1) == 2 * seg_trials:
            W_E_seg1_end = l3_meta.cols[0].flat_actor_weights() if use_meta_l3 else single_E.flat_actor_weights()

    env.close()
    elapsed = time.time() - t0

    w_e_drift = 0.0
    if W_E_seg1_start is not None and W_E_seg1_end is not None:
        w_e_drift = float(np.linalg.norm(W_E_seg1_end - W_E_seg1_start) / (np.linalg.norm(W_E_seg1_start) + 1e-8))

    if use_meta_l3:
        max_w = max(l3_meta.cols[i].p.max_abs_weight() for i in range(l3_meta.K_slow) if l3_meta.awake[i])
        n_act_ctx = l3_meta.active_slow_count()
        n_rec_tot = int(l3_meta.n_recruits)
        n_sw = int(l3_meta.n_switches)
        n_recyc = int(l3_meta.n_recycles)
        final_m = [round(float(x), 3) for x in l3_meta.m]
    else:
        max_w = single_E.max_abs_weight()
        n_act_ctx = 1; n_rec_tot = 0; n_sw = 0; n_recyc = 0; final_m = [0.0]

    seg_stats = []
    for s_i, reg in enumerate(s4.SCHEDULE):
        s0 = s_i * seg_trials; s1 = (s_i + 1) * seg_trials
        rets = trial_returns[s0:s1]; outs = trial_outcomes[s0:s1]; ctxs = trial_ctxs[s0:s1]
        rec_k = min(100, len(rets)); ss_k = min(200, len(rets))
        to_rate = sum(1 for o in outs if o == "timeout") / max(1, len(outs))
        corr_rate = sum(1 for o in outs if o == "correct") / max(1, len(outs))
        c0_rec_trial = -1
        if reg == "R+" and s_i > 0:
            for k_i, c_v in enumerate(ctxs):
                if c_v == 0:
                    c0_rec_trial = k_i + 1
                    break
        seg_stats.append({
            "seg_idx": s_i, "rule": reg,
            "mean_ret": round(float(np.mean(rets)), 4),
            "rec100": round(float(np.mean(rets[:rec_k])), 4),
            "steady200": round(float(np.mean(rets[-ss_k:])), 4),
            "timeout_rate": round(to_rate, 4),
            "correct_rate": round(corr_rate, 4),
            "c0_recovery_trial": c0_rec_trial,
            "ctx_counts": seg_ctx_counts[s_i][:max(1, n_act_ctx)],
        })

    c1_rec = float(np.mean([seg_stats[0]["rec100"], seg_stats[1]["rec100"]]))
    c23_rec = float(np.mean([seg_stats[i]["rec100"] for i in [2, 3, 4, 5]]))
    savings = c23_rec - c1_rec
    overall = float(np.mean(trial_returns))
    steady_rp = float(np.mean([seg_stats[i]["steady200"] for i in [0, 2, 4]]))
    steady_rm = float(np.mean([seg_stats[i]["steady200"] for i in [1, 3, 5]]))

    t_to_050 = seg_trials
    seg0_r = trial_returns[:seg_trials]
    for i in range(49, len(seg0_r)):
        if float(np.mean(seg0_r[i - 49:i + 1])) >= 0.50:
            t_to_050 = i + 1
            break

    n_rec_c23 = (n_rec_tot - n_recruits_at_seg2_start) if n_recruits_at_seg2_start >= 0 else 0
    seg0_c0_frac = seg_ctx_counts[0][0] / float(max(1, seg_trials))
    c23_rp_c0_frac = (seg_ctx_counts[2][0] + seg_ctx_counts[4][0]) / float(max(1, 2 * seg_trials))
    if n_act_ctx > 1:
        best_rev_c = max(range(1, n_act_ctx), key=lambda c: seg_ctx_counts[3][c] + seg_ctx_counts[5][c])
        c23_rm_crev_frac = (seg_ctx_counts[3][best_rev_c] + seg_ctx_counts[5][best_rev_c]) / float(max(1, 2 * seg_trials))
    else:
        best_rev_c = 0; c23_rm_crev_frac = 0.0
    c0_rec_mean = float(np.mean([v if v > 0 else seg_trials for v in [seg_stats[2]["c0_recovery_trial"], seg_stats[4]["c0_recovery_trial"]]]))

    if verbose:
        print(
            f"[{model_name:18s} | s={seed}] overall={overall:+.3f} | "
            f"ss(R+/R-)={steady_rp:+.3f}/{steady_rm:+.3f} | "
            f"rec100(C1/C23)={c1_rec:+.3f}/{c23_rec:+.3f} (sav={savings:+.3f}) | "
            f"t@0.5={t_to_050:4d} | dWE={w_e_drift:.4f} | A={n_act_ctx} rec23={n_rec_c23} sw={n_sw} "
            f"m={final_m[:3]} rep/tr={n_replay_triggers/max(1,env.total_trials):.2f} "
            f"maxW={max_w:.2f} nan={n_nan} t={elapsed:.1f}s ({total_steps/max(elapsed,1e-6):.0f}/s)",
            flush=True,
        )

    return {
        "model": model_name, "seed": seed, "seg_trials": seg_trials,
        "total_trials": env.total_trials, "total_steps": total_steps,
        "overall_mean_ret": round(overall, 4),
        "steady200_Rplus": round(steady_rp, 4),
        "steady200_Rminus": round(steady_rm, 4),
        "rec100_C1": round(c1_rec, 4), "rec100_C23": round(c23_rec, 4),
        "savings": round(savings, 4),
        "trials_to_050_seg0": int(t_to_050),
        "W_E_seg1_drift": round(w_e_drift, 6),
        "n_active_contexts": int(n_act_ctx),
        "n_recruits": n_rec_tot, "n_recruits_c23": int(n_rec_c23),
        "n_switches": n_sw, "n_recycles": n_recyc,
        "final_conservatism_m": final_m,
        "seg0_c0_frac": round(seg0_c0_frac, 4),
        "c23_rp_c0_frac": round(c23_rp_c0_frac, 4),
        "c23_rm_crev_frac": round(c23_rm_crev_frac, 4),
        "c23_rm_crev_id": int(best_rev_c),
        "c0_recovery_seg24_mean": round(c0_rec_mean, 2),
        "replay_triggers_per_trial": round(n_replay_triggers / max(1, env.total_trials), 3),
        "replay_total_admitted": int(replay.total_admitted),
        "s_prop_hold_mean": round(s_prop_hold_sum / max(1, s_prop_hold_cnt), 4),
        "s_prop_reach_mean": round(s_prop_reach_sum / max(1, s_prop_reach_cnt), 4),
        "s_prop_at_replay_mean": round(s_prop_rep_sum / max(1, n_replay_triggers), 4),
        "max_abs_weight": round(max_w, 4),
        "n_nan": int(n_nan), "n_inf": int(n_inf),
        "elapsed_s": round(elapsed, 2),
        "steps_per_sec": round(total_steps / max(elapsed, 1e-6), 1),
        "segments": seg_stats,
    }


# ==============================================================================
# 4. Step 1 Fast Audit (~60s): Gate 0 + 6,000-Trial Drift + Zero-Bias Diag-NLMS Q4 + Speed
# ==============================================================================

def run_step1_audit(seed: int = 1) -> Dict[str, object]:
    t_all = time.time()
    print("=== [STEP 1 AUDIT] Gate 0 + 6,000-Trial Drift + Zero-Bias Diag-NLMS Q4 + Numba Speed ===", flush=True)

    # 1) Gate 0 + 6,000-trial unbroken L1+L2 check in ONE single 6,000-trial pass!
    env = s4.DelayedReversalReacherEnv(seg_trials=1000, seed=seed + 100)
    rng = np.random.default_rng(seed * 2027)
    fe_deep = MetaplasticFrontendV2(seed=seed, use_deep_mem=True)
    fe_nodm = MetaplasticFrontendV2(seed=seed, use_deep_mem=False)

    # Warmup JIT
    _o0, _ = env.reset_trial(first=True)
    fe_deep.step(_o0, np.zeros(2, dtype=np.float32), learn=False)
    fe_nodm.step(_o0, np.zeros(2, dtype=np.float32), learn=False)
    env.close()

    # Idle & symmetry check
    sym_err = abs(float(np.linalg.norm(np.array([0.0, 0.20]) - s4.TARGET_LEFT)) -
                  float(np.linalg.norm(np.array([0.0, 0.20]) - s4.TARGET_RIGHT)))
    env_i = s4.DelayedReversalReacherEnv(seg_trials=40, seed=seed)
    idle_rets = []
    for tr in range(40):
        env_i.reset_trial(first=(tr == 0))
        tot = 0.0
        while True:
            _, r, tm, tc, _ = env_i.step(np.zeros(2, dtype=np.float32))
            tot += r
            if tm or tc:
                break
        idle_rets.append(tot)
    idle_mean = float(np.mean(idle_rets))
    env_i.close()

    # Main 6,000-trial continuous unbroken stream
    t_q1 = time.time()
    env = s4.DelayedReversalReacherEnv(seg_trials=1000, seed=seed + 100)
    fe_deep = MetaplasticFrontendV2(seed=seed, use_deep_mem=True)
    fe_nodm = MetaplasticFrontendV2(seed=seed, use_deep_mem=False)

    checkpoints = [1000, 2000, 3000, 4000, 5000, 6000]
    win = 400
    buf_og, buf_dg, buf_de, buf_ng, buf_y = [], [], [], [], []
    g_sig_vals, g_noise_vals, sp_hold, sp_reach = [], [], [], []
    rep_trig_1k = 0; cooldown = 0
    hits_1k = 0; left_1k = 0
    a_prev = np.zeros(2, dtype=np.float32)

    q1_curve = []
    g0_metrics = {}

    for tr in range(1, 6001):
        obs, info0 = env.reset_trial(first=(tr == 1))
        cue = int(info0["cue"])
        h_d, s_ext, s_prop, _ = fe_deep.step(obs, a_prev, learn=True)
        h_n, _, _, _ = fe_nodm.step(obs, a_prev, learn=True)
        got_go = False
        need_store = any((cp - win < tr <= cp) for cp in checkpoints)

        while True:
            if tr <= 1000:
                if cooldown > 0:
                    cooldown -= 1
                is_go = float(obs[16]) > 0.5
                if not is_go:
                    if not fe_deep.last_was_jump:
                        sp_hold.append(s_prop)
                    if env.t < s4.CUE_STEPS:
                        g_sig_vals.append(float(np.mean(fe_deep.g_coh[0:4])))
                else:
                    if not fe_deep.last_was_jump:
                        sp_reach.append(s_prop)
                g_noise_vals.append(float(np.mean(fe_deep.g_coh[4:8])))
                if cooldown == 0 and s_ext < 0.15 and s_prop < 0.60:
                    rep_trig_1k += 1
                    cooldown = 8
            else:
                is_go = float(obs[16]) > 0.5

            if is_go and not got_go:
                got_go = True
                if need_store:
                    buf_og.append(obs.copy())
                    buf_dg.append(h_d.copy())
                    buf_ng.append(h_n.copy())
                    buf_y.append(cue)

            act = rng.standard_normal(2).astype(np.float32) if is_go else np.zeros(2, dtype=np.float32)
            obs_next, _, term, trunc, info = env.step(act)
            a_clip = np.clip(act, -1.0, 1.0).astype(np.float32)
            h_d, s_ext, s_prop, _ = fe_deep.step(obs_next, a_clip, learn=True)
            h_n, _, _, _ = fe_nodm.step(obs_next, a_clip, learn=True)
            a_prev = a_clip; obs = obs_next

            if term or trunc:
                if need_store:
                    buf_de.append(h_d.copy())
                if tr <= 1000 and info["outcome"] != "timeout":
                    hits_1k += 1
                    if info["tip"][0] < 0.0:
                        left_1k += 1
                break

        if tr in checkpoints:
            Xg = np.array(buf_dg[-win:], dtype=np.float64)
            Xe = np.array(buf_de[-win:], dtype=np.float64)
            yy = np.array(buf_y[-win:], dtype=np.int64)
            mid = win // 2
            acc_go = float(LogisticRegression(max_iter=500).fit(Xg[:mid], yy[:mid]).score(Xg[mid:], yy[mid:]))
            acc_end = float(LogisticRegression(max_iter=500).fit(Xe[:mid], yy[:mid]).score(Xe[mid:], yy[mid:]))
            rec = {
                "trial": tr,
                "cue_acc_go": round(acc_go, 4),
                "cue_acc_end": round(acc_end, 4),
                "l1_m_slow_mean": round(float(np.mean(fe_deep.m_proto[:12])), 3),
                "l1_m_fast_mean": round(float(np.mean(fe_deep.m_proto[12:])), 3),
                "l2_m_stat": [round(float(fe_deep.l2a["meta_state"][0]), 3), round(float(fe_deep.l2b["meta_state"][0]), 3)],
                "l1_g_sig": round(float(np.mean(fe_deep.g_coh[0:4])), 4),
                "l1_g_noise": round(float(np.mean(fe_deep.g_coh[4:8])), 4),
            }
            q1_curve.append(rec)
            print(
                f"  [Q1 tr={tr:4d}] acc(go/end)={acc_go:.3f}/{acc_end:.3f} | "
                f"L1 m(slow/fast)={rec['l1_m_slow_mean']:.3f}/{rec['l1_m_fast_mean']:.3f} | "
                f"L2 m_stat={rec['l2_m_stat']} | g(sig/noi)={rec['l1_g_sig']:.3f}/{rec['l1_g_noise']:.3f}",
                flush=True,
            )
            if tr == 1000:
                Xo = np.array(buf_og[-win:], dtype=np.float64)
                Xn = np.array(buf_ng[-win:], dtype=np.float64)
                g0_metrics["G0.1_obs_go_lin_acc"] = round(float(LogisticRegression(max_iter=500).fit(Xo[:mid], yy[:mid]).score(Xo[mid:], yy[mid:])), 4)
                g0_metrics["G0.1_obs_go_mlp_acc"] = round(float(MLPClassifier(hidden_layer_sizes=(64,), max_iter=300, random_state=seed).fit(Xo[:mid], yy[:mid]).score(Xo[mid:], yy[mid:])), 4)
                g0_metrics["G0.3_deep_go_lin_acc"] = round(acc_go, 4)
                g0_metrics["G0.3_deep_end_lin_acc"] = round(acc_end, 4)
                g0_metrics["G0.3_nodm_go_lin_acc"] = round(float(LogisticRegression(max_iter=500).fit(Xn[:mid], yy[:mid]).score(Xn[mid:], yy[mid:])), 4)
                g0_metrics["G0.2_dead_units"] = int(np.sum(fe_deep.win_counts == 0))
            buf_og.clear(); buf_dg.clear(); buf_de.clear(); buf_ng.clear(); buf_y.clear()
    env.close()

    # Pure white-noise drift test
    fe_noise = MetaplasticFrontendV2(seed=seed + 999, use_deep_mem=False)
    for _ in range(500):
        fo = np.zeros(17, dtype=np.float32)
        fo[8:16] = rng.normal(0.0, 1.0, size=8).astype(np.float32)
        fe_noise.step(fo, np.zeros(2, dtype=np.float32), learn=True)
    wn1 = fe_noise.W1.copy()
    for _ in range(500):
        fo = np.zeros(17, dtype=np.float32)
        fo[8:16] = rng.normal(0.0, 1.0, size=8).astype(np.float32)
        fe_noise.step(fo, np.zeros(2, dtype=np.float32), learn=True)
    pure_noise_drift = float(np.linalg.norm(fe_noise.W1 - wn1) / (np.linalg.norm(wn1) + 1e-8))

    g_sig_m = float(np.mean(g_sig_vals[300:]))
    g_noise_m = float(np.mean(g_noise_vals[2000:]))
    sp_hold_m = float(np.mean(sp_hold[2000:]))
    sp_reach_m = float(np.mean(sp_reach[500:]))
    hit_rate = hits_1k / 1000.0
    left_ratio = left_1k / float(max(1, hits_1k))
    rep_tr = rep_trig_1k / 1000.0
    ref_err = s4.verify_stream_ac_vs_reference()

    # 2) Zero-Bias Odd-Function Diagonal-Precision NLMS Q4 Test + Numba Speed Test (1,000 Seg 0 trials of UEB_v2_Full!)
    print("\n=== [Q4 & SPEED] Running 1,000-Trial Seg 0 UEB_v2_Full (Zero-Bias Diag-NLMS & Throughput) ===", flush=True)
    t_spd = time.time()
    env_q = s4.DelayedReversalReacherEnv(seg_trials=1000, seed=seed)
    fe_q = MetaplasticFrontendV2(seed=seed, use_deep_mem=True)
    pn_q = s4.CausalNormalizer(8)
    l3_q = MetaplasticMicrocolumnLayer(n_in=32, mem_dim=24, body_dim=10, H=64, K_slow=5, seed=seed)
    rng_q = np.random.default_rng(seed * 4099 + 19)
    a_prev_q = np.zeros(2, dtype=np.float32); a_ema_q = np.zeros(2, dtype=np.float32)
    mu_b = np.empty(2, dtype=np.float32); sd_b = np.empty(2, dtype=np.float32)
    ob_b = np.empty(10, dtype=np.float32)
    steps_q = 0; rets_q = []

    for tr in range(1000):
        obs, _ = env_q.reset_trial(first=(tr == 0))
        h_c, s_e, s_p, _ = fe_q.step(obs, a_prev_q, learn=True)
        z_c = np.concatenate([pn_q.norm(obs[0:8], True), h_c]).astype(np.float32)
        l3_q.cols[0].p.zero_traces()
        ep_r = 0.0
        while True:
            steps_q += 1
            is_go = float(obs[16]) > 0.5
            if is_go:
                p0 = l3_q.cols[0].p
                s4.actor_forward_params(z_c, p0.aW1, p0.ab1, p0.aW2, p0.ab2, p0.aWalt, p0.abalt, p0.aWsd, p0.absd, mu_b, sd_b)
                act = (mu_b + sd_b * rng_q.standard_normal(2).astype(np.float32)).astype(np.float32)
            else:
                act = np.zeros(2, dtype=np.float32)
            obs_n, r, tm, tc, _ = env_q.step(act)
            dn = tm or tc; ep_r += r
            ac = np.clip(act, -1.0, 1.0).astype(np.float32)
            a_ema_q = (0.75 * a_ema_q + 0.25 * ac).astype(np.float32) if is_go else (0.90 * a_ema_q).astype(np.float32)
            h_n, s_e, s_p, _ = fe_q.step(obs_n, ac, learn=True)
            z_n = np.concatenate([pn_q.norm(obs_n[0:8], True), h_n]).astype(np.float32)
            if dn and abs(r) > 0.75:
                ob_b[0:8] = pn_q.norm(obs_n[0:8], False); ob_b[8:10] = a_ema_q
                l3_q.observe_terminal(h_n, ob_b, r)
            if is_go:
                eta0 = l3_q.eta_eff(0)
                if eta0 > 1e-5:
                    p0 = l3_q.cols[0].p
                    s4.stream_ac_update_step(
                        z_c, act, r, z_n, 0.0 if dn else 1.0, dn, 0.98, 0.85, eta0, eta0, 3.0, 2.0, 0.015, 1.0, True,
                        p0.aW1, p0.ab1, p0.aW2, p0.ab2, p0.aWalt, p0.abalt, p0.aWsd, p0.absd,
                        p0.eaW1, p0.eab1, p0.eaW2, p0.eab2, p0.eaWalt, p0.eabalt, p0.eaWsd, p0.eabsd,
                        p0.cW1, p0.cb1, p0.cW2, p0.cb2, p0.cWo, p0.cbo,
                        p0.ecW1, p0.ecb1, p0.ecW2, p0.ecb2, p0.ecWo, p0.ecbo,
                    )
            obs = obs_n; z_c = z_n; a_prev_q = ac
            if dn:
                break
        rets_q.append(ep_r)
    env_q.close()
    spd_s = time.time() - t_spd
    steps_per_sec = steps_q / max(spd_s, 1e-6)

    # Evaluate live W_pred[0] (strictly zero-bias O(M) diagonal-precision!) on balanced R+ vs R-
    def eval_live_w0(rule_seg_idx: int) -> Dict[str, float]:
        env_b = s4.DelayedReversalReacherEnv(seg_trials=260, seed=seed + 900 + rule_seg_idx)
        ap = np.zeros(2, dtype=np.float32); ae = np.zeros(2, dtype=np.float32)
        rb = np.random.default_rng(seed * 6151 + rule_seg_idx)
        preds = []; ys = []
        phi_tmp = np.empty(l3_q.M, dtype=np.float64)
        for tr in range(260):
            env_b.trial_idx = rule_seg_idx * 260
            ob, _ = env_b.reset_trial(first=(tr == 0))
            fe_q.step(ob, ap, learn=False)
            while True:
                ig = float(ob[16]) > 0.5
                a = rb.standard_normal(2).astype(np.float32) if ig else np.zeros(2, dtype=np.float32)
                obn, rv, tm, tc, _ = env_b.step(a)
                ac = np.clip(a, -1.0, 1.0).astype(np.float32)
                ae = (0.75 * ae + 0.25 * ac).astype(np.float32) if ig else (0.90 * ae).astype(np.float32)
                hn, _, _, _ = fe_q.step(obn, ac, learn=False)
                ap = ac; ob = obn
                if tm or tc:
                    if abs(rv) > 0.75:
                        ob_b[0:8] = pn_q.norm(obn[0:8], False); ob_b[8:10] = ae
                        build_zero_bias_cm_phi_njit(hn, ob_b, l3_q.U_mem, l3_q.V_body, phi_tmp)
                        preds.append(float(np.dot(l3_q.W_pred[0], phi_tmp)))
                        ys.append(float(rv))
                    break
        env_b.close()
        pa = np.array(preds); ya = np.array(ys)
        return {
            "n": int(len(ya)),
            "mse": round(float(np.mean((ya - pa) ** 2)), 4),
            "sign_acc": round(float(np.mean(np.sign(pa) == np.sign(ya))), 4),
            "pred_mean": round(float(np.mean(pa)), 4),
        }

    q4_rp = eval_live_w0(0)
    q4_rm = eval_live_w0(1)

    tr6k_go = q1_curve[-1]["cue_acc_go"]
    tr6k_end = q1_curve[-1]["cue_acc_end"]
    checks = {
        "G0.1_zero_smuggling": (0.45 <= g0_metrics["G0.1_obs_go_lin_acc"] <= 0.55) and (0.45 <= g0_metrics["G0.1_obs_go_mlp_acc"] <= 0.55),
        "G0.2_anti_noise_gate": (g_noise_m <= 0.15) and (g_sig_m >= 0.70) and (pure_noise_drift < 1e-3) and (g0_metrics["G0.2_dead_units"] == 0),
        "G0.3_unbroken_deep_cue": (g0_metrics["G0.3_deep_go_lin_acc"] >= 0.85) and (g0_metrics["G0.3_deep_end_lin_acc"] >= 0.85) and (0.45 <= g0_metrics["G0.3_nodm_go_lin_acc"] <= 0.55),
        "G0.4_physics_efference_ref": (sym_err < 1e-6 and hit_rate >= 0.25 and (0.45 <= left_ratio <= 0.55) and abs(idle_mean + 0.5) < 1e-6 and (sp_hold_m < sp_reach_m) and (0.5 <= rep_tr <= 3.0) and (ref_err < 1e-7 or ref_err < 0)),
        "V2_no_drift_6000_ge_90": (tr6k_go >= 0.90) and (tr6k_end >= 0.90),
        "V2_diag_nlms_q4_ge_80": (q4_rp["sign_acc"] >= 0.80) and (q4_rm["mse"] > q4_rp["mse"] + 0.80),
        "V2_numba_speed_ge_1800": (steps_per_sec >= 1800.0),
    }

    report = {
        "checks": checks,
        "all_pass": all(checks.values()),
        "gate0": {
            **g0_metrics,
            "G0.2_g_sig_mean": round(g_sig_m, 4),
            "G0.2_g_noise_mean": round(g_noise_m, 4),
            "G0.2_pure_noise_drift": round(pure_noise_drift, 6),
            "G0.4_sym_err": sym_err,
            "G0.4_random_hit_rate": round(hit_rate, 4),
            "G0.4_random_left_ratio": round(left_ratio, 4),
            "G0.4_idle_mean": round(idle_mean, 4),
            "G0.4_s_prop_hold_mean": round(sp_hold_m, 4),
            "G0.4_s_prop_reach_mean": round(sp_reach_m, 4),
            "G0.4_replay_triggers_per_trial": round(rep_tr, 3),
            "G0.4_stream_ac_ref_max_err": ref_err,
        },
        "Q1_6000_drift_curve": q1_curve,
        "Q4_zero_bias_diag_nlms": {
            "seg0_steady200": round(float(np.mean(rets_q[-200:])), 4),
            "col0_final_m": round(float(l3_q.m[0]), 4),
            "live_W0_on_bal_Rplus": q4_rp,
            "live_W0_on_bal_Rminus": q4_rm,
        },
        "numba_speed": {
            "steps": steps_q,
            "elapsed_s": round(spd_s, 2),
            "steps_per_sec": round(steps_per_sec, 1),
            "est_6k_single_model_s": round(250000.0 / max(steps_per_sec, 1.0), 1),
        },
        "total_audit_elapsed_s": round(time.time() - t_all, 2),
    }
    print(json.dumps(report, indent=2), flush=True)
    return report


# ==============================================================================
# 5. Verbatim 4-Hard-Line Objective Judge (Identical Criteria to Protocol Sec 4.2)
# ==============================================================================

def aggregate_and_judge_v2(results: List[Dict[str, object]]) -> Dict[str, object]:
    by_model: Dict[str, List[Dict[str, object]]] = {}
    for r in results:
        by_model.setdefault(str(r["model"]), []).append(r)
    for m in by_model:
        by_model[m].sort(key=lambda x: int(x["seed"]))

    summary: Dict[str, Dict[str, object]] = {}
    for m in MODELS_V2:
        if m not in by_model:
            continue
        rs = by_model[m]
        summary[m] = {
            "n_seeds": len(rs),
            "overall": s4._mean_sds([float(x["overall_mean_ret"]) for x in rs]),
            "steady200_Rplus": s4._mean_sds([float(x["steady200_Rplus"]) for x in rs]),
            "steady200_Rminus": s4._mean_sds([float(x["steady200_Rminus"]) for x in rs]),
            "rec100_C1": s4._mean_sds([float(x["rec100_C1"]) for x in rs]),
            "rec100_C23": s4._mean_sds([float(x["rec100_C23"]) for x in rs]),
            "savings": s4._mean_sds([float(x["savings"]) for x in rs]),
            "trials_to_050_seg0": s4._mean_sds([float(x["trials_to_050_seg0"]) for x in rs]),
            "W_E_seg1_drift": s4._mean_sds([float(x["W_E_seg1_drift"]) for x in rs]),
            "n_active_contexts": s4._mean_sds([float(x["n_active_contexts"]) for x in rs]),
            "n_recruits_c23": s4._mean_sds([float(x.get("n_recruits_c23", 0)) for x in rs]),
            "seg0_c0_frac": s4._mean_sds([float(x.get("seg0_c0_frac", 1.0)) for x in rs]),
            "c23_rp_c0_frac": s4._mean_sds([float(x.get("c23_rp_c0_frac", 0.0)) for x in rs]),
            "c23_rm_crev_frac": s4._mean_sds([float(x.get("c23_rm_crev_frac", 0.0)) for x in rs]),
            "c0_recovery_seg24_mean": s4._mean_sds([float(x.get("c0_recovery_seg24_mean", 1000.0)) for x in rs]),
            "max_abs_weight_max": round(max(float(x["max_abs_weight"]) for x in rs), 4),
            "total_nan": int(sum(int(x["n_nan"]) for x in rs)),
            "total_inf": int(sum(int(x["n_inf"]) for x in rs)),
        }

    judge: Dict[str, object] = {}
    if all(m in by_model for m in MODELS_V2):
        full = by_model["UEB_v2_Full"]
        norep = by_model["UEB_v2_NoReplay"]
        noinh = by_model["UEB_v2_NoInhib"]
        nodm = by_model["UEB_v2_NoDeepMem"]
        sac = by_model["Stream_AC"]
        sacdm = by_model["Stream_AC_DeepMem"]
        n_s = len(full)

        def wins(a_list, b_list, key):
            return sum(1 for a, b in zip(a_list, b_list) if float(a[key]) > float(b[key]))

        hl1_ss_rp = summary["UEB_v2_Full"]["steady200_Rplus"]["mean"] >= 0.55
        hl1_ss_rm = summary["UEB_v2_Full"]["steady200_Rminus"]["mean"] >= 0.55
        w_ov_sac = wins(full, sac, "overall_mean_ret")
        w_ov_sacdm = wins(full, sacdm, "overall_mean_ret")
        w_ov_norep = wins(full, norep, "overall_mean_ret")
        diff_ov_sacdm = summary["UEB_v2_Full"]["overall"]["mean"] - summary["Stream_AC_DeepMem"]["overall"]["mean"]
        diff_ov_norep = summary["UEB_v2_Full"]["overall"]["mean"] - summary["UEB_v2_NoReplay"]["overall"]["mean"]
        t05_full = summary["UEB_v2_Full"]["trials_to_050_seg0"]["mean"]
        t05_norep = summary["UEB_v2_NoReplay"]["trials_to_050_seg0"]["mean"]
        speedup = (t05_norep - t05_full) / max(1.0, t05_norep)
        hl1_pass = (
            hl1_ss_rp and hl1_ss_rm
            and (w_ov_sac == n_s) and (w_ov_sacdm == n_s) and (w_ov_norep == n_s)
            and (diff_ov_norep >= 0.10) and (diff_ov_sacdm >= 0.15)
            and (speedup >= 0.25)
        )

        sav_pos_cnt = sum(1 for x in full if float(x["savings"]) > 0.0)
        hl2_sav = (summary["UEB_v2_Full"]["savings"]["mean"] >= 0.35) and (sav_pos_cnt == n_s)
        w_rec_noinh = wins(full, noinh, "rec100_C23")
        w_rec_sacdm = wins(full, sacdm, "rec100_C23")
        diff_rec_noinh = summary["UEB_v2_Full"]["rec100_C23"]["mean"] - summary["UEB_v2_NoInhib"]["rec100_C23"]["mean"]
        diff_rec_sacdm = summary["UEB_v2_Full"]["rec100_C23"]["mean"] - summary["Stream_AC_DeepMem"]["rec100_C23"]["mean"]
        hl2_drift = summary["UEB_v2_Full"]["W_E_seg1_drift"]["mean"] <= 0.05
        hl2_seg0_nosplit = all(float(x["seg0_c0_frac"]) >= 0.90 for x in full)
        hl2_compact_reuse = (
            all(int(x["n_active_contexts"]) <= 4 for x in full)
            and all(int(x.get("n_recruits_c23", 0)) == 0 for x in full)
            and (summary["UEB_v2_Full"]["c0_recovery_seg24_mean"]["mean"] <= 25.0)
            and (summary["UEB_v2_Full"]["c23_rp_c0_frac"]["mean"] >= 0.75)
            and (summary["UEB_v2_Full"]["c23_rm_crev_frac"]["mean"] >= 0.75)
        )
        hl2_pass = (
            hl2_sav and (w_rec_noinh == n_s) and (w_rec_sacdm == n_s)
            and (diff_rec_noinh >= 0.20) and (diff_rec_sacdm >= 0.30)
            and hl2_drift and hl2_seg0_nosplit and hl2_compact_reuse
        )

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

        tot_nan = sum(int(x["n_nan"]) for x in results)
        tot_inf = sum(int(x["n_inf"]) for x in results)
        max_w_all = max(float(x["max_abs_weight"]) for x in results)
        hl4_pass = (tot_nan == 0) and (tot_inf == 0) and (max_w_all <= 50.0)

        judge = {
            "HardLine1_sparse_replay": {
                "PASS": bool(hl1_pass),
                "steady_Rplus": summary["UEB_v2_Full"]["steady200_Rplus"]["mean"],
                "steady_Rminus": summary["UEB_v2_Full"]["steady200_Rminus"]["mean"],
                "wins_overall_vs_StreamAC_DeepMem_NoReplay": [w_ov_sac, w_ov_sacdm, w_ov_norep],
                "margin_vs_NoReplay": round(diff_ov_norep, 4),
                "margin_vs_StreamAC_DeepMem": round(diff_ov_sacdm, 4),
                "t050_Full_vs_NoReplay": [t05_full, t05_norep],
                "speedup_frac": round(speedup, 4),
            },
            "HardLine2_inhib_savings_reuse": {
                "PASS": bool(hl2_pass),
                "savings_mean": summary["UEB_v2_Full"]["savings"]["mean"],
                "savings_pos_seeds": sav_pos_cnt,
                "rec100_C23_margin_vs_NoInhib": round(diff_rec_noinh, 4),
                "rec100_C23_margin_vs_StreamAC_DeepMem": round(diff_rec_sacdm, 4),
                "wins_rec100_vs_NoInhib_StreamACDM": [w_rec_noinh, w_rec_sacdm],
                "W_E_seg1_drift_mean": summary["UEB_v2_Full"]["W_E_seg1_drift"]["mean"],
                "seg0_c0_frac_mean": summary["UEB_v2_Full"]["seg0_c0_frac"]["mean"],
                "A_mean": summary["UEB_v2_Full"]["n_active_contexts"]["mean"],
                "n_recruits_c23_mean": summary["UEB_v2_Full"]["n_recruits_c23"]["mean"],
                "c0_recovery_seg24_mean": summary["UEB_v2_Full"]["c0_recovery_seg24_mean"]["mean"],
                "c23_rp_c0_frac_mean": summary["UEB_v2_Full"]["c23_rp_c0_frac"]["mean"],
                "c23_rm_crev_frac_mean": summary["UEB_v2_Full"]["c23_rm_crev_frac"]["mean"],
            },
            "HardLine3_deep_cue_dependence": {
                "PASS": bool(hl3_pass),
                "leak_abort_triggered": bool(hl3_leak_abort),
                "NoDeepMem_overall_mean": summary["UEB_v2_NoDeepMem"]["overall"]["mean"],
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

    print("\n=== STAGE 4 v2 MULTI-SEED AGGREGATE SUMMARY ===", flush=True)
    for m in MODELS_V2:
        if m not in summary:
            continue
        sm = summary[m]
        print(
            f"{m:18s} | ov={sm['overall']['mean']:+.4f}±{sm['overall']['pop_sd']:.4f} (smp {sm['overall']['sample_sd']:.4f}) | "
            f"ss(R+/R-)={sm['steady200_Rplus']['mean']:+.3f}/{sm['steady200_Rminus']['mean']:+.3f} | "
            f"recC23={sm['rec100_C23']['mean']:+.3f} sav={sm['savings']['mean']:+.3f}±{sm['savings']['pop_sd']:.3f} | "
            f"t@0.5={sm['trials_to_050_seg0']['mean']:5.1f} | dWE={sm['W_E_seg1_drift']['mean']:.4f} | "
            f"A={sm['n_active_contexts']['mean']:.2f} rec23={sm['n_recruits_c23']['mean']:.2f}",
            flush=True,
        )
    if judge:
        print("\n=== PRE-LOCKED 4-HARD-LINE OBJECTIVE AUDIT (v2) ===", flush=True)
        print(json.dumps(judge, indent=2), flush=True)

    return {"summary": summary, "hard_line_audit": judge}


def _worker_v2(args_tuple):
    m, s, seg_t = args_tuple
    return run_agent_v2(m, s, seg_trials=seg_t, verbose=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step1-audit", action="store_true", help="Run ~60s Step 1 audit (Gate 0 + 6k drift + Q4 Diag-NLMS + speed)")
    parser.add_argument("--models", nargs="+", default=None, help="Subset of models to run (e.g., UEB_v2_Full UEB_v2_NoReplay)")
    parser.add_argument("--seeds", nargs="+", default=["1"], help="Seeds ('1 2 3' or '1,2,3')")
    parser.add_argument("--seg-trials", type=int, default=1000, help="Trials per segment (6 segments total)")
    parser.add_argument("--workers", type=int, default=2, help="Parallel CPU workers")
    parser.add_argument("--out", type=str, default="stage4/results/stage4_v2_out.json", help="Output JSON path")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    payload: Dict[str, object] = {}

    if args.step1_audit:
        rep = run_step1_audit(seed=1)
        payload["step1_audit"] = rep
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\nSaved Step 1 audit to {args.out}", flush=True)
        sys.exit(0 if rep["all_pass"] else 1)

    sel_models: List[str] = []
    if args.models is None:
        sel_models = list(MODELS_V2)
    else:
        for tok in args.models:
            for part in tok.split(","):
                p = part.strip()
                if p:
                    if p not in MODELS_V2:
                        raise ValueError(f"Unknown model '{p}'. Valid: {MODELS_V2}")
                    sel_models.append(p)

    seeds: List[int] = []
    for tok in args.seeds:
        for part in tok.split(","):
            if part.strip():
                seeds.append(int(part.strip()))

    jobs = [(m, s, args.seg_trials) for s in seeds for m in sel_models]
    results = []
    if args.workers <= 1 or len(jobs) == 1:
        for j in jobs:
            results.append(_worker_v2(j))
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for res in ex.map(_worker_v2, jobs):
                results.append(res)

    payload["runs"] = results
    agg = aggregate_and_judge_v2(results)
    payload["summary"] = agg["summary"]
    payload["hard_line_audit"] = agg["hard_line_audit"]
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved Stage 4 v2 results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
