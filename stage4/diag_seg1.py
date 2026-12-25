#!/usr/bin/env python3
"""
Stage 4 Precision Anatomy Diagnostic (diag_seg1.py)
===================================================
Answers 4 exact mechanistic questions in ~2 minutes on Colab CPU (reuses stage4_brain_bench.py):
  Q1: L1+L2 6,000-trial unbroken fidelity check at trial = 500, 1000, 2000, 3000, 4000, 5000, 6000
      (held-out 200-trial linear cue probe at t_go and t_end + norm, std, effective rank PR).
  Q2: End-of-Seg0 (trial=1000) E_path & input-scale inspection
      (mean|mu_E|, max|mu_E|, mean(sd_E), op_n vs h_deep mean/std/L2 norm).
  Q3: Controlled 3-way Seg 1 (R-, 500 trials) anatomy from IDENTICAL trial=1000 snapshot:
      (a) Current InhibitoryPathway (abg=+2.5, mu_eff = (1-g)*mu_E + g*mu_alt)
      (b) Tanh-bounded mu_E InhibitoryPathway (mu_eff = (1-g)*tanh(mu_E) + g*mu_alt)
      (c) Pure fresh ExcitatoryPathway (g === 1, bare Stream-AC(lambda) starting at trial=1000)
      Logs every 100 trials: acc, left_ratio, right_ratio, timeout_rate, mean(g), mean|mu_alt|, mean(sd).
  Q4: TaskAgnosticContextHMM RFF feature separability check on real Seg 0 (R+) & Seg 1 (R-)
      terminal x_ctx = [h_next, op_end_n, a_ema] (R^2 and sign accuracy predicting r_term in {+1, -1}).
"""

import copy
import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge

# Ensure local stage4_brain_bench is importable whether run from /content or stage4/
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage4_brain_bench as s4


def participation_rank(X: np.ndarray) -> float:
    Xc = X - np.mean(X, axis=0, keepdims=True)
    cov = (Xc.T @ Xc) / max(1, Xc.shape[0] - 1)
    eigvals = np.linalg.eigvalsh(cov)
    eigvals = np.maximum(eigvals, 0.0)
    s1 = float(np.sum(eigvals))
    s2 = float(np.sum(eigvals * eigvals))
    return (s1 * s1) / (s2 + 1e-12)


def probe_cue_linear(X: np.ndarray, y: np.ndarray, seed: int = 1) -> float:
    n = len(y)
    mid = n // 2
    clf = LogisticRegression(max_iter=500, C=1.0, random_state=seed)
    clf.fit(X[:mid], y[:mid])
    return float(clf.score(X[mid:], y[mid:]))


# ==============================================================================
# Q1: L1+L2 6,000-Trial Unbroken Fidelity Audit
# ==============================================================================

def run_q1_long_horizon_fidelity(seed: int = 1) -> List[Dict[str, object]]:
    print("\n=== [Q1] L1+L2 6,000-Trial Unbroken Fidelity Check ===", flush=True)
    t0 = time.time()
    env = s4.DelayedReversalReacherEnv(seg_trials=1000, seed=seed)
    fe = s4.DeepTemporalFrontend(seed=seed, use_deep_mem=True)
    rng = np.random.default_rng(seed * 3331 + 7)

    checkpoints = [500, 1000, 2000, 3000, 4000, 5000, 6000]
    win = 400  # 200 train + 200 held-out test ending at each checkpoint
    buf_go: List[np.ndarray] = []
    buf_end: List[np.ndarray] = []
    buf_y: List[int] = []
    a_prev = np.zeros(2, dtype=np.float32)

    results = []
    for tr in range(1, 6001):
        obs, info0 = env.reset_trial(first=(tr == 1))
        cue = int(info0["cue"])
        h_d, _, _, _ = fe.step(obs, a_prev, learn=True)
        got_go = False
        need_store = any((cp - win < tr <= cp) for cp in checkpoints)

        while True:
            is_go = float(obs[16]) > 0.5
            if is_go and not got_go:
                got_go = True
                if need_store:
                    buf_go.append(h_d.copy())
                    buf_y.append(cue)
            act = rng.standard_normal(2).astype(np.float32) if is_go else np.zeros(2, dtype=np.float32)
            obs_next, _, term, trunc, _ = env.step(act)
            a_clip = np.clip(act, -1.0, 1.0).astype(np.float32)
            h_d, _, _, _ = fe.step(obs_next, a_clip, learn=True)
            a_prev = a_clip
            obs = obs_next
            if term or trunc:
                if need_store:
                    buf_end.append(h_d.copy())
                break

        if tr in checkpoints:
            Xg = np.array(buf_go[-win:], dtype=np.float64)
            Xe = np.array(buf_end[-win:], dtype=np.float64)
            yy = np.array(buf_y[-win:], dtype=np.int64)
            acc_go = probe_cue_linear(Xg, yy, seed=seed)
            acc_end = probe_cue_linear(Xe, yy, seed=seed)
            rec = {
                "trial": tr,
                "cue_acc_go": round(acc_go, 4),
                "cue_acc_end": round(acc_end, 4),
                "h_go_l2_mean": round(float(np.mean(np.linalg.norm(Xg, axis=1))), 4),
                "h_go_std_mean": round(float(np.mean(np.std(Xg, axis=0))), 4),
                "h_go_PR": round(participation_rank(Xg), 2),
                "h_end_PR": round(participation_rank(Xe), 2),
                "l1_g_sig": round(float(np.mean(fe.l1_sens.g_coh[0:4])), 4),
                "l1_g_noise": round(float(np.mean(fe.l1_sens.g_coh[4:8])), 4),
                "lag2_wph_norm": round(float(np.linalg.norm(fe.lag2.W_ph)), 4),
            }
            results.append(rec)
            print(
                f"  trial={tr:4d} | acc(go/end)={acc_go:.3f}/{acc_end:.3f} | "
                f"||h||={rec['h_go_l2_mean']:.3f} std={rec['h_go_std_mean']:.3f} PR={rec['h_go_PR']:.2f} | "
                f"g(sig/noi)={rec['l1_g_sig']:.3f}/{rec['l1_g_noise']:.3f} | ||W_ph2||={rec['lag2_wph_norm']:.2f}",
                flush=True,
            )
            buf_go.clear(); buf_end.clear(); buf_y.clear()

    env.close()
    print(f"  [Q1 done in {time.time()-t0:.1f}s]", flush=True)
    return results


# ==============================================================================
# Q2 & Q3 & Q4: Seg 0 Snapshot + 3-Way Seg 1 Controlled Anatomy + HMM RFF Audit
# ==============================================================================

def build_seg0_snapshot(seed: int = 1, seg_trials: int = 1000):
    """Exact replica of UEB_NoReplay through Seg 0 (1,000 trials on R+), returning snapshot + Q2/Q4 logs."""
    print("\n=== [Q2] Building Seg 0 (trial=1000) Snapshot & Inspecting E_path / Input Scales ===", flush=True)
    t0 = time.time()
    env = s4.DelayedReversalReacherEnv(seg_trials=seg_trials, seed=seed)
    rng = np.random.default_rng(seed * 4099 + 19)
    fe = s4.DeepTemporalFrontend(seed=seed, use_deep_mem=True)
    prop_norm = s4.CausalNormalizer(8)
    E_path = s4.ExcitatoryPathway(n_in=32, n_act=2, H=64, seed=seed * 53 + 1)
    ctx_hmm = s4.TaskAgnosticContextHMM(mem_dim=24, body_dim=10, C_max=4, n_cm=64, seed=seed)

    gamma, lamda = 0.98, 0.85
    lr_p = lr_v = 1.0
    kappa_p, kappa_v, entropy_coeff = 3.0, 2.0, 0.015

    mu_E_buf = np.empty(2, dtype=np.float32)
    sd_E_buf = np.empty(2, dtype=np.float32)
    a_prev = np.zeros(2, dtype=np.float32)
    a_ema = np.zeros(2, dtype=np.float32)

    N_E_pos = 0
    ema_acc_E = 0.5
    E_consolidated = False

    # Collect stats over last 200 trials of Seg 0
    mu_E_samples = []
    sd_E_samples = []
    op_n_samples = []
    h_deep_samples = []
    seg0_h_mem = []
    seg0_o_body = []
    seg0_r_term = []
    seg0_rets = []

    for tr in range(seg_trials):
        obs, _ = env.reset_trial(first=(tr == 0))
        h_curr, _, _, _ = fe.step(obs, a_prev, learn=True)
        op_n = prop_norm.norm(obs[0:8], update=True)
        z_curr = np.concatenate([op_n, h_curr]).astype(np.float32)
        E_path.zero_traces()
        ep_ret = 0.0

        while True:
            is_go = float(obs[16]) > 0.5
            if is_go:
                s4.actor_forward_params(
                    z_curr,
                    E_path.aW1, E_path.ab1, E_path.aW2, E_path.ab2,
                    E_path.aWmu, E_path.abmu, E_path.aWsd, E_path.absd,
                    mu_E_buf, sd_E_buf,
                )
                act = (mu_E_buf + sd_E_buf * rng.standard_normal(2).astype(np.float32)).astype(np.float32)
                if tr >= seg_trials - 200:
                    mu_E_samples.append(mu_E_buf.copy())
                    sd_E_samples.append(sd_E_buf.copy())
                    op_n_samples.append(op_n.copy())
                    h_deep_samples.append(h_curr.copy())
            else:
                act = np.zeros(2, dtype=np.float32)

            obs_next, rew, term, trunc, _ = env.step(act)
            done = term or trunc
            ep_ret += rew
            a_clip = np.clip(act, -1.0, 1.0).astype(np.float32)
            a_ema = (0.75 * a_ema + 0.25 * a_clip).astype(np.float32) if is_go else (0.90 * a_ema).astype(np.float32)

            h_next, _, _, _ = fe.step(obs_next, a_clip, learn=True)
            op_next_n = prop_norm.norm(obs_next[0:8], update=True)
            z_next = np.concatenate([op_next_n, h_next]).astype(np.float32)

            is_shock = False
            switched = False
            if done and abs(rew) > 0.75:
                op_end_n = prop_norm.norm(obs_next[0:8], update=False)
                o_body = np.concatenate([op_end_n, a_ema]).astype(np.float32)
                _, switched, is_shock, _ = ctx_hmm.observe_terminal(h_next, o_body, rew)
                if tr >= seg_trials - 200:
                    seg0_h_mem.append(h_next.copy())
                    seg0_o_body.append(o_body.copy())
                    seg0_r_term.append(float(rew))
                if not E_consolidated and bool(ctx_hmm.ctx_mature[0]):
                    E_consolidated = True
                is_pos = 1.0 if rew > 0.0 else 0.0
                ema_acc_E = 0.95 * ema_acc_E + 0.05 * is_pos
                if rew > 0.0:
                    N_E_pos += 1

            if is_go:
                dm = 0.0 if done else 1.0
                lr_s = (1.0 / math.sqrt(1.0 + max(0, N_E_pos - 150) / 400.0)) if E_consolidated else 1.0
                if not (E_consolidated and (is_shock or switched)):
                    s4.stream_ac_update_step(
                        z_curr, act, rew, z_next, dm, done,
                        gamma, lamda, lr_p * lr_s, lr_v * lr_s,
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

            obs = obs_next; z_curr = z_next; h_curr = h_next; op_n = op_next_n; a_prev = a_clip
            if done:
                break
        seg0_rets.append(ep_ret)

    env.close()
    mu_arr = np.array(mu_E_samples, dtype=np.float64)
    sd_arr = np.array(sd_E_samples, dtype=np.float64)
    op_arr = np.array(op_n_samples, dtype=np.float64)
    hd_arr = np.array(h_deep_samples, dtype=np.float64)

    q2_stats = {
        "seg0_mean_ret": round(float(np.mean(seg0_rets)), 4),
        "seg0_steady200": round(float(np.mean(seg0_rets[-200:])), 4),
        "E_consolidated": bool(E_consolidated),
        "N_E_pos": int(N_E_pos),
        "mu_E_abs_mean": round(float(np.mean(np.abs(mu_arr))), 4),
        "mu_E_abs_p95": round(float(np.percentile(np.abs(mu_arr), 95)), 4),
        "mu_E_abs_max": round(float(np.max(np.abs(mu_arr))), 4),
        "sd_E_mean": round(float(np.mean(sd_arr)), 4),
        "op_n_mean_abs": round(float(np.mean(np.abs(op_arr))), 4),
        "op_n_std_mean": round(float(np.mean(np.std(op_arr, axis=0))), 4),
        "op_n_l2_mean": round(float(np.mean(np.linalg.norm(op_arr, axis=1))), 4),
        "h_deep_mean_abs": round(float(np.mean(np.abs(hd_arr))), 4),
        "h_deep_std_mean": round(float(np.mean(np.std(hd_arr, axis=0))), 4),
        "h_deep_l2_mean": round(float(np.mean(np.linalg.norm(hd_arr, axis=1))), 4),
        "ratio_op_to_h_l2": round(float(np.mean(np.linalg.norm(op_arr, axis=1)) / (np.mean(np.linalg.norm(hd_arr, axis=1)) + 1e-8)), 4),
        "elapsed_s": round(time.time() - t0, 2),
    }
    print(json.dumps(q2_stats, indent=2), flush=True)
    snap = {
        "fe": fe, "prop_norm": prop_norm, "E_path": E_path, "ctx_hmm": ctx_hmm,
        "a_prev": a_prev, "a_ema": a_ema,
        "seg0_h_mem": seg0_h_mem, "seg0_o_body": seg0_o_body, "seg0_r_term": seg0_r_term,
    }
    return q2_stats, snap


def run_q3_three_way_seg1(snap: Dict[str, object], seed: int = 1, n_trials: int = 500) -> Tuple[Dict[str, object], List[np.ndarray], List[float]]:
    print("\n=== [Q3] Controlled 3-Way Seg 1 (R-, 500 trials) From Identical trial=1000 Snapshot ===", flush=True)
    modes = [
        ("A_curr_inhib_abg25", "inhib_raw"),
        ("B_tanh_muE_inhib", "inhib_tanh"),
        ("C_pure_fresh_StreamAC", "pure_fresh"),
    ]
    out_all: Dict[str, object] = {}
    seg1_x_ctx_for_q4: List[np.ndarray] = []
    seg1_r_term_for_q4: List[float] = []

    gamma, lamda = 0.98, 0.85
    lr_p = lr_v = 1.0
    kappa_p, kappa_v, entropy_coeff = 3.0, 2.0, 0.015

    for label, mode in modes:
        t0 = time.time()
        fe = copy.deepcopy(snap["fe"])
        prop_norm = copy.deepcopy(snap["prop_norm"])
        E_path = copy.deepcopy(snap["E_path"])
        a_prev = snap["a_prev"].copy()
        a_ema = snap["a_ema"].copy()

        env = s4.DelayedReversalReacherEnv(seg_trials=n_trials, seed=seed + 500)
        env.trial_idx = n_trials  # Force rule == SCHEDULE[1] == "R-" for all 500 trials!
        rng = np.random.default_rng(seed * 8887 + 11)

        if mode in ("inhib_raw", "inhib_tanh"):
            ip = s4.InhibitoryPathway(n_in=32, n_act=2, H=64, seed=seed * 53 + 11)
            fresh = None
        else:
            ip = None
            fresh = s4.ExcitatoryPathway(n_in=32, n_act=2, H=64, seed=seed * 53 + 11)

        mu_E_buf = np.empty(2, dtype=np.float32)
        sd_E_buf = np.empty(2, dtype=np.float32)
        mu_eff_buf = np.empty(2, dtype=np.float32)
        sd_eff_buf = np.empty(2, dtype=np.float32)
        g_buf = np.empty(2, dtype=np.float32)
        mu_alt_buf = np.empty(2, dtype=np.float32)

        bins = []
        cur_rets = []; cur_corr = 0; cur_left = 0; cur_right = 0; cur_to = 0
        cur_g = []; cur_alt = []; cur_sd = []; cur_mue_used = []

        for tr in range(1, n_trials + 1):
            env.trial_idx = n_trials  # Keep strictly inside R-
            obs, _ = env.reset_trial(first=(tr == 1))
            h_curr, _, _, _ = fe.step(obs, a_prev, learn=True)
            op_n = prop_norm.norm(obs[0:8], update=True)
            z_curr = np.concatenate([op_n, h_curr]).astype(np.float32)
            if ip is not None:
                ip.zero_traces()
            else:
                fresh.zero_traces()
            ep_ret = 0.0

            while True:
                is_go = float(obs[16]) > 0.5
                if is_go:
                    eps = rng.standard_normal(2).astype(np.float32)
                    if mode in ("inhib_raw", "inhib_tanh"):
                        s4.actor_forward_params(
                            z_curr,
                            E_path.aW1, E_path.ab1, E_path.aW2, E_path.ab2,
                            E_path.aWmu, E_path.abmu, E_path.aWsd, E_path.absd,
                            mu_E_buf, sd_E_buf,
                        )
                        mu_E_in = np.tanh(mu_E_buf).astype(np.float32) if mode == "inhib_tanh" else mu_E_buf.copy()
                        s4.inhib_actor_forward_params(
                            z_curr, mu_E_in,
                            ip.aW1, ip.ab1, ip.aW2, ip.ab2,
                            ip.aWg, ip.abg, ip.aWalt, ip.abalt, ip.aWsd, ip.absd,
                            mu_eff_buf, sd_eff_buf, g_buf, mu_alt_buf,
                        )
                        act = (mu_eff_buf + sd_eff_buf * eps).astype(np.float32)
                        cur_g.append(float(np.mean(g_buf)))
                        cur_alt.append(float(np.mean(np.abs(mu_alt_buf))))
                        cur_sd.append(float(np.mean(sd_eff_buf)))
                        cur_mue_used.append(float(np.mean(np.abs(mu_E_in))))
                    else:
                        s4.actor_forward_params(
                            z_curr,
                            fresh.aW1, fresh.ab1, fresh.aW2, fresh.ab2,
                            fresh.aWmu, fresh.abmu, fresh.aWsd, fresh.absd,
                            mu_eff_buf, sd_eff_buf,
                        )
                        act = (mu_eff_buf + sd_eff_buf * eps).astype(np.float32)
                        cur_g.append(1.0)
                        cur_alt.append(float(np.mean(np.abs(mu_eff_buf))))
                        cur_sd.append(float(np.mean(sd_eff_buf)))
                        cur_mue_used.append(0.0)
                        mu_E_in = np.zeros(2, dtype=np.float32)
                else:
                    act = np.zeros(2, dtype=np.float32)
                    mu_E_in = np.zeros(2, dtype=np.float32)

                obs_next, rew, term, trunc, info = env.step(act)
                done = term or trunc
                ep_ret += rew
                a_clip = np.clip(act, -1.0, 1.0).astype(np.float32)
                a_ema = (0.75 * a_ema + 0.25 * a_clip).astype(np.float32) if is_go else (0.90 * a_ema).astype(np.float32)

                h_next, _, _, _ = fe.step(obs_next, a_clip, learn=True)
                op_next_n = prop_norm.norm(obs_next[0:8], update=True)
                z_next = np.concatenate([op_next_n, h_next]).astype(np.float32)

                if is_go:
                    dm = 0.0 if done else 1.0
                    if mode in ("inhib_raw", "inhib_tanh"):
                        s4.inhib_ac_update_step(
                            z_curr, mu_E_in, act, rew, z_next, dm, done,
                            gamma, lamda, lr_p, lr_v, kappa_p, kappa_v, entropy_coeff, 1.0, True,
                            ip.aW1, ip.ab1, ip.aW2, ip.ab2,
                            ip.aWg, ip.abg, ip.aWalt, ip.abalt, ip.aWsd, ip.absd,
                            ip.eaW1, ip.eab1, ip.eaW2, ip.eab2,
                            ip.eaWg, ip.eabg, ip.eaWalt, ip.eabalt, ip.eaWsd, ip.eabsd,
                            ip.cW1, ip.cb1, ip.cW2, ip.cb2, ip.cWo, ip.cbo,
                            ip.ecW1, ip.ecb1, ip.ecW2, ip.ecb2, ip.ecWo, ip.ecbo,
                        )
                    else:
                        s4.stream_ac_update_step(
                            z_curr, act, rew, z_next, dm, done,
                            gamma, lamda, lr_p, lr_v, kappa_p, kappa_v, entropy_coeff, 1.0, True,
                            fresh.aW1, fresh.ab1, fresh.aW2, fresh.ab2,
                            fresh.aWmu, fresh.abmu, fresh.aWsd, fresh.absd,
                            fresh.eaW1, fresh.eab1, fresh.eaW2, fresh.eab2,
                            fresh.eaWmu, fresh.eabmu, fresh.eaWsd, fresh.eabsd,
                            fresh.cW1, fresh.cb1, fresh.cW2, fresh.cb2, fresh.cWo, fresh.cbo,
                            fresh.ecW1, fresh.ecb1, fresh.ecW2, fresh.ecb2, fresh.ecWo, fresh.ecbo,
                        )

                obs = obs_next; z_curr = z_next; h_curr = h_next; op_n = op_next_n; a_prev = a_clip
                if done:
                    outc = str(info["outcome"])
                    if outc == "correct":
                        cur_corr += 1
                    if outc == "timeout":
                        cur_to += 1
                    else:
                        if info["tip"][0] < 0.0:
                            cur_left += 1
                        else:
                            cur_right += 1
                        if mode == "pure_fresh" and tr > n_trials - 250:
                            op_end_n = prop_norm.norm(obs_next[0:8], update=False)
                            seg1_x_ctx_for_q4.append(np.concatenate([h_next, op_end_n, a_ema]).astype(np.float32))
                            seg1_r_term_for_q4.append(float(rew))
                    break

            cur_rets.append(ep_ret)
            if tr % 100 == 0:
                hits = max(1, cur_left + cur_right)
                row = {
                    "trials": f"{tr-99}-{tr}",
                    "mean_ret": round(float(np.mean(cur_rets)), 4),
                    "acc": round(cur_corr / 100.0, 3),
                    "left_ratio": round(cur_left / float(hits), 3),
                    "right_ratio": round(cur_right / float(hits), 3),
                    "timeout_rate": round(cur_to / 100.0, 3),
                    "mean_g": round(float(np.mean(cur_g)), 3),
                    "mean_abs_alt": round(float(np.mean(cur_alt)), 3),
                    "mean_sd": round(float(np.mean(cur_sd)), 3),
                    "mean_abs_muE_in": round(float(np.mean(cur_mue_used)), 3),
                }
                bins.append(row)
                print(
                    f"  [{label:22s} | {row['trials']:7s}] ret={row['mean_ret']:+.3f} acc={row['acc']:.3f} "
                    f"L/R={row['left_ratio']:.2f}/{row['right_ratio']:.2f} to={row['timeout_rate']:.2f} "
                    f"g={row['mean_g']:.3f} |alt|={row['mean_abs_alt']:.2f} sd={row['mean_sd']:.2f} |muE|={row['mean_abs_muE_in']:.2f}",
                    flush=True,
                )
                cur_rets = []; cur_corr = 0; cur_left = 0; cur_right = 0; cur_to = 0
                cur_g = []; cur_alt = []; cur_sd = []; cur_mue_used = []

        env.close()
        out_all[label] = {"bins": bins, "elapsed_s": round(time.time() - t0, 2)}

    return out_all, seg1_x_ctx_for_q4, seg1_r_term_for_q4


def run_q4_hmm_rff_audit(
    snap: Dict[str, object],
    seed: int = 1,
) -> Dict[str, object]:
    print("\n=== [Q4] Cross-Modal Bilinear TaskAgnosticContextHMM Separability Check (R+ vs R-) ===", flush=True)
    ctx_hmm: s4.TaskAgnosticContextHMM = snap["ctx_hmm"]
    fe = copy.deepcopy(snap["fe"])
    prop_norm = copy.deepcopy(snap["prop_norm"])
    rng = np.random.default_rng(seed * 6151)

    def collect_balanced(rule_seg_idx: int, n_tr: int = 260):
        env = s4.DelayedReversalReacherEnv(seg_trials=n_tr, seed=seed + 900 + rule_seg_idx)
        a_prev = np.zeros(2, dtype=np.float32); a_ema = np.zeros(2, dtype=np.float32)
        Hs = []; Bs = []; ys = []
        for tr in range(n_tr):
            env.trial_idx = rule_seg_idx * n_tr
            obs, _ = env.reset_trial(first=(tr == 0))
            h_curr, _, _, _ = fe.step(obs, a_prev, learn=False)
            while True:
                is_go = float(obs[16]) > 0.5
                act = rng.standard_normal(2).astype(np.float32) if is_go else np.zeros(2, dtype=np.float32)
                obs_next, rew, term, trunc, _ = env.step(act)
                a_clip = np.clip(act, -1.0, 1.0).astype(np.float32)
                a_ema = (0.75 * a_ema + 0.25 * a_clip).astype(np.float32) if is_go else (0.90 * a_ema).astype(np.float32)
                h_next, _, _, _ = fe.step(obs_next, a_clip, learn=False)
                a_prev = a_clip; obs = obs_next
                if term or trunc:
                    if abs(rew) > 0.75:
                        op_end_n = prop_norm.norm(obs_next[0:8], update=False)
                        Hs.append(h_next.copy())
                        Bs.append(np.concatenate([op_end_n, a_ema]).astype(np.float32))
                        ys.append(float(rew))
                    break
        env.close()
        return np.array(Hs), np.array(Bs), np.array(ys)

    H_rp, B_rp, y_rp = collect_balanced(0, 260)
    H_rm, B_rm, y_rm = collect_balanced(1, 260)

    def eval_cm(H_arr: np.ndarray, B_arr: np.ndarray, y: np.ndarray, tag: str):
        if len(y) < 30:
            return {"tag": tag, "n": len(y), "r2": 0.0, "sign_acc": 0.5}
        Phi = np.array([ctx_hmm._phi(h, b) for h, b in zip(H_arr, B_arr)], dtype=np.float64)
        mid = len(y) // 2
        reg = Ridge(alpha=1.0).fit(Phi[:mid], y[:mid])
        pred = reg.predict(Phi[mid:])
        ss_res = float(np.sum((y[mid:] - pred) ** 2))
        ss_tot = float(np.sum((y[mid:] - np.mean(y[mid:])) ** 2)) + 1e-8
        r2 = 1.0 - ss_res / ss_tot
        sacc = float(np.mean(np.sign(pred) == np.sign(y[mid:])))
        return {"tag": tag, "n": int(len(y)), "pos_frac": round(float(np.mean(y > 0)), 3),
                "cm64_r2": round(r2, 4), "cm64_sign_acc": round(sacc, 4)}

    Phi_rp = np.array([ctx_hmm._phi(h, b) for h, b in zip(H_rp, B_rp)], dtype=np.float64)
    Phi_rm = np.array([ctx_hmm._phi(h, b) for h, b in zip(H_rm, B_rm)], dtype=np.float64)
    pred_wc0_rp = Phi_rp @ ctx_hmm.W_c[0]
    pred_wc0_rm = Phi_rm @ ctx_hmm.W_c[0]
    wc0_mse_rp = float(np.mean((y_rp - pred_wc0_rp) ** 2))
    wc0_mse_rm = float(np.mean((y_rm - pred_wc0_rm) ** 2))
    wc0_sacc_rp = float(np.mean(np.sign(pred_wc0_rp) == np.sign(y_rp)))
    wc0_sacc_rm = float(np.mean(np.sign(pred_wc0_rm) == np.sign(y_rm)))

    res = {
        "seg0_real_policy": eval_cm(np.array(snap["seg0_h_mem"]), np.array(snap["seg0_o_body"]), np.array(snap["seg0_r_term"]), "seg0_real"),
        "balanced_Rplus_cm64": eval_cm(H_rp, B_rp, y_rp, "bal_R+"),
        "balanced_Rminus_cm64": eval_cm(H_rm, B_rm, y_rm, "bal_R-"),
        "live_Wc0_on_bal_Rplus": {"mse": round(wc0_mse_rp, 4), "sign_acc": round(wc0_sacc_rp, 4)},
        "live_Wc0_on_bal_Rminus": {"mse": round(wc0_mse_rm, 4), "sign_acc": round(wc0_sacc_rm, 4)},
    }
    print(json.dumps(res, indent=2), flush=True)
    return res


def main() -> None:
    t_all = time.time()
    q4_only = "--q4-only" in sys.argv
    pos_args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out_path = pos_args[0] if pos_args else "/content/diag_seg1_report.json"

    if q4_only:
        q2, snap = build_seg0_snapshot(seed=1, seg_trials=1000)
        q4 = run_q4_hmm_rff_audit(snap, seed=1)
        report = {"Q2_seg0_snapshot": q2, "Q4_hmm_cm_audit": q4, "total_elapsed_s": round(time.time() - t_all, 2)}
    else:
        q1 = run_q1_long_horizon_fidelity(seed=1)
        q2, snap = build_seg0_snapshot(seed=1, seg_trials=1000)
        q3, _, _ = run_q3_three_way_seg1(snap, seed=1, n_trials=500)
        q4 = run_q4_hmm_rff_audit(snap, seed=1)
        report = {
            "Q1_long_horizon_fidelity": q1,
            "Q2_seg0_snapshot": q2,
            "Q3_three_way_seg1": q3,
            "Q4_hmm_cm_audit": q4,
            "total_elapsed_s": round(time.time() - t_all, 2),
        }

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n=== DIAGNOSTICS COMPLETE in {report['total_elapsed_s']:.1f}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
