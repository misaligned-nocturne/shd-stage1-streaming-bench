#!/usr/bin/env python3
"""
SHD Stage 1 Head-to-Head Benchmark (1-Pass Streaming, O(1) Per Step, Zero Hardcoded Slow Clocks)
Compares:
  - C-DGSN (Node 2191): Coherent-Innovation Dual-Hypothesis Surprise-Gated Non-Abelian Network
  - HSCN   (Node 2189): Hierarchical State-Change Network (T1->P1->T2->P2, tau_1 == tau_2, W1-W2, Rx-Desens)
  - Matched Baselines (D_tot = 384):
      LPF-Fast, LPF-MultiScale, C-DGSN-1L-Wide, C-DGSN-3L-Frozen,
      HSCN-P1-Wide, HSCN-Random-Stack, ESN (rho=0.96), Online LMU (Fast theta=10 & Oracle theta=40)
Evaluation:
  - Gate 0: Confound checks (Static-Mean & Last-Frame ~50%), numerical health (NaN/norms/density/PR)
  - Probe P1: Equal-spectrum, equal-40%-suffix early-order swap (A||B||C vs B||A||C) on held-out SHD test
  - Probe P2: Controlled suffix-length decay curve (L_suf in {0, 10, 20, 35, 50} bins = 0..500ms) + Half-life T_1/2
  - Probe P2-Gap (2189 Test 1A-gap): A||gap(dt)||E_tail vs B||gap(dt)||E_tail (dt in {5, 15, 25, 40} bins)
  - Aux Health Check: Whole-clip 20-class SHD Ridge accuracy (frozen temporal-mean readout)
"""

import argparse
import gzip
import json
import math
import os
import shutil
import time
import urllib.request
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import RidgeClassifier
from sklearn.model_selection import GroupKFold


# ==============================================================================
# 1. SHD Download & Binned Representation
# ==============================================================================

SHD_URLS = {
    "train": "https://zenkelab.org/datasets/shd_train.h5.gz",
    "test": "https://zenkelab.org/datasets/shd_test.h5.gz",
}


def ensure_shd(data_dir: Path):
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for split, url in SHD_URLS.items():
        h5_path = data_dir / f"shd_{split}.h5"
        gz_path = data_dir / f"shd_{split}.h5.gz"
        if not h5_path.exists():
            print(f"[SHD] Downloading {url} ...")
            t0 = time.time()
            urllib.request.urlretrieve(url, gz_path)
            print(f"[SHD] Downloaded {gz_path.name} ({gz_path.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s")
            with gzip.open(gz_path, "rb") as f_in, open(h5_path, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)
            gz_path.unlink(missing_ok=True)
        paths[split] = h5_path
    return paths


def load_shd_binned(h5_path: Path, dt: float = 0.01, n_channels: int = 700, trim_active: bool = True):
    """Load SHD HDF5 into list of dense float32 arrays [T_i, 700] binned at dt=10ms."""
    with h5py.File(h5_path, "r") as f:
        times = f["spikes/times"]
        units = f["spikes/units"]
        labels = np.array(f["labels"], dtype=np.int64)
        speakers = np.array(f["extra/speaker"], dtype=np.int64) if "extra/speaker" in f else np.zeros_like(labels)
        n = len(labels)
        clips = []
        lengths = []
        for i in range(n):
            t_arr = np.asarray(times[i], dtype=np.float32)
            u_arr = np.asarray(units[i], dtype=np.int64)
            if len(t_arr) == 0:
                arr = np.zeros((10, n_channels), dtype=np.float32)
            else:
                bins = np.floor(t_arr / dt).astype(np.int64)
                bins = np.clip(bins, 0, 149)  # max 1.5s
                max_b = int(bins.max()) + 1
                arr = np.zeros((max_b, n_channels), dtype=np.float32)
                np.add.at(arr, (bins, u_arr), 1.0)
                if trim_active:
                    counts = arr.sum(axis=1)
                    active = np.where(counts >= 2.0)[0]
                    if len(active) >= 10:
                        arr = arr[active[0]:active[-1] + 1]
            # Smooth log1p compression preserves sparsity (0->0) and tames extreme burst bins
            arr = np.log1p(arr)
            clips.append(arr)
            lengths.append(arr.shape[0])
    return clips, labels, speakers, np.array(lengths)


def build_parallel_streams(clips, n_streams: int, seed: int, gap_range=(10, 25)):
    """Concatenate ALL training clips (1-pass, NO boundary IDs) into B parallel continuous streams."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(clips))
    d_in = clips[0].shape[1]
    buckets = [[] for _ in range(n_streams)]
    bucket_lens = [0] * n_streams
    # Greedy balanced assignment across B streams
    for k in idx:
        b = int(np.argmin(bucket_lens))
        c = clips[k]
        buckets[b].append(c)
        gap = int(rng.integers(gap_range[0], gap_range[1] + 1))
        buckets[b].append(np.zeros((gap, d_in), dtype=np.float32))
        bucket_lens[b] += c.shape[0] + gap
    min_len = min(bucket_lens)
    # Concatenate and truncate to min_len (every clip covered once; difference < 0.2%)
    streams = np.zeros((min_len, n_streams, d_in), dtype=np.float32)
    for b in range(n_streams):
        cat = np.concatenate(buckets[b], axis=0)[:min_len]
        streams[:, b, :] = cat
    return streams  # [T_stream, B, 700]


# ==============================================================================
# 2. Confound-Free Order Probes (P1, P2 Suffix Sweep, P2 Gap Sweep)
# ==============================================================================

def build_p1_dataset(test_clips, test_labels, test_speakers, max_pairs=600, min_len=45, seed=123):
    """
    Probe P1: Equal-spectrum, equal-40%-suffix early-order swap on real SHD test utterances.
    A=[0, 0.3T), B=[0.3T, 0.6T), C=[0.6T, T) (40% shared tail, >= 18..35 bins = 180..350ms).
    Fwd = pre + A || B || C, Swap = pre + B || A || C.
    Bit-for-bit identical static mean AND bit-for-bit identical final 40% suffix C!
    """
    rng = np.random.default_rng(seed)
    valid = [i for i, c in enumerate(test_clips) if c.shape[0] >= min_len]
    rng.shuffle(valid)
    valid = valid[:max_pairs]
    d_in = test_clips[0].shape[1]
    pre_len = 15  # 150ms ambient silence prefix

    seqs = []
    ys = []
    groups = []  # keep (fwd, swap) pair AND speaker grouped!
    tail_lens = []
    for idx in valid:
        c = test_clips[idx]
        T = c.shape[0]
        t1 = int(round(0.30 * T))
        t2 = int(round(0.60 * T))
        A, B, C = c[:t1], c[t1:t2], c[t2:]
        pre = np.zeros((pre_len, d_in), dtype=np.float32)
        fwd = np.concatenate([pre, A, B, C], axis=0)
        swp = np.concatenate([pre, B, A, C], axis=0)
        spk = int(test_speakers[idx])
        seqs.append(fwd)
        ys.append(1)
        groups.append(spk)
        seqs.append(swp)
        ys.append(0)
        groups.append(spk)
        tail_lens.append(C.shape[0])
    return seqs, np.array(ys), np.array(groups), float(np.mean(tail_lens))


def build_p2_suffix_dataset(test_clips, test_labels, test_speakers, suffix_len: int, n_pairs=360, seed=456):
    """
    Probe P2: Controlled suffix-length sweep (eliminates BOTH static-spectrum AND OOD-anomaly shortcuts!).
    Uses canonical acoustic-class pairs: Class-Group-A (digits {0, 1, 2, 10, 11, 12}) vs
    Class-Group-B (digits {6, 7, 8, 16, 17, 18}) from the SAME speaker (15-bin middle segments):
      y = 1: pre + A || B || C[:suffix_len]
      y = 0: pre + B || A || C[:suffix_len]
    Both orders are equally synthetic splices, share BIT-FOR-BIT identical static spectrum & suffix C,
    and have a well-posed Bayes-identifiable ordering!
    """
    rng = np.random.default_rng(seed + suffix_len)
    d_in = test_clips[0].shape[1]
    seg_len = 15
    pre_len = 15
    grpA = {0, 1, 2, 10, 11, 12}
    grpB = {6, 7, 8, 16, 17, 18}

    by_spk_A, by_spk_B = {}, {}
    for i, c in enumerate(test_clips):
        if c.shape[0] >= 25:
            spk = int(test_speakers[i])
            lbl = int(test_labels[i])
            if lbl in grpA:
                by_spk_A.setdefault(spk, []).append(i)
            elif lbl in grpB:
                by_spk_B.setdefault(spk, []).append(i)
    spks = [s for s in sorted(set(by_spk_A) & set(by_spk_B)) if len(by_spk_A[s]) >= 3 and len(by_spk_B[s]) >= 3]
    long_pool = [i for i, c in enumerate(test_clips) if c.shape[0] >= max(55, suffix_len)]
    if len(long_pool) < 10:
        long_pool = [i for i, c in enumerate(test_clips) if c.shape[0] >= 40]

    seqs, ys, groups = [], [], []
    for p in range(n_pairs):
        spk = spks[p % len(spks)]
        i1 = int(rng.choice(by_spk_A[spk]))
        i2 = int(rng.choice(by_spk_B[spk]))
        c1, c2 = test_clips[i1], test_clips[i2]
        s1 = max(0, (c1.shape[0] - seg_len) // 2)
        s2 = max(0, (c2.shape[0] - seg_len) // 2)
        A = c1[s1:s1 + seg_len]
        B = c2[s2:s2 + seg_len]
        if suffix_len > 0:
            ic = int(rng.choice(long_pool))
            cc = test_clips[ic]
            C = cc[:suffix_len] if cc.shape[0] >= suffix_len else np.concatenate([cc, cc], axis=0)[:suffix_len]
        else:
            C = np.zeros((0, d_in), dtype=np.float32)
        pre = np.zeros((pre_len, d_in), dtype=np.float32)
        seqs.append(np.concatenate([pre, A, B, C], axis=0))
        ys.append(1)
        groups.append(spk)
        seqs.append(np.concatenate([pre, B, A, C], axis=0))
        ys.append(0)
        groups.append(spk)
    return seqs, np.array(ys), np.array(groups)


def build_p2_gap_dataset(test_clips, test_labels, test_speakers, gap_len: int, n_pairs=360, seed=789):
    """
    2189 Test 1A-gap (canonical equal-spectrum order version):
      y = 1: pre + A || B || gap(gap_len) || tail(8 bins)
      y = 0: pre + B || A || gap(gap_len) || tail(8 bins)
    """
    rng = np.random.default_rng(seed + gap_len)
    d_in = test_clips[0].shape[1]
    seg_len = 12
    tail_len = 8
    pre_len = 15
    grpA = {0, 1, 2, 10, 11, 12}
    grpB = {6, 7, 8, 16, 17, 18}

    by_spk_A, by_spk_B, by_spk_all = {}, {}, {}
    for i, c in enumerate(test_clips):
        if c.shape[0] >= 25:
            spk = int(test_speakers[i])
            lbl = int(test_labels[i])
            by_spk_all.setdefault(spk, []).append(i)
            if lbl in grpA:
                by_spk_A.setdefault(spk, []).append(i)
            elif lbl in grpB:
                by_spk_B.setdefault(spk, []).append(i)
    spks = [s for s in sorted(set(by_spk_A) & set(by_spk_B)) if len(by_spk_A[s]) >= 3 and len(by_spk_B[s]) >= 3]

    seqs, ys, groups = [], [], []
    for p in range(n_pairs):
        spk = spks[p % len(spks)]
        i1 = int(rng.choice(by_spk_A[spk]))
        i2 = int(rng.choice(by_spk_B[spk]))
        i3 = int(rng.choice(by_spk_all[spk]))
        c1, c2, c3 = test_clips[i1], test_clips[i2], test_clips[i3]
        s1 = max(0, (c1.shape[0] - seg_len) // 2)
        s2 = max(0, (c2.shape[0] - seg_len) // 2)
        A = c1[s1:s1 + seg_len]
        B = c2[s2:s2 + seg_len]
        tail = c3[-tail_len:]
        gap = np.zeros((gap_len, d_in), dtype=np.float32)
        pre = np.zeros((pre_len, d_in), dtype=np.float32)
        seqs.append(np.concatenate([pre, A, B, gap, tail], axis=0))
        ys.append(1)
        groups.append(spk)
        seqs.append(np.concatenate([pre, B, A, gap, tail], axis=0))
        ys.append(0)
        groups.append(spk)
    return seqs, np.array(ys), np.array(groups)


# ==============================================================================
# 3. GPU-Vectorized Architectures (Strict O(1) Step, Zero Hardcoded Slow Clocks)
# ==============================================================================

def ortho_init(rows, cols, device, generator):
    W = torch.randn(rows, cols, device=device, generator=generator)
    if rows <= cols:
        Q, _ = torch.linalg.qr(W.T, mode="reduced")
        return Q.T.contiguous()
    else:
        Q, _ = torch.linalg.qr(W, mode="reduced")
        return Q.contiguous()


class CDGSNLayerGPU:
    """
    Exact Node 2191 C-DGSN Layer in PyTorch GPU (batched over B parallel streams).
    100% identical equations & hyperparameters across ALL layers!
    """
    def __init__(self, d_in, d_hid, device, generator,
                 alpha=0.65, beta_q=0.45, tau_change=0.45,
                 theta_surp=0.32, kappa_surp=0.20,
                 omega0=2.0, omega_base=0.35,
                 eta_p=0.30, lam_p=5e-4, eta_w=0.025):
        assert d_hid % 2 == 0
        self.d_in = d_in
        self.d_hid = d_hid
        self.device = device
        self.alpha = alpha
        self.beta_q = beta_q
        self.tau_change = tau_change
        self.theta_surp = theta_surp
        self.kappa_surp = kappa_surp
        self.omega0 = omega0
        self.omega_base = omega_base
        self.eta_p = eta_p
        self.lam_p = lam_p
        self.eta_w = eta_w

        self.W_in = ortho_init(d_hid, d_in, device, generator)  # [d, d_in]
        self.W_ph = torch.zeros(d_in, d_hid, device=device)     # [d_in, d]
        self.W_pa = torch.zeros(d_in, d_in, device=device)      # [d_in, d_in]

        # Causal online interface normalizer
        self.mu_in = torch.zeros(d_in, device=device)
        self.var_in = torch.tensor(1.0, device=device)

        # Odd-pair permutation indices for O(d) Givens
        self.even_0 = torch.arange(0, d_hid, 2, device=device)
        self.even_1 = torch.arange(1, d_hid, 2, device=device)
        self.odd_0 = torch.arange(1, d_hid, 2, device=device)
        self.odd_1 = (torch.arange(2, d_hid + 1, 2, device=device)) % d_hid

        self.reset_state(1)
        self.reset_stats()

    def reset_stats(self):
        self.gamma_sum_t = torch.zeros((), device=self.device)
        self.pchg_sum_t = torch.zeros((), device=self.device)
        self.change_events_t = torch.zeros((), device=self.device)
        self.pred_adv_events_t = torch.zeros((), device=self.device)
        self.max_h_norm_t = torch.zeros((), device=self.device)
        self.h_norm_sum_t = torch.zeros((), device=self.device)
        self.nan_count_t = torch.zeros((), device=self.device)
        self.steps = 0

    def finalize_stats(self):
        self.gamma_sum = float(self.gamma_sum_t.item())
        self.pchg_sum = float(self.pchg_sum_t.item())
        self.change_events = float(self.change_events_t.item())
        self.pred_adv_events = float(self.pred_adv_events_t.item())
        self.max_h_norm = float(self.max_h_norm_t.item())
        self.h_norm_sum = float(self.h_norm_sum_t.item())
        self.nan_count = int(self.nan_count_t.item())

    def reset_state(self, batch_size: int):
        self.h = torch.zeros(batch_size, self.d_hid, device=self.device)
        self.a = torch.zeros(batch_size, self.d_in, device=self.device)
        self.q_stay = torch.zeros(batch_size, self.d_in, device=self.device)
        self.q_next = torch.zeros(batch_size, self.d_in, device=self.device)

    @torch.no_grad()
    def step(self, raw_u: torch.Tensor, learn: bool = True, update_norm: bool = True):
        # 100% ZERO CPU-GPU SYNCHRONIZATION inside step()!
        B = raw_u.shape[0]
        if update_norm:
            ru2 = (raw_u * raw_u).sum(dim=1)  # [B]
            act = (ru2 > 0.05).float()        # [B]
            act_cnt = act.sum()
            has_act = (act_cnt > 0.5).float()
            denom = torch.clamp(act_cnt, min=1.0)
            batch_mu = (raw_u * act.unsqueeze(1)).sum(dim=0) / denom
            lr_n = 0.005 * has_act
            self.mu_in.mul_(1.0 - lr_n).add_(batch_mu * lr_n)
            diff2 = (((raw_u - self.mu_in) ** 2).sum(dim=1) * act).sum() / denom
            self.var_in.mul_(1.0 - lr_n).add_(diff2 * lr_n)

        inv_std = torch.rsqrt(self.var_in + 1e-3)
        u = (raw_u - self.mu_in) * inv_std

        # 1) Dual-hypothesis prediction
        pred_delta = self.h @ self.W_ph.T + self.a @ self.W_pa.T
        u_pred_next = self.a + pred_delta

        # 2) Coherent CUSUM innovation
        bq = self.beta_q
        self.q_stay.mul_(1.0 - bq).add_(u - self.a, alpha=bq)
        self.q_next.mul_(1.0 - bq).add_(u - u_pred_next, alpha=bq)

        d_stay = torch.linalg.norm(self.q_stay, dim=1)
        d_next = torch.linalg.norm(self.q_next, dim=1)

        # 3) Coherent change gate p_chg in [0, 1)
        chg_exc = F.relu(d_stay - self.tau_change)
        c2 = chg_exc * chg_exc
        p_chg = c2 / (c2 + 0.12 * 0.12)

        # 4) Dual-hypothesis surprise gate gamma in [0, 1)
        s = torch.minimum(d_stay, d_next)
        s_exc = F.relu(s - self.theta_surp)
        s2 = s_exc * s_exc
        gamma = p_chg * (s2 / (s2 + self.kappa_surp * self.kappa_surp))

        # 5) Denoised event projection v (strictly ||v|| < 1)
        u_den = self.a + self.q_stay
        y = u_den @ self.W_in.T
        v = y * torch.rsqrt((y * y).sum(dim=1, keepdim=True) + 1e-4)

        # 6) Exact SO(d) Non-Abelian Even-Odd Givens Flow (zero-copy strided views!)
        gw = (gamma * self.omega0).unsqueeze(1)
        gb = (gamma * self.omega_base).unsqueeze(1)
        # Even pairs (2k, 2k+1)
        v_e0, v_e1 = v[:, 0::2], v[:, 1::2]
        ang1 = gw * (v_e0 - v_e1) + gb
        c1, s1 = torch.cos(ang1), torch.sin(ang1)
        h_e0, h_e1 = self.h[:, 0::2], self.h[:, 1::2]
        r_e0 = c1 * h_e0 - s1 * h_e1
        r_e1 = s1 * h_e0 + c1 * h_e1
        h_mid = torch.stack((r_e0, r_e1), dim=2).flatten(1)
        # Odd pairs (2k+1, (2k+2)%d) via 1-step roll
        h_sh = torch.roll(h_mid, shifts=-1, dims=1)
        v_sh = torch.roll(v, shifts=-1, dims=1)
        ang2 = gw * (v_sh[:, 0::2] + v_sh[:, 1::2]) - gb
        c2g, s2g = torch.cos(ang2), torch.sin(ang2)
        o0, o1 = h_sh[:, 0::2], h_sh[:, 1::2]
        r_o0 = c2g * o0 - s2g * o1
        r_o1 = s2g * o0 + c2g * o1
        h_rot = torch.roll(torch.stack((r_o0, r_o1), dim=2).flatten(1), shifts=1, dims=1)

        # 7) Energy-preserving spherical-bounded state update (||h|| <= 1!)
        c = (self.alpha * gamma).unsqueeze(1)
        h_new = torch.sqrt(1.0 - c) * h_rot + torch.sqrt(c) * v
        hn = torch.linalg.norm(h_new, dim=1, keepdim=True)
        h_new = h_new / torch.clamp(hn, min=1.0)

        # 8) Strictly O(1) Local Online Plasticity (branchless, zero sync!)
        if learn:
            p_sum = p_chg.sum()
            err_p = self.q_stay - pred_delta
            z_norm2 = (self.h * self.h).sum(dim=1) + (self.a * self.a).sum(dim=1) + 0.1
            w_p = (self.eta_p * p_chg / z_norm2) / torch.clamp(p_sum, min=1.0)
            decay = 1.0 - self.eta_p * self.lam_p * (p_sum / B)
            err_w = err_p * w_p.unsqueeze(1)
            self.W_ph.mul_(decay).add_(err_w.T @ self.h)
            self.W_pa.mul_(decay).add_(err_w.T @ self.a)

            g_sum = gamma.sum()
            u2 = (u_den * u_den).sum(dim=1)
            w_o = (self.eta_w * gamma / (u2 + 0.25)) / torch.clamp(g_sum, min=1.0)
            u_hat = y @ self.W_in
            diff = u_den - u_hat
            self.W_in.add_((y * w_o.unsqueeze(1)).T @ diff)

        # 9) Anchor advance & CUSUM discharge
        pc = p_chg.unsqueeze(1)
        self.a = (1.0 - pc) * self.a + pc * u_den
        keep_q = 1.0 - pc
        self.q_stay.mul_(keep_q)
        self.q_next.mul_(keep_q)

        self.h = h_new

        if update_norm:
            hn_flat = torch.linalg.norm(self.h, dim=1)
            self.gamma_sum_t.add_(gamma.mean())
            self.pchg_sum_t.add_(p_chg.mean())
            chg_mask = p_chg > 0.5
            self.change_events_t.add_(chg_mask.float().mean())
            self.pred_adv_events_t.add_((chg_mask & (gamma < 0.25)).float().mean())
            self.max_h_norm_t = torch.maximum(self.max_h_norm_t, hn_flat.max())
            self.h_norm_sum_t.add_(hn_flat.mean())
            self.nan_count_t.add_((~torch.isfinite(self.h)).any().float())
            self.steps += 1

        return self.h


class CDGSNStackGPU:
    def __init__(self, d_in, layer_dims, device, seed=0, **kw):
        gen = torch.Generator(device=device).manual_seed(seed)
        self.layers = []
        cur = d_in
        for dh in layer_dims:
            self.layers.append(CDGSNLayerGPU(cur, dh, device, gen, **kw))
            cur = dh

    def reset_state(self, batch_size: int):
        for lyr in self.layers:
            lyr.reset_state(batch_size)

    def step(self, x, learn=True, update_norm=True):
        u = x
        outs = []
        for lyr in self.layers:
            u = lyr.step(u, learn=learn, update_norm=update_norm)
            outs.append(u)
        return outs


class HSCNTimeLayerGPU:
    """Exact Node 2189 Time-to-Space Layer T_l (strictly identical tau_1 == tau_2)."""
    def __init__(self, dim, device, alpha_f=0.50, alpha_b=0.15, gamma=0.75):
        self.dim = dim
        self.device = device
        self.alpha_f = alpha_f
        self.alpha_b = alpha_b
        self.gamma = gamma
        self.reset_state(1)

    def reset_state(self, batch_size: int):
        self.f = torch.zeros(batch_size, self.dim, device=self.device)
        self.b = torch.zeros(batch_size, self.dim, device=self.device)
        self.zp = torch.zeros(batch_size, self.dim, device=self.device)
        self.zm = torch.zeros(batch_size, self.dim, device=self.device)

    @torch.no_grad()
    def step(self, u: torch.Tensor):
        self.f.mul_(1.0 - self.alpha_f).add_(u, alpha=self.alpha_f)
        self.b.mul_(1.0 - self.alpha_b).add_(u, alpha=self.alpha_b)
        dp = F.relu(self.f - self.b)
        dm = F.relu(self.b - self.f)
        self.zp.mul_(self.gamma).add_(dp, alpha=1.0 - self.gamma)
        self.zm.mul_(self.gamma).add_(dm, alpha=1.0 - self.gamma)
        return torch.cat([self.zp, self.zm], dim=1)  # [B, 2*dim]


class HSCNPatternLayerGPU:
    """
    Exact Node 2189 Pattern Layer P_l:
      - Topological overlapping band grouping
      - Receiver frequency desensitization g_j = 1 / (1 + lam * s_bar_j)
      - W_i = W_{1,i} - W_{2,i}, cosine-like scoring h_i = W_i^T s_hat / (||W_i|| + eps)
      - Group-wise k-WTA (inference pure h_i > h_min; learning adds recruit 0.25*exp(-c_i/6))
      - Winner updates W1 (eta1), Loser updates W2 (eta2 = 0.5*eta1*k/(M-k)) -> ||W1||,||W2|| <= 1
    """
    def __init__(self, in_dim_raw, group_slices, M_per_group, k_wta, device, generator,
                 eta1=0.05, beta_f=0.002, lam_desens=5.0, s_min=0.02, h_min=0.05):
        self.in_dim = 2 * in_dim_raw  # ON + OFF
        self.G = len(group_slices)
        self.M = M_per_group
        self.k = k_wta
        self.out_dim = self.G * self.M
        self.device = device
        self.eta1 = eta1
        self.eta2 = 0.5 * eta1 * k_wta / max(1, M_per_group - k_wta)
        self.beta_f = beta_f
        self.lam_desens = lam_desens
        self.s_min = s_min
        self.h_min = h_min

        # All groups have equal raw width W_raw -> 2*W_raw ON/OFF width
        self.group_idx = torch.tensor(
            [list(range(s0, s1)) + list(range(in_dim_raw + s0, in_dim_raw + s1)) for (s0, s1) in group_slices],
            dtype=torch.long, device=device
        )  # [G, D_g]
        self.D_g = self.group_idx.shape[1]

        # Non-negative unit-norm init for W1, small background init for W2
        W1 = torch.rand(self.G, self.M, self.D_g, device=device, generator=generator) + 0.1
        W1 = W1 / (torch.linalg.norm(W1, dim=2, keepdim=True) + 1e-8)
        self.W1 = W1
        self.W2 = torch.full((self.G, self.M, self.D_g), 0.05 / math.sqrt(self.D_g), device=device)

        self.s_bar = torch.zeros(self.in_dim, device=device)
        self.win_counts = torch.zeros(self.G, self.M, device=device)
        self.reset_stats()

    def reset_stats(self):
        self.active_sum_t = torch.zeros((), device=self.device)
        self.nan_count_t = torch.zeros((), device=self.device)
        self.steps = 0

    def finalize_stats(self):
        self.active_sum = float(self.active_sum_t.item())
        self.nan_count = int(self.nan_count_t.item())

    @torch.no_grad()
    def step(self, s: torch.Tensor, learn: bool = True, update_desens: bool = True):
        # s: [B, 2*in_dim_raw]
        B = s.shape[0]
        if update_desens:
            self.s_bar.mul_(1.0 - self.beta_f).add_(s.mean(dim=0), alpha=self.beta_f)
        g = 1.0 / (1.0 + self.lam_desens * self.s_bar)
        s_tilde = s * g.unsqueeze(0)  # [B, in_dim]

        # Gather per-group inputs: [B, G, D_g]
        s_g = s_tilde[:, self.group_idx]  # [B, G, D_g]
        gnorm = torch.linalg.norm(s_g, dim=2, keepdim=True)  # [B, G, 1]
        active_g = (gnorm.squeeze(2) >= self.s_min)          # [B, G]
        s_hat = s_g / (gnorm + 1e-6)                         # [B, G, D_g]

        # Effective weights W = W1 - W2, normalized per neuron
        W = self.W1 - self.W2                                # [G, M, D_g]
        W_norm = W / (torch.linalg.norm(W, dim=2, keepdim=True) + 1e-6)

        # Batched group dot product: h[b, g, m] = sum_d s_hat[b, g, d] * W_norm[g, m, d]
        h = torch.einsum("bgd,gmd->bgm", s_hat, W_norm)      # [B, G, M]

        # Inference k-WTA output
        top_vals, top_idx = torch.topk(h, k=self.k, dim=2)
        out = torch.zeros_like(h)
        valid_mask = (top_vals > self.h_min) & active_g.unsqueeze(2)
        out.scatter_(2, top_idx, torch.where(valid_mask, top_vals, torch.zeros_like(top_vals)))

        # Online local W1-W2 learning
        if learn:
            recruit = 0.25 * torch.exp(-self.win_counts / 6.0)  # [G, M]
            h_learn = h + recruit.unsqueeze(0)
            _, l_idx = torch.topk(h_learn, k=self.k, dim=2)     # [B, G, k]
            win_mask = torch.zeros_like(h)
            win_mask.scatter_(2, l_idx, 1.0)
            # Only learn on active groups!
            ag = active_g.float().unsqueeze(2)                  # [B, G, 1]
            win_m = win_mask * ag                               # [B, G, M]
            lose_m = (1.0 - win_mask) * ag                      # [B, G, M]

            # Update win counts
            self.win_counts.add_(win_m.sum(dim=0))

            # Batched convex-combination updates per group-neuron
            w_cnt = win_m.sum(dim=0)                            # [G, M]
            l_cnt = lose_m.sum(dim=0)                           # [G, M]
            w_sum_s = torch.einsum("bgm,bgd->gmd", win_m, s_hat)
            l_sum_s = torch.einsum("bgm,bgd->gmd", lose_m, s_hat)

            # Effective convex rate scaled by fraction of active batch items (strictly in [0, 1])
            eff_e1 = (self.eta1 * (w_cnt / max(1, B))).clamp(max=0.5).unsqueeze(2)
            eff_e2 = (self.eta2 * (l_cnt / max(1, B))).clamp(max=0.5).unsqueeze(2)
            w_mean_s = w_sum_s / (w_cnt.unsqueeze(2) + 1e-8)
            l_mean_s = l_sum_s / (l_cnt.unsqueeze(2) + 1e-8)

            self.W1.mul_(1.0 - eff_e1).add_(w_mean_s * eff_e1)
            self.W2.mul_(1.0 - eff_e2).add_(l_mean_s * eff_e2)

        out_flat = out.reshape(B, self.out_dim)
        if update_desens:
            self.nan_count_t.add_((~torch.isfinite(out_flat)).any().float())
            self.active_sum_t.add_((out_flat > 0).float().mean())
            self.steps += 1
        return out_flat


class HSCNStackGPU:
    """
    Exact Node 2189 Alternating Stack: X -> T1 -> P1 -> T2 -> P2 (strictly tau_1 == tau_2).
    SHD topology:
      P1: 14 overlapping frequency bands across 700 ch (width 100, stride 46 -> 14 bands covering [0..698]),
          M1=16, k1=2 (12.5% density) -> dim 224.
      P2: 10 overlapping groups of 4 adjacent P1 bands (stride 1 on bands 0..13 -> 11 groups, use 10: [0..4]..[9..13] + [10..14] -> 10 groups of 4*16=64),
          M2=16, k2=2 (12.5% density) -> dim 160.
      Total dim = 224 + 160 = 384 (exact match to C-DGSN!).
    """
    def __init__(self, d_in=700, wide_only=False, device="cuda", seed=0,
                 alpha_f=0.50, alpha_b=0.15, gamma=0.75):
        gen = torch.Generator(device=device).manual_seed(seed)
        self.wide_only = wide_only
        # 14 overlapping bands of width 100 covering [0, 700]
        starts = [int(round(i * (d_in - 100) / 13.0)) for i in range(14)]
        p1_slices = [(s, s + 100) for s in starts]

        self.T1 = HSCNTimeLayerGPU(d_in, device, alpha_f=alpha_f, alpha_b=alpha_b, gamma=gamma)
        if wide_only:
            # P1_wide matching N1+N2 = 384 -> 14 bands * 28 neurons = 392, k=4 (~14% density)
            self.P1 = HSCNPatternLayerGPU(d_in, p1_slices, M_per_group=28, k_wta=4, device=device, generator=gen)
            self.T2 = None
            self.P2 = None
        else:
            self.P1 = HSCNPatternLayerGPU(d_in, p1_slices, M_per_group=16, k_wta=2, device=device, generator=gen)
            # STRICTLY identical tau_2 == tau_1!
            self.T2 = HSCNTimeLayerGPU(self.P1.out_dim, device, alpha_f=alpha_f, alpha_b=alpha_b, gamma=gamma)
            # 10 overlapping groups of 4 adjacent P1 bands (4*16=64 channels each)
            p2_starts = [int(round(i * (14 - 4) / 9.0)) for i in range(10)]
            p2_slices = [(s * 16, (s + 4) * 16) for s in p2_starts]
            self.P2 = HSCNPatternLayerGPU(self.P1.out_dim, p2_slices, M_per_group=16, k_wta=2, device=device, generator=gen)

    def reset_state(self, batch_size: int):
        self.T1.reset_state(batch_size)
        if self.T2 is not None:
            self.T2.reset_state(batch_size)

    @torch.no_grad()
    def step(self, x, learn=True, update_norm=True):
        s1 = self.T1.step(x)
        p1 = self.P1.step(s1, learn=learn, update_desens=update_norm)
        if self.wide_only:
            return [p1]
        s2 = self.T2.step(p1)
        p2 = self.P2.step(s2, learn=learn, update_desens=update_norm)
        return [p1, p2]


# ==============================================================================
# 4. Matched GPU Baselines (D_tot = 384)
# ==============================================================================

class MultiScaleLPFGPU:
    def __init__(self, d_in, alphas=(0.65, 0.20, 0.06, 0.02), out_dim=384, device="cuda", seed=0):
        gen = torch.Generator(device=device).manual_seed(seed)
        self.alphas = alphas
        self.per = out_dim // len(alphas)
        self.out_dim = self.per * len(alphas)
        self.device = device
        self.W = ortho_init(self.out_dim, d_in, device, gen)
        a_vec = []
        for a in alphas:
            a_vec.extend([a] * self.per)
        self.a_vec = torch.tensor(a_vec, device=device).unsqueeze(0)  # [1, D]
        self.reset_state(1)

    def reset_state(self, batch_size: int):
        self.h = torch.zeros(batch_size, self.out_dim, device=self.device)

    @torch.no_grad()
    def step(self, x, learn=False, update_norm=False):
        px = x @ self.W.T
        self.h = (1.0 - self.a_vec) * self.h + self.a_vec * px
        return [self.h]


class ESNGPU:
    def __init__(self, d_in, d_hid=384, alpha=0.50, rho=0.96, device="cuda", seed=0):
        gen = torch.Generator(device=device).manual_seed(seed)
        self.d_hid = d_hid
        self.alpha = alpha
        self.device = device
        self.W_in = torch.randn(d_hid, d_in, device=device, generator=gen) * (0.8 / math.sqrt(d_in))
        W = torch.randn(d_hid, d_hid, device=device, generator=gen) / math.sqrt(d_hid)
        eigvals = torch.linalg.eigvals(W).abs().max().item()
        self.W_rec = W * (rho / max(1e-6, eigvals))
        self.reset_state(1)

    def reset_state(self, batch_size: int):
        self.h = torch.zeros(batch_size, self.d_hid, device=self.device)

    @torch.no_grad()
    def step(self, x, learn=False, update_norm=False):
        pre = self.h @ self.W_rec.T + x @ self.W_in.T
        self.h = (1.0 - self.alpha) * self.h + self.alpha * torch.tanh(pre)
        return [self.h]


class OnlineLMUGPU:
    """Exact Legendre Memory Unit / HiPPO-Translated (Voelker et al. 2019), ZOH matrix exp discretization."""
    def __init__(self, d_in, order=8, channels=48, theta=40.0, device="cuda", seed=0):
        gen = torch.Generator(device=device).manual_seed(seed)
        self.order = order
        self.channels = channels
        self.device = device
        self.W_in = ortho_init(channels, d_in, device, gen)
        q = order
        Q = np.arange(q, dtype=np.float64)
        R = 2 * Q + 1
        A = np.zeros((q, q), dtype=np.float64)
        B = np.zeros((q, 1), dtype=np.float64)
        for i in range(q):
            B[i, 0] = ((-1.0) ** i) * R[i] / theta
            for j in range(q):
                A[i, j] = (-1.0 if i < j else ((-1.0) ** (i - j + 1))) * R[i] / theta
        # Exact ZOH discretization via matrix exponential on augmented block matrix
        M_aug = np.zeros((q + 1, q + 1), dtype=np.float64)
        M_aug[:q, :q] = A
        M_aug[:q, q:] = B
        from scipy.linalg import expm
        E = expm(M_aug)
        self.Ad = torch.tensor(E[:q, :q], dtype=torch.float32, device=device)  # [q, q]
        self.Bd = torch.tensor(E[:q, q], dtype=torch.float32, device=device)   # [q]
        self.reset_state(1)

    def reset_state(self, batch_size: int):
        self.M = torch.zeros(batch_size, self.channels, self.order, device=self.device)

    @torch.no_grad()
    def step(self, x, learn=False, update_norm=False):
        u = x @ self.W_in.T  # [B, C]
        self.M = torch.einsum("bcq,pq->bcp", self.M, self.Ad) + u.unsqueeze(2) * self.Bd.view(1, 1, -1)
        return [self.M.reshape(x.shape[0], -1)]


# ==============================================================================
# 5. Batched Feature Extraction & Speaker-Disjoint Linear Probe Evaluation
# ==============================================================================

@torch.no_grad()
def extract_clip_features(model, seqs, device, batch_size=128, tail_window=5, mean_pool=False):
    """
    Run frozen model on variable-length clips in batches.
    Returns per-layer list of numpy arrays:
      - final_feats[layer]: [N, D_l] single final-timestep state h_T
      - tail_feats[layer]:  [N, D_l] mean over last `tail_window` steps (50ms, strictly inside identical suffix!)
      - mean_feats[layer]:  [N, D_l] full-clip mean (only when mean_pool=True for aux 20-class SHD)
    """
    N = len(seqs)
    n_layers = None
    final_list = None
    tail_list = None
    mean_list = None

    for start in range(0, N, batch_size):
        batch = seqs[start:start + batch_size]
        B = len(batch)
        lens = [s.shape[0] for s in batch]
        T_max = max(lens)
        d_in = batch[0].shape[1]
        x_pad = np.zeros((T_max, B, d_in), dtype=np.float32)
        for bi, s in enumerate(batch):
            x_pad[:s.shape[0], bi, :] = s
        x_t = torch.from_numpy(x_pad).to(device)

        model.reset_state(B)
        # Collect per-step outputs only when needed into CPU/GPU buffers
        b_final = None
        b_tail = None
        b_tail_cnt = torch.zeros(B, 1, device=device)
        b_mean = None
        lens_t = torch.tensor(lens, device=device)

        for t in range(T_max):
            outs = model.step(x_t[t], learn=False, update_norm=False)
            if n_layers is None:
                n_layers = len(outs)
                final_list = [[] for _ in range(n_layers)]
                tail_list = [[] for _ in range(n_layers)]
                mean_list = [[] for _ in range(n_layers)]
            if b_final is None:
                b_final = [torch.zeros(B, o.shape[1], device=device) for o in outs]
                b_tail = [torch.zeros(B, o.shape[1], device=device) for o in outs]
                if mean_pool:
                    b_mean = [torch.zeros(B, o.shape[1], device=device) for o in outs]

            is_last = (lens_t == (t + 1))
            in_tail = (t >= (lens_t - tail_window)) & (t < lens_t)
            in_clip = (t < lens_t)

            b_tail_cnt.add_(in_tail.float().unsqueeze(1))
            m_last = is_last.float().unsqueeze(1)
            m_tail = in_tail.float().unsqueeze(1)
            m_clip = in_clip.float().unsqueeze(1)
            for li, o in enumerate(outs):
                b_final[li].add_(o * m_last)
                b_tail[li].add_(o * m_tail)
                if mean_pool:
                    b_mean[li].add_(o * m_clip)

        for li in range(n_layers):
            final_list[li].append(b_final[li].cpu().numpy())
            tail_list[li].append((b_tail[li] / torch.clamp(b_tail_cnt, min=1.0)).cpu().numpy())
            if mean_pool:
                mean_list[li].append((b_mean[li] / lens_t.float().unsqueeze(1)).cpu().numpy())

    finals = [np.concatenate(lst, axis=0) for lst in final_list]
    tails = [np.concatenate(lst, axis=0) for lst in tail_list]
    means = [np.concatenate(lst, axis=0) for lst in mean_list] if mean_pool else None
    return finals, tails, means


def eval_group_ridge(X: np.ndarray, y: np.ndarray, groups: np.ndarray, alphas=(1.0, 10.0, 100.0)):
    """Strictly unbiased Speaker-Disjoint GroupKFold Ridge probe (inner-split alpha selection ONLY on train fold!)."""
    uniq_g = np.unique(groups)
    n_splits = min(5, len(uniq_g))
    if n_splits < 2:
        groups = np.arange(len(y)) // 2 % 5
        n_splits = 5
    gkf = GroupKFold(n_splits=n_splits)
    accs = []
    for tr, te in gkf.split(X, y, groups):
        mu = X[tr].mean(axis=0, keepdims=True)
        sd = X[tr].std(axis=0, keepdims=True) + 1e-5
        Xtr = (X[tr] - mu) / sd
        Xte = (X[te] - mu) / sd
        # Inner train/val split strictly inside tr (aligned to even pairs)
        n_in = int(0.8 * len(tr))
        n_in -= n_in % 2
        best_a = alphas[1]
        best_v = -1.0
        for a in alphas:
            c_in = RidgeClassifier(alpha=a)
            c_in.fit(Xtr[:n_in], y[tr][:n_in])
            v = float((c_in.predict(Xtr[n_in:]) == y[tr][n_in:]).mean())
            if v > best_v:
                best_v = v
                best_a = a
        clf = RidgeClassifier(alpha=best_a)
        clf.fit(Xtr, y[tr])
        accs.append(float((clf.predict(Xte) == y[te]).mean()))
    return float(np.mean(accs))


def participation_rank_np(H: np.ndarray):
    Hc = H - H.mean(axis=0, keepdims=True)
    C = (Hc.T @ Hc) / max(1, H.shape[0])
    tr = float(np.trace(C))
    tr2 = float(np.sum(C * C))
    return (tr * tr) / (tr2 + 1e-12)


def compute_half_life(lens, accs):
    """Interpolate suffix length where accuracy drops halfway from accs[0] toward 0.50."""
    target = 0.5 + 0.5 * (accs[0] - 0.5)
    if accs[0] <= 0.52:
        return 0.0
    for i in range(len(lens) - 1):
        if accs[i] >= target >= accs[i + 1]:
            denom = max(1e-6, accs[i] - accs[i + 1])
            frac = (accs[i] - target) / denom
            return float(lens[i] + frac * (lens[i + 1] - lens[i]))
    if accs[-1] >= target:
        return float(lens[-1])
    return 0.0


# ==============================================================================
# 6. Main Benchmark Runner
# ==============================================================================

def run_seed(seed, train_clips, test_clips, test_labels, test_speakers, device, batch_streams=16):
    t_s = time.time()
    print(f"\n================ SEED {seed} ================", flush=True)
    streams_np = build_parallel_streams(train_clips, n_streams=batch_streams, seed=100 + seed)
    T_stream = streams_np.shape[0]
    print(f"[Stream] Shape={streams_np.shape} (total 1-pass frames={T_stream*batch_streams:,}, NO boundary IDs)", flush=True)

    # Build probes (fixed per seed)
    p1_seqs, p1_y, p1_g, p1_tail_mean = build_p1_dataset(test_clips, test_labels, test_speakers, max_pairs=500, seed=200 + seed)
    suffix_lens = [0, 10, 20, 35, 50]
    p2_sets = {L: build_p2_suffix_dataset(test_clips, test_labels, test_speakers, L, n_pairs=300, seed=300 + seed) for L in suffix_lens}
    gap_lens = [5, 15, 25, 40]
    gap_sets = {G: build_p2_gap_dataset(test_clips, test_labels, test_speakers, G, n_pairs=300, seed=400 + seed) for G in gap_lens}

    # Gate 0 Confound Check on P1
    static_X = np.stack([s.mean(axis=0) for s in p1_seqs], axis=0)
    last_X = np.stack([s[-1] for s in p1_seqs], axis=0)
    static_acc = eval_group_ridge(static_X, p1_y, p1_g)
    last_acc = eval_group_ridge(last_X, p1_y, p1_g)
    p2_20_seqs, p2_20_y, p2_20_g = p2_sets[20]
    p2_static_acc = eval_group_ridge(np.stack([x.mean(axis=0) for x in p2_20_seqs], axis=0), p2_20_y, p2_20_g)
    p2_last_acc = eval_group_ridge(np.stack([x[-1] for x in p2_20_seqs], axis=0), p2_20_y, p2_20_g)
    print(f"[Gate 0 Confound] P1 (tail~{p1_tail_mean*10:.0f}ms) Static={static_acc*100:.2f}% Last={last_acc*100:.2f}% | "
          f"P2(S=20) Static={p2_static_acc*100:.2f}% Last={p2_last_acc*100:.2f}%", flush=True)

    # Instantiate ALL models (matched total state dim D_tot=384)
    models = {
        "CDGSN_3L":        CDGSNStackGPU(700, [128, 128, 128], device=device, seed=seed),
        "CDGSN_2L":        CDGSNStackGPU(700, [192, 192], device=device, seed=seed),
        "CDGSN_1L_Wide":   CDGSNStackGPU(700, [384], device=device, seed=seed),
        "CDGSN_3L_Frozen": CDGSNStackGPU(700, [128, 128, 128], device=device, seed=seed),
        "HSCN_Stack":      HSCNStackGPU(700, wide_only=False, device=device, seed=seed),
        "HSCN_P1_Wide":    HSCNStackGPU(700, wide_only=True, device=device, seed=seed),
        "HSCN_Rand_Stack": HSCNStackGPU(700, wide_only=False, device=device, seed=seed),
        "LPF_Fast":        MultiScaleLPFGPU(700, alphas=(0.50,), out_dim=384, device=device, seed=seed),
        "LPF_Multi":       MultiScaleLPFGPU(700, alphas=(0.65, 0.20, 0.06, 0.02), out_dim=384, device=device, seed=seed),
        "ESN":             ESNGPU(700, d_hid=384, alpha=0.50, rho=0.96, device=device, seed=seed),
        "LMU_Fast10":      OnlineLMUGPU(700, order=8, channels=48, theta=10.0, device=device, seed=seed),
        "LMU_Oracle40":    OnlineLMUGPU(700, order=8, channels=48, theta=40.0, device=device, seed=seed),
    }

    learn_flags = {
        "CDGSN_3L":        (True, True),
        "CDGSN_2L":        (True, True),
        "CDGSN_1L_Wide":   (True, True),
        "CDGSN_3L_Frozen": (False, True),  # Fair online interface norm, plasticity OFF
        "HSCN_Stack":      (True, True),
        "HSCN_P1_Wide":    (True, True),
        "HSCN_Rand_Stack": (False, True),  # Fair Rx-desens, W1/W2 frozen
    }

    # 1-Pass Streaming Training on GPU (chunked transfer to keep VRAM tiny)
    print("[1-Pass Streaming] Running unlabeled continuous stream on GPU...", flush=True)
    for mname, (do_learn, do_norm) in learn_flags.items():
        tm = time.time()
        m = models[mname]
        m.reset_state(batch_streams)
        chunk = 2000
        for t0 in range(0, T_stream, chunk):
            x_chunk = torch.from_numpy(streams_np[t0:t0 + chunk]).to(device)
            for t in range(x_chunk.shape[0]):
                m.step(x_chunk[t], learn=do_learn, update_norm=do_norm)
        print(f"  Streamed {mname:16s} in {time.time()-tm:5.1f}s", flush=True)

    # Diagnostics
    diag = {"static_mean_p1": static_acc, "last_frame_p1": last_acc, "p1_mean_tail_bins": p1_tail_mean}
    for mname in ["CDGSN_3L", "CDGSN_2L", "CDGSN_3L_Frozen"]:
        ld = []
        for li, lyr in enumerate(models[mname].layers):
            lyr.finalize_stats()
            mg = lyr.gamma_sum / max(1, lyr.steps)
            mp = lyr.pchg_sum / max(1, lyr.steps)
            tau_eff = 1.0 / max(1e-6, lyr.alpha * mg)
            chg = lyr.change_events / max(1, lyr.steps)
            padv = lyr.pred_adv_events / max(1e-9, lyr.change_events)
            wp_f = float(torch.sqrt((lyr.W_ph ** 2).sum() + (lyr.W_pa ** 2).sum()).item())
            ld.append({
                "layer": li + 1, "mean_gamma": mg, "mean_pchg": mp, "tau_eff": tau_eff,
                "chg_rate": chg, "pred_adv_frac": padv,
                "max_h_norm": lyr.max_h_norm, "mean_h_norm": lyr.h_norm_sum / max(1, lyr.steps),
                "wp_frob": wp_f, "nan_count": lyr.nan_count,
            })
        diag[mname] = ld
        print(f"[Diag {mname}]", flush=True)
        for row in ld:
            print(f"  L{row['layer']}: gamma={row['mean_gamma']:.4f} tau_eff={row['tau_eff']:6.1f} "
                  f"chg_rate={row['chg_rate']:.4f} pred_adv={row['pred_adv_frac']*100:4.1f}% "
                  f"||h||={row['mean_h_norm']:.3f}(max={row['max_h_norm']:.4f}) ||Wp||={row['wp_frob']:.2f} nan={row['nan_count']}", flush=True)

    for mname in ["HSCN_Stack", "HSCN_P1_Wide", "HSCN_Rand_Stack"]:
        m = models[mname]
        m.P1.finalize_stats()
        if m.P2 is not None:
            m.P2.finalize_stats()
        p1_d = m.P1.active_sum / max(1, m.P1.steps)
        p1_dead = int((m.P1.win_counts == 0).sum().item())
        p1_wmax = float(torch.linalg.norm(m.P1.W1 - m.P1.W2, dim=2).max().item())
        entry = {"P1_density": p1_d, "P1_dead": p1_dead, "P1_max_Wdiff": p1_wmax, "P1_nan": m.P1.nan_count}
        if m.P2 is not None:
            entry["P2_density"] = m.P2.active_sum / max(1, m.P2.steps)
            entry["P2_dead"] = int((m.P2.win_counts == 0).sum().item())
            entry["P2_max_Wdiff"] = float(torch.linalg.norm(m.P2.W1 - m.P2.W2, dim=2).max().item())
            entry["P2_nan"] = m.P2.nan_count
        diag[mname] = entry
        print(f"[Diag {mname}] {entry}", flush=True)

    # Probe Evaluation Specification: (label, model_key, layer_idx)
    eval_specs = [
        ("CDGSN_3L_L1",        "CDGSN_3L",        0),
        ("CDGSN_3L_L2",        "CDGSN_3L",        1),
        ("CDGSN_3L_L3",        "CDGSN_3L",        2),
        ("CDGSN_2L_L1",        "CDGSN_2L",        0),
        ("CDGSN_2L_L2",        "CDGSN_2L",        1),
        ("CDGSN_1L_Wide",      "CDGSN_1L_Wide",   0),
        ("CDGSN_3L_Frozen_L3", "CDGSN_3L_Frozen", 2),
        ("HSCN_P1",            "HSCN_Stack",      0),
        ("HSCN_P2",            "HSCN_Stack",      1),
        ("HSCN_P1_Wide",       "HSCN_P1_Wide",    0),
        ("HSCN_Rand_P1",       "HSCN_Rand_Stack", 0),
        ("HSCN_Rand_P2",       "HSCN_Rand_Stack", 1),
        ("LPF_Fast",           "LPF_Fast",        0),
        ("LPF_Multi",          "LPF_Multi",       0),
        ("ESN",                "ESN",             0),
        ("LMU_Fast10",         "LMU_Fast10",      0),
        ("LMU_Oracle40",       "LMU_Oracle40",    0),
    ]

    # Cache extraction per model_key
    p1_cache = {}
    p2_cache = {L: {} for L in suffix_lens}
    gap_cache = {G: {} for G in gap_lens}
    shd20_cache = {}

    # Subset 800 test clips for fast aux 20-class SHD health check
    rng_aux = np.random.default_rng(999 + seed)
    aux_idx = rng_aux.choice(len(test_clips), size=min(800, len(test_clips)), replace=False)
    aux_seqs = [test_clips[i] for i in aux_idx]
    aux_y = test_labels[aux_idx]
    aux_g = test_speakers[aux_idx]

    print("[Probes] Extracting frozen representations & running speaker-disjoint Ridge probes...", flush=True)
    for mkey, model in models.items():
        p1_cache[mkey] = extract_clip_features(model, p1_seqs, device, batch_size=128, tail_window=5, mean_pool=False)
        for L in suffix_lens:
            p2_cache[L][mkey] = extract_clip_features(model, p2_sets[L][0], device, batch_size=128, tail_window=5, mean_pool=False)
        for G in gap_lens:
            gap_cache[G][mkey] = extract_clip_features(model, gap_sets[G][0], device, batch_size=128, tail_window=5, mean_pool=False)
        shd20_cache[mkey] = extract_clip_features(model, aux_seqs, device, batch_size=128, tail_window=5, mean_pool=True)[2]

    results = {"diag": diag, "p1_final": {}, "p1_tail50": {}, "pr_p1": {}, "p2_final": {}, "p2_tail50": {},
               "p2_half_life": {}, "gap_tail50": {}, "shd20_aux": {}}

    for label, mkey, li in eval_specs:
        f_fin, f_tail, _ = p1_cache[mkey]
        results["p1_final"][label] = eval_group_ridge(f_fin[li], p1_y, p1_g)
        results["p1_tail50"][label] = eval_group_ridge(f_tail[li], p1_y, p1_g)
        results["pr_p1"][label] = participation_rank_np(f_fin[li])

        p2_f, p2_t = [], []
        for L in suffix_lens:
            ff, ft, _ = p2_cache[L][mkey]
            p2_f.append(eval_group_ridge(ff[li], p2_sets[L][1], p2_sets[L][2]))
            p2_t.append(eval_group_ridge(ft[li], p2_sets[L][1], p2_sets[L][2]))
        results["p2_final"][label] = p2_f
        results["p2_tail50"][label] = p2_t
        results["p2_half_life"][label] = compute_half_life(suffix_lens, p2_t)

        g_t = []
        for G in gap_lens:
            _, ft, _ = gap_cache[G][mkey]
            g_t.append(eval_group_ridge(ft[li], gap_sets[G][1], gap_sets[G][2]))
        results["gap_tail50"][label] = g_t

        results["shd20_aux"][label] = eval_group_ridge(shd20_cache[mkey][li], aux_y, aux_g)

    print(f"[Seed {seed} Summary | elapsed {time.time()-t_s:.1f}s]", flush=True)
    for label, _, _ in eval_specs:
        p2s = "/".join(f"{x*100:4.1f}" for x in results["p2_tail50"][label])
        gs = "/".join(f"{x*100:4.1f}" for x in results["gap_tail50"][label])
        print(f"  {label:19s} | P1(fin/50ms)={results['p1_final'][label]*100:5.1f}/{results['p1_tail50'][label]*100:5.1f} "
              f"| P2[0/10/20/35/50]={p2s} (T1/2={results['p2_half_life'][label]:4.1f}) "
              f"| Gap[5/15/25/40]={gs} | PR={results['pr_p1'][label]:5.1f} | SHD20={results['shd20_aux'][label]*100:4.1f}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="/content/shd_data")
    parser.add_argument("--out-json", type=str, default="/content/shd_stage1_results.json")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--batch-streams", type=int, default=16)
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

    paths = ensure_shd(Path(args.data_dir))
    print("[SHD] Loading & binning at dt=10ms...", flush=True)
    tr_clips, tr_y, tr_spk, tr_len = load_shd_binned(paths["train"])
    te_clips, te_y, te_spk, te_len = load_shd_binned(paths["test"])
    print(f"[SHD] Train={len(tr_clips)} (median len={np.median(tr_len):.0f} bins, speakers={len(np.unique(tr_spk))}), "
          f"Test={len(te_clips)} (median len={np.median(te_len):.0f} bins, speakers={len(np.unique(te_spk))})", flush=True)

    per_seed = {}
    for s in args.seeds:
        per_seed[str(s)] = run_seed(s, tr_clips, te_clips, te_y, te_spk, device, batch_streams=args.batch_streams)

    # Aggregate mean & std across seeds
    labels = list(per_seed[str(args.seeds[0])]["p1_final"].keys())
    summary = {"meta": {"seeds": args.seeds, "batch_streams": args.batch_streams,
                        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
                        "elapsed_sec": time.time() - t0},
               "agg": {}, "per_seed": per_seed}

    for lbl in labels:
        p1f = [per_seed[str(s)]["p1_final"][lbl] for s in args.seeds]
        p1t = [per_seed[str(s)]["p1_tail50"][lbl] for s in args.seeds]
        p2f = np.mean([per_seed[str(s)]["p2_final"][lbl] for s in args.seeds], axis=0).tolist()
        p2t = np.mean([per_seed[str(s)]["p2_tail50"][lbl] for s in args.seeds], axis=0).tolist()
        gapt = np.mean([per_seed[str(s)]["gap_tail50"][lbl] for s in args.seeds], axis=0).tolist()
        hl = [per_seed[str(s)]["p2_half_life"][lbl] for s in args.seeds]
        pr = [per_seed[str(s)]["pr_p1"][lbl] for s in args.seeds]
        s20 = [per_seed[str(s)]["shd20_aux"][lbl] for s in args.seeds]
        summary["agg"][lbl] = {
            "p1_final_mean": float(np.mean(p1f)), "p1_final_std": float(np.std(p1f)),
            "p1_tail50_mean": float(np.mean(p1t)), "p1_tail50_std": float(np.std(p1t)),
            "p2_final_mean": p2f, "p2_tail50_mean": p2t,
            "p2_half_life_mean": float(np.mean(hl)),
            "gap_tail50_mean": gapt,
            "pr_mean": float(np.mean(pr)),
            "shd20_mean": float(np.mean(s20)),
        }

    with open(args.out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== ALL SEEDS DONE in {time.time()-t0:.1f}s | Saved to {args.out_json} ===", flush=True)


if __name__ == "__main__":
    main()
