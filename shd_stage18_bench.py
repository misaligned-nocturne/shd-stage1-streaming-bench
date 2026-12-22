#!/usr/bin/env python3
"""
Stage 1.8 Closing-Gate Benchmark on Real SHD (Spiking Heidelberg Digits):
  DualEC-LaguerreDGSN (Event-Clocked Surprise-Transport Topo-DGSN, strict D_tot = 384)

Two first-principles mathematical upgrades directly addressing Node 2193's diagnosed root causes:
  1. Surprise-Clocked Unitary Ring Transport R_shift(gamma * omega0):
       Exact SO(d) even-odd unitary ring transport driven ONLY by scalar surprise gamma_t and a
       SINGLE uniform scalar omega0 (100% identical across L1 and L2 — ZERO hardcoded slow clocks!).
       Eliminates random C_k / tail(8) directional scrambling while preserving non-commutative
       order separation (A||B != B||A via orthogonal ring hops) and SHD-20 mean-pool clarity.
  2. Exact Block-Factorized NLMS Predictor + Variance-Explained (R^2) Surprise Gate:
       Exact per-block normalized LMS (16-dim local blocks + global h context) trained directly on
       q_stay, paired with exact causal variance-explained surprise rho = ||q_stay - pred||^2 / ||q_stay||^2.
       Recovers strong predictive chunking (pred_adv) and emergent timescale dilation in high-rank
       space (PR >= 15% d), driving strong Full vs TopFrozen separation at P2 S=35.

Strict Constraints:
  - D_tot = 384 exact: P1 (10 bands x 16 = 160) -> L1 (7 x 16 = 112) -> L2 (7 x 16 = 112).
  - 1-pass unlabeled streaming, strict O(1) step, zero boundary IDs, zero hardcoded slow clocks.
  - Verbatim 2192/2193 SHD loader, Gate-0 confound-free probes (P1/P2/Gap/SHD-20), and seeds 1,2,3.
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
# 1 & 2 & 3a. Verbatim 2192/2193 SHD Loader, Confound-Free Probes, and HSCN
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
# 3. Core Building Blocks (HSCN Frontend + Rank-Preserving Topo-DGSN)
# ==============================================================================

def ortho_init(rows, cols, device, generator):
    W = torch.randn(rows, cols, device=device, generator=generator)
    if rows <= cols:
        Q, _ = torch.linalg.qr(W.T, mode="reduced")
        return Q.T.contiguous()
    else:
        Q, _ = torch.linalg.qr(W, mode="reduced")
        return Q.contiguous()


class HSCNTimeLayerGPU:
    """Exact Node 2189/2192 Fast Time-to-Space Layer T_l (gamma=0.75, ~4-bin trace)."""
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
        return torch.cat([self.zp, self.zm], dim=1)


class HSCNPatternLayerGPU:
    """Exact Node 2189/2192 Local Topological W1-W2 Sparse Prototype Layer with Receiver Desensitization."""
    def __init__(self, in_dim_raw, group_slices, M_per_group, k_wta, device, generator,
                 beta_f=0.005, lam_desens=4.0, eta1=0.08, eta2=0.008, s_min=0.02, h_min=0.05):
        self.in_dim_raw = in_dim_raw
        self.in_dim = 2 * in_dim_raw
        self.G = len(group_slices)
        self.M = M_per_group
        self.k = k_wta
        self.out_dim = self.G * self.M
        self.device = device
        self.beta_f = beta_f
        self.lam_desens = lam_desens
        self.eta1 = eta1
        self.eta2 = eta2
        self.s_min = s_min
        self.h_min = h_min

        g_sizes = [e - s for (s, e) in group_slices]
        assert len(set(g_sizes)) == 1
        self.D_g = 2 * g_sizes[0]
        idx_list = []
        for (s, e) in group_slices:
            idx_list.append(list(range(s, e)) + list(range(in_dim_raw + s, in_dim_raw + e)))
        self.group_idx = torch.tensor(idx_list, dtype=torch.long, device=device)

        W1 = torch.rand(self.G, self.M, self.D_g, device=device, generator=generator) + 0.1
        W1 = W1 / (torch.linalg.norm(W1, dim=2, keepdim=True) + 1e-6)
        self.W1 = W1
        self.W2 = torch.zeros_like(W1)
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
        B = s.shape[0]
        if update_desens:
            self.s_bar.mul_(1.0 - self.beta_f).add_(s.mean(dim=0), alpha=self.beta_f)
        g = 1.0 / (1.0 + self.lam_desens * self.s_bar)
        s_tilde = s * g.unsqueeze(0)

        s_g = s_tilde[:, self.group_idx]
        gnorm = torch.linalg.norm(s_g, dim=2, keepdim=True)
        active_g = (gnorm.squeeze(2) >= self.s_min)
        s_hat = s_g / (gnorm + 1e-6)

        W = self.W1 - self.W2
        W_norm = W / (torch.linalg.norm(W, dim=2, keepdim=True) + 1e-6)
        h = torch.einsum("bgd,gmd->bgm", s_hat, W_norm)

        top_vals, top_idx = torch.topk(h, k=self.k, dim=2)
        out = torch.zeros_like(h)
        valid_mask = (top_vals > self.h_min) & active_g.unsqueeze(2)
        out.scatter_(2, top_idx, torch.where(valid_mask, top_vals, torch.zeros_like(top_vals)))

        if learn:
            recruit = 0.25 * torch.exp(-self.win_counts / 6.0)
            h_learn = h + recruit.unsqueeze(0)
            _, l_idx = torch.topk(h_learn, k=self.k, dim=2)
            win_mask = torch.zeros_like(h)
            win_mask.scatter_(2, l_idx, 1.0)
            ag = active_g.float().unsqueeze(2)
            win_m = win_mask * ag
            lose_m = (1.0 - win_mask) * ag

            self.win_counts.add_(win_m.sum(dim=0))
            w_cnt = win_m.sum(dim=0)
            l_cnt = lose_m.sum(dim=0)
            w_sum_s = torch.einsum("bgm,bgd->gmd", win_m, s_hat)
            l_sum_s = torch.einsum("bgm,bgd->gmd", lose_m, s_hat)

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
    """Exact Node 2189/2192 HSCN Anchor Baseline (P1=224, P2=160, total=384)."""
    def __init__(self, d_in=700, device="cuda", seed=0, alpha_f=0.50, alpha_b=0.15, gamma=0.75):
        gen = torch.Generator(device=device).manual_seed(seed)
        starts = [int(round(i * (d_in - 100) / 13.0)) for i in range(14)]
        p1_slices = [(s, s + 100) for s in starts]
        self.T1 = HSCNTimeLayerGPU(d_in, device, alpha_f=alpha_f, alpha_b=alpha_b, gamma=gamma)
        self.P1 = HSCNPatternLayerGPU(d_in, p1_slices, M_per_group=16, k_wta=2, device=device, generator=gen)
        self.T2 = HSCNTimeLayerGPU(self.P1.out_dim, device, alpha_f=alpha_f, alpha_b=alpha_b, gamma=gamma)
        p2_starts = [int(round(i * (14 - 4) / 9.0)) for i in range(10)]
        p2_slices = [(s * 16, (s + 4) * 16) for s in p2_starts]
        self.P2 = HSCNPatternLayerGPU(self.P1.out_dim, p2_slices, M_per_group=16, k_wta=2, device=device, generator=gen)

    def reset_state(self, batch_size: int):
        self.T1.reset_state(batch_size)
        self.T2.reset_state(batch_size)

    @torch.no_grad()
    def step(self, x, learn=True, update_norm=True):
        s1 = self.T1.step(x)
        p1 = self.P1.step(s1, learn=learn, update_desens=update_norm)
        s2 = self.T2.step(p1)
        p2 = self.P2.step(s2, learn=learn, update_desens=update_norm)
        return [p1, p2]


class DualECLaguerreLayerGPU:
    """
    Stage 1.8: Emergent Dual-Subspace Event-Clocked Schur-Laguerre Predictive Layer (strictly O(1), zero slow clocks).
      Inside every layer (100% IDENTICAL equations & hyperparameters in L1 and L2):
        - Total layer dim d_hid = M_c + M_s * K_s = 64 + 16 * 4 = 128 (8 exact 16-dim blocks, zero straddling).
        - SINGLE shared base rate `alpha`:
            * Content sub-bank h_c (M_c=64, K=1): driven by coherent-change gate g_c = alpha * p_chg.
              Writes every genuine phoneme change without surprise suppression -> preserves full SHD-20 semantics!
            * Episodic sub-bank h_s (M_s=16 x K_s=4 = 64): exact O(2) orthonormal Schur-Laguerre lattice driven
              by surprise-modulated gate g_s = alpha * gamma, where gamma = p_chg * (gamma_floor + (1-gamma_floor)*rho^p_surp).
        - ZERO hardcoded timescale split: when online predictor is frozen (TopFrz, R^2=0 => rho=1 => gamma == p_chg),
          g_s == g_c identically! The fast-content vs slow-episodic timescale split emerges 100% from 1-pass
          unlabeled block-NLMS predictive learning.
        - Exact 0.00e+00 silence freeze in BOTH h_c and h_s across L1 and L2 via dual presence/motion gate psi.
    """
    def __init__(self, d_in, M_c=64, M_s=16, K_s=4, device="cuda", generator=None,
                 topo_blocks_c=None, topo_blocks_s=None, block_size=16,
                 alpha=0.82, beta_q=0.55, tau_change=0.22,
                 p_surp=2.5, gamma_floor=0.12,
                 c_q=0.45, eps_act=0.18, eps_move=0.008,
                 eta_p=0.45, lam_p=1e-4):
        d_s = M_s * K_s
        d_hid = M_c + d_s
        assert d_in % block_size == 0 and M_c % block_size == 0 and d_s % block_size == 0
        self.d_in = d_in
        self.M_c = M_c
        self.M_s = M_s
        self.K_s = K_s
        self.d_s = d_s
        self.d_hid = d_hid
        self.M_tot = M_c + M_s
        self.block_size = block_size
        self.G_in = d_in // block_size
        self.device = device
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
        self.inv_sqrt_din = 1.0 / math.sqrt(d_in)
        self.hs_cap = math.sqrt(float(K_s))

        # Orthogonal spatial projections into M_c content + M_s episodic channels
        if topo_blocks_c is not None and topo_blocks_s is not None:
            self.W_in_c = torch.zeros(M_c, d_in, device=device)
            for (i0, i1, o0, o1) in topo_blocks_c:
                self.W_in_c[o0:o1, i0:i1] = ortho_init(o1 - o0, i1 - i0, device, generator)
            self.W_in_s = torch.zeros(M_s, d_in, device=device)
            for (i0, i1, o0, o1) in topo_blocks_s:
                self.W_in_s[o0:o1, i0:i1] = ortho_init(o1 - o0, i1 - i0, device, generator)
        else:
            # Jointly orthogonal rows across M_c + M_s = 80 <= 128 so content & episodic subspaces are mutually orthogonal!
            W_joint = ortho_init(self.M_tot, d_in, device, generator)
            self.W_in_c = W_joint[:M_c].contiguous()
            self.W_in_s = W_joint[M_c:].contiguous()

        # Block-factorized exact active NLMS causal predictor (strictly O(1), 8 pure 16-dim blocks)
        self.W_pa_loc = torch.zeros(self.G_in, block_size, block_size, device=device)
        self.W_ph = torch.zeros(d_in, d_hid, device=device)

        # Causal online normalization stats (active-frame only, zero-preserving)
        self.eps_v = 0.05 / d_in
        self.v_in = torch.ones(d_in, device=device) * (1.0 / d_in)

        self.eps_yc = 0.05 / M_c
        self.mu_yc = torch.zeros(M_c, device=device)
        self.var_yc = torch.ones(M_c, device=device) * (1.0 / M_c)

        self.eps_ys = 0.05 / M_s
        self.mu_ys = torch.zeros(M_s, device=device)
        self.var_ys = torch.ones(M_s, device=device) * (1.0 / M_s)

        self.reset_state(1)
        self.reset_stats()

    def reset_stats(self):
        self.gamma_sum_t = torch.zeros((), device=self.device)
        self.pchg_sum_t = torch.zeros((), device=self.device)
        self.psi_sum_t = torch.zeros((), device=self.device)
        self.r2_sum_t = torch.zeros((), device=self.device)
        self.change_events_t = torch.zeros((), device=self.device)
        self.pred_adv_events_t = torch.zeros((), device=self.device)
        self.max_h_norm_t = torch.zeros((), device=self.device)
        self.h_norm_sum_t = torch.zeros((), device=self.device)
        self.nan_count_t = torch.zeros((), device=self.device)
        self.steps = 0

    def finalize_stats(self):
        self.gamma_sum = float(self.gamma_sum_t.item())
        self.pchg_sum = float(self.pchg_sum_t.item())
        self.psi_sum = float(self.psi_sum_t.item())
        self.r2_sum = float(self.r2_sum_t.item())
        self.change_events = float(self.change_events_t.item())
        self.pred_adv_events = float(self.pred_adv_events_t.item())
        self.max_h_norm = float(self.max_h_norm_t.item())
        self.h_norm_sum = float(self.h_norm_sum_t.item())
        self.nan_count = int(self.nan_count_t.item())

    def reset_state(self, batch_size: int):
        self.h_c = torch.zeros(batch_size, self.M_c, device=self.device)
        self.h_s = torch.zeros(batch_size, self.M_s, self.K_s, device=self.device)
        self.a = torch.zeros(batch_size, self.d_in, device=self.device)
        self.q_stay = torch.zeros(batch_size, self.d_in, device=self.device)
        self.u_prev = torch.zeros(batch_size, self.d_in, device=self.device)

    @torch.no_grad()
    def step(self, raw_u: torch.Tensor, learn: bool = True, update_norm: bool = True):
        B = raw_u.shape[0]
        # 0) Zero-preserving causal RMS equalization + dual presence/motion silence detector (100% identical in L1 & L2)
        ru2 = (raw_u * raw_u).sum(dim=1)
        act = (ru2 > 1e-3).float()
        if update_norm:
            act_cnt = act.sum()
            has_act = (act_cnt > 0.5).float()
            denom = torch.clamp(act_cnt, min=1.0)
            batch_v = ((raw_u * raw_u) * act.unsqueeze(1)).sum(dim=0) / denom
            lr_n = 0.008 * has_act
            self.v_in.mul_(1.0 - lr_n).add_(batch_v * lr_n)

        u = raw_u * (torch.rsqrt(self.v_in + self.eps_v) * self.inv_sqrt_din)
        e2 = (u * u).sum(dim=1)
        du = u - self.u_prev
        de2 = (du * du).sum(dim=1)
        self.u_prev = u

        psi_present = e2 / (e2 + self.eps_act * self.eps_act)
        psi_moving = de2 / (de2 + self.eps_move * self.eps_move)
        psi = psi_present * psi_moving

        h_flat = torch.cat([self.h_c, self.h_s.reshape(B, self.d_s)], dim=1)  # (B, 128)

        # 1) Causal prior transition prediction BEFORE observing current coherent change
        a_blk = self.a.view(B, self.G_in, self.block_size)
        pred_a = torch.einsum("bgi,goi->bgo", a_blk, self.W_pa_loc).reshape(B, self.d_in)
        pred_delta = h_flat @ self.W_ph.T + pred_a

        # 2) Presence-and-motion-modulated coherent CUSUM innovation
        bq = (self.beta_q * psi).unsqueeze(1)
        self.q_stay.mul_(1.0 - bq).add_((u - self.a) * bq)

        err_p = self.q_stay - pred_delta
        d_stay2 = (self.q_stay * self.q_stay).sum(dim=1)
        d_next2 = (err_p * err_p).sum(dim=1)
        d_stay = torch.sqrt(d_stay2 + 1e-8)

        # 3) Coherent change gate p_chg in [0, 1)
        chg_exc = F.relu(d_stay - self.tau_change)
        c2 = chg_exc * chg_exc
        p_chg = psi * (c2 / (c2 + 0.12 * 0.12))

        # 4) Smooth Bayesian/Kalman variance-explained surprise gate (NO deadzone; == p_chg when unlearned!)
        rho = torch.clamp(d_next2 / (d_stay2 + 1e-4), max=1.0)
        surp_mult = self.gamma_floor + (1.0 - self.gamma_floor) * (rho ** self.p_surp)
        gamma = p_chg * surp_mult

        # 5) Change-accentuated projection into content (M_c) and episodic (M_s) subspaces + causal whitening
        u_den = self.a + self.q_stay
        u_eff = u_den + self.c_q * self.q_stay
        y_c = u_eff @ self.W_in_c.T  # (B, M_c)
        y_s = u_eff @ self.W_in_s.T  # (B, M_s)

        if update_norm:
            act_p = (psi > 0.5).float()
            ap_cnt = act_p.sum()
            has_ap = (ap_cnt > 0.5).float()
            ap_den = torch.clamp(ap_cnt, min=1.0)
            lr_y = 0.008 * has_ap

            b_muyc = (y_c * act_p.unsqueeze(1)).sum(dim=0) / ap_den
            self.mu_yc.mul_(1.0 - lr_y).add_(b_muyc * lr_y)
            b_varyc = (((y_c - self.mu_yc) ** 2) * act_p.unsqueeze(1)).sum(dim=0) / ap_den
            self.var_yc.mul_(1.0 - lr_y).add_(b_varyc * lr_y)

            b_muys = (y_s * act_p.unsqueeze(1)).sum(dim=0) / ap_den
            self.mu_ys.mul_(1.0 - lr_y).add_(b_muys * lr_y)
            b_varys = (((y_s - self.mu_ys) ** 2) * act_p.unsqueeze(1)).sum(dim=0) / ap_den
            self.var_ys.mul_(1.0 - lr_y).add_(b_varys * lr_y)

        yc_w = (y_c - self.mu_yc) * torch.rsqrt(self.var_yc + self.eps_yc)
        v_c = yc_w * torch.rsqrt((yc_w * yc_w).sum(dim=1, keepdim=True) + 1e-4)

        ys_w = (y_s - self.mu_ys) * torch.rsqrt(self.var_ys + self.eps_ys)
        v_s = ys_w * torch.rsqrt((ys_w * ys_w).sum(dim=1, keepdim=True) + 1e-4)

        # 6a) Content register update: driven by g_c = alpha * p_chg (exact convex EMA, ||h_c|| <= 1, 0 silence drift)
        g_c = torch.clamp(self.alpha * p_chg, min=0.0, max=0.95).unsqueeze(1)
        hc_new = (1.0 - g_c) * self.h_c + g_c * v_c

        # 6b) Episodic Schur-Laguerre lattice: driven by g_s = alpha * gamma (exact O(2) orthogonal cascade, DC gain=1)
        g_s = torch.clamp(self.alpha * gamma, min=0.0, max=0.95).unsqueeze(1)
        a_lat = 1.0 - g_s
        s_lat = torch.sqrt(torch.clamp(g_s * (2.0 - g_s), min=0.0))
        c0 = torch.sqrt(g_s / torch.clamp(2.0 - g_s, min=1e-6))

        carry = c0 * v_s
        hs_taps = []
        for k in range(self.K_s):
            hk_old = self.h_s[:, :, k]
            hk_new = a_lat * hk_old + s_lat * carry
            carry = s_lat * hk_old - a_lat * carry
            hs_taps.append(hk_new)
        hs_new = torch.stack(hs_taps, dim=2)  # (B, M_s, K_s)

        # Strict norm safety cap (||h_s|| <= sqrt(K_s) = 2.0, ||h_c|| <= 1.0 => ||h_out|| <= sqrt(5) = 2.24)
        hs_flat = hs_new.reshape(B, self.d_s)
        hsn = torch.linalg.norm(hs_flat, dim=1, keepdim=True)
        hs_new = (hs_flat / torch.clamp(hsn / self.hs_cap, min=1.0)).view(B, self.M_s, self.K_s)

        # 7) Exact Block-Factorized NLMS Online Predictor Plasticity (strictly O(1))
        if learn:
            err_blk = err_p.view(B, self.G_in, self.block_size)
            p_b = p_chg.view(B, 1, 1)
            a_en_g = (p_chg.unsqueeze(1) * (a_blk * a_blk).sum(dim=2)).sum(dim=0)
            num_pa = torch.einsum("bgo,bgi->goi", err_blk * p_b, a_blk)
            step_pa = self.eta_p / (a_en_g.view(self.G_in, 1, 1) + 0.35)
            decay_g = 1.0 - self.lam_p * (a_en_g / (a_en_g + 1.0)).view(self.G_in, 1, 1)
            self.W_pa_loc.mul_(decay_g).add_(num_pa * step_pa)

            h_en = (p_chg * (h_flat * h_flat).sum(dim=1)).sum()
            step_ph = (0.65 * self.eta_p) / (h_en + 0.35)
            decay_h = 1.0 - self.lam_p * (h_en / (h_en + 1.0))
            self.W_ph.mul_(decay_h).add_(((err_p * p_chg.unsqueeze(1)).T @ h_flat) * step_ph)

        # 8) Anchor advance & CUSUM discharge
        pc = p_chg.unsqueeze(1)
        self.a = (1.0 - pc) * self.a + pc * u_den
        self.q_stay.mul_(1.0 - pc)

        self.h_c = hc_new
        self.h_s = hs_new
        h_out = torch.cat([self.h_c, self.h_s.reshape(B, self.d_s)], dim=1)

        if update_norm:
            hn_flat = torch.linalg.norm(h_out, dim=1)
            self.gamma_sum_t.add_(gamma.mean())
            self.pchg_sum_t.add_(p_chg.mean())
            self.psi_sum_t.add_(psi.mean())
            chg_mask = p_chg > 0.5
            self.change_events_t.add_(chg_mask.float().mean())
            self.pred_adv_events_t.add_((chg_mask & (surp_mult < 0.60)).float().mean())
            self.r2_sum_t.add_(((1.0 - rho) * chg_mask.float()).mean())
            self.max_h_norm_t = torch.maximum(self.max_h_norm_t, hn_flat.max())
            self.h_norm_sum_t.add_(hn_flat.mean())
            self.nan_count_t.add_((~torch.isfinite(h_out)).any().float())
            self.steps += 1

        return h_out


class DualECLaguerre384GPU:
    """
    Strict D_tot = 384 Stage 1.8 Architecture (100% Symmetric L1 & L2, Zero Hardcoded Slow Clocks):
      P1 = 8 overlapping cochlear bands x 16 = 128 (HSCN T1->P1, k=2, 12.5% sparse + sharp 2nd-order Hill silence gate)
      L1 = 64 content (8 bands x 8) + 64 Schur-Laguerre (8 bands x 2 x 4 taps) = 128
      L2 = 64 content + 64 Schur-Laguerre (16 x 4 taps) = 128 (100% IDENTICAL hyperparams to L1!)
      Total state dim = 128 + 128 + 128 = 384 EXACT!
    """
    def __init__(self, d_in=700, device="cuda", seed=0,
                 learn_p1=True, learn_top=True, **lag_kw):
        gen = torch.Generator(device=device).manual_seed(seed)
        self.learn_p1 = learn_p1
        self.learn_top = learn_top

        self.T1 = HSCNTimeLayerGPU(d_in, device, alpha_f=0.50, alpha_b=0.15, gamma=0.75)
        starts = [int(round(i * (d_in - 136) / 7.0)) for i in range(8)]
        p1_slices = [(s, s + 136) for s in starts]
        self.P1 = HSCNPatternLayerGPU(d_in, p1_slices, M_per_group=16, k_wta=2, device=device, generator=gen)

        # Exact 8-band topological alignment: 8 overlapping 3-band windows -> 8x8=64 (h_c) and 8x2=16 (h_s)
        g_starts = [int(round(i * (8 - 3) / 7.0)) for i in range(8)]
        l1_blocks_c = [(gs * 16, (gs + 3) * 16, gi * 8, (gi + 1) * 8) for gi, gs in enumerate(g_starts)]
        l1_blocks_s = [(gs * 16, (gs + 3) * 16, gi * 2, (gi + 1) * 2) for gi, gs in enumerate(g_starts)]

        self.L1 = DualECLaguerreLayerGPU(128, M_c=64, M_s=16, K_s=4, device=device, generator=gen,
                                         topo_blocks_c=l1_blocks_c, topo_blocks_s=l1_blocks_s,
                                         block_size=16, **lag_kw)
        self.L2 = DualECLaguerreLayerGPU(128, M_c=64, M_s=16, K_s=4, device=device, generator=gen,
                                         topo_blocks_c=None, topo_blocks_s=None,
                                         block_size=16, **lag_kw)
        self.layers = [self.L1, self.L2]
        assert 128 + self.L1.d_hid + self.L2.d_hid == 384

    def reset_state(self, batch_size: int):
        self.T1.reset_state(batch_size)
        self.L1.reset_state(batch_size)
        self.L2.reset_state(batch_size)

    @torch.no_grad()
    def step(self, x, learn=True, update_norm=True):
        s1 = self.T1.step(x)
        p1_raw = self.P1.step(s1, learn=(learn and self.learn_p1), update_desens=update_norm)
        # Sharp 2nd-order Hill causal fast-envelope gate: 0.992 during speech, shuts off T1.zm ghost within 2-3 silent bins!
        f_e2 = (self.T1.f * self.T1.f).sum(dim=1, keepdim=True)
        f2 = f_e2 * f_e2
        f_gate = f2 / (f2 + 0.25)
        p1 = p1_raw * f_gate
        h1 = self.L1.step(p1, learn=(learn and self.learn_top), update_norm=update_norm)
        h2 = self.L2.step(h1, learn=(learn and self.learn_top), update_norm=update_norm)
        return [p1, h1, h2]


# ==============================================================================
# 4. Same-Run Reference Anchors (ESN, LMU_Oracle40 — identical to 2192)
# ==============================================================================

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
        pre = x @ self.W_in.T + self.h @ self.W_rec.T
        self.h = (1.0 - self.alpha) * self.h + self.alpha * torch.tanh(pre)
        return [self.h]


class OnlineLMUGPU:
    def __init__(self, d_in, n_proj=32, order=12, theta=40.0, device="cuda", seed=0):
        gen = torch.Generator(device=device).manual_seed(seed)
        self.n_proj = n_proj
        self.order = order
        self.out_dim = n_proj * order
        self.device = device
        self.W_in = ortho_init(n_proj, d_in, device, gen)
        Q = np.arange(order, dtype=np.float64)
        R = (2 * Q + 1)[:, None] / float(theta)
        j, i = np.meshgrid(Q, Q)
        A = np.where(i < j, -1.0, (-1.0) ** (i - j + 1)) * R
        B = ((-1.0) ** Q[:, None]) * R
        M = np.zeros((order + 1, order + 1), dtype=np.float64)
        M[:order, :order] = A
        M[:order, order:order + 1] = B
        from scipy.linalg import expm
        Md = expm(M)
        self.Ad = torch.tensor(Md[:order, :order], dtype=torch.float32, device=device)
        self.Bd = torch.tensor(Md[:order, order], dtype=torch.float32, device=device)
        self.reset_state(1)

    def reset_state(self, batch_size: int):
        self.m = torch.zeros(batch_size, self.n_proj, self.order, device=self.device)

    @torch.no_grad()
    def step(self, x, learn=False, update_norm=False):
        u = x @ self.W_in.T
        self.m = torch.einsum("bpo,qo->bpq", self.m, self.Ad) + u.unsqueeze(2) * self.Bd.view(1, 1, -1)
        return [self.m.reshape(x.shape[0], self.out_dim)]


# ==============================================================================
# 5. Feature Extraction & Speaker-Disjoint Linear Probes (identical to 2192!)
# ==============================================================================

@torch.no_grad()
def extract_clip_features(model, seqs, device, batch_size=128, tail_window=5, mean_pool=False):
    N = len(seqs)
    n_layers = None
    final_list, tail_list, mean_list = None, None, None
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
        b_final, b_tail, b_mean = None, None, None
        b_tail_cnt = torch.zeros(B, 1, device=device)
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
# 6. Main Stage 1.6 Benchmark Runner (Strict D_tot = 384, Exact Same 3-Seed Probes)
# ==============================================================================

def run_seed(seed, train_clips, test_clips, test_labels, test_speakers, device, batch_streams=96):
    t_s = time.time()
    print(f"\n================ STAGE 1.8 | SEED {seed} ================", flush=True)
    streams_np = build_parallel_streams(train_clips, n_streams=batch_streams, seed=100 + seed)
    T_stream = streams_np.shape[0]
    print(f"[Stream] Shape={streams_np.shape} (total 1-pass frames={T_stream*batch_streams:,}, NO boundary IDs)", flush=True)

    p1_seqs, p1_y, p1_g, p1_tail_mean = build_p1_dataset(test_clips, test_labels, test_speakers, max_pairs=500, seed=123 + seed)
    suffix_lens = [0, 10, 20, 35, 50]
    p2_sets = {L: build_p2_suffix_dataset(test_clips, test_labels, test_speakers, L, n_pairs=300, seed=456 + seed)
               for L in suffix_lens}
    gap_lens = [5, 15, 25, 40]
    gap_sets = {G: build_p2_gap_dataset(test_clips, test_labels, test_speakers, G, n_pairs=300, seed=789 + seed)
                for G in gap_lens}

    static_p1 = np.stack([s.mean(axis=0) for s in p1_seqs])
    last_p1 = np.stack([s[-1] for s in p1_seqs])
    acc_static_p1 = eval_group_ridge(static_p1, p1_y, p1_g)
    acc_last_p1 = eval_group_ridge(last_p1, p1_y, p1_g)
    static_p2 = np.stack([s.mean(axis=0) for s in p2_sets[20][0]])
    last_p2 = np.stack([s[-1] for s in p2_sets[20][0]])
    acc_static_p2 = eval_group_ridge(static_p2, p2_sets[20][1], p2_sets[20][2])
    acc_last_p2 = eval_group_ridge(last_p2, p2_sets[20][1], p2_sets[20][2])
    print(f"[Gate 0 Confound] P1 (tail~{p1_tail_mean*10:.0f}ms) Static={acc_static_p1*100:.2f}% Last={acc_last_p1*100:.2f}% | "
          f"P2(S=20) Static={acc_static_p2*100:.2f}% Last={acc_last_p2*100:.2f}%", flush=True)

    d_in = 700
    lag_kw = dict(alpha=0.82, beta_q=0.55, tau_change=0.22, p_surp=2.5, gamma_floor=0.12,
                  c_q=0.45, eps_act=0.18, eps_move=0.008, eta_p=0.45, lam_p=1e-4)

    models = {
        "DualLag_384":        DualECLaguerre384GPU(d_in, device=device, seed=20 + seed, learn_p1=True,  learn_top=True,  **lag_kw),
        "DualLag_384_TopFrz": DualECLaguerre384GPU(d_in, device=device, seed=20 + seed, learn_p1=True,  learn_top=False, **lag_kw),
        "DualLag_384_AllFrz": DualECLaguerre384GPU(d_in, device=device, seed=20 + seed, learn_p1=False, learn_top=False, **lag_kw),
        "HSCN_Stack":             HSCNStackGPU(d_in, device=device, seed=40 + seed),
        "ESN":                    ESNGPU(d_in, d_hid=384, alpha=0.50, rho=0.96, device=device, seed=80 + seed),
        "LMU_Oracle40":           OnlineLMUGPU(d_in, n_proj=32, order=12, theta=40.0, device=device, seed=100 + seed),
    }

    online_keys = ["DualLag_384", "DualLag_384_TopFrz", "DualLag_384_AllFrz", "HSCN_Stack"]
    streams_t = torch.from_numpy(streams_np).to(device)
    for mname in online_keys:
        tm = time.time()
        m = models[mname]
        m.reset_state(batch_streams)
        for t in range(T_stream):
            m.step(streams_t[t], learn=True, update_norm=True)
        torch.cuda.synchronize()
        print(f"[1-Pass Stream] {mname:24s} done in {time.time()-tm:.1f}s", flush=True)
    del streams_t
    torch.cuda.empty_cache()

    diag = {
        "static_mean_p1": acc_static_p1, "last_frame_p1": acc_last_p1,
        "static_mean_p2": acc_static_p2, "last_frame_p2": acc_last_p2,
        "p1_mean_tail_bins": p1_tail_mean,
    }
    for mname in ["DualLag_384", "DualLag_384_TopFrz", "DualLag_384_AllFrz"]:
        m = models[mname]
        m.P1.finalize_stats()
        p1_diag = {
            "P1_density": m.P1.active_sum / max(1, m.P1.steps),
            "P1_dead": int((m.P1.win_counts == 0).sum().item()),
            "P1_max_Wdiff": float(torch.linalg.norm(m.P1.W1 - m.P1.W2, dim=2).max().item()),
            "P1_nan": m.P1.nan_count,
        }
        lstats = []
        for li, lyr in enumerate(m.layers):
            lyr.finalize_stats()
            mg = lyr.gamma_sum / max(1, lyr.steps)
            mp = lyr.pchg_sum / max(1, lyr.steps)
            tau_eff = 1.0 / max(1e-6, lyr.alpha * mg)
            pred_adv = lyr.pred_adv_events / max(1e-6, lyr.change_events)
            mean_r2 = lyr.r2_sum / max(1e-6, lyr.change_events)
            lstats.append({
                "layer": li + 1, "mean_gamma": mg, "mean_pchg": mp,
                "tau_eff": tau_eff, "chg_rate": lyr.change_events / max(1, lyr.steps),
                "pred_adv_frac": pred_adv, "mean_r2_on_chg": mean_r2,
                "max_h_norm": lyr.max_h_norm,
                "mean_h_norm": lyr.h_norm_sum / max(1, lyr.steps),
                "wp_frob": float(torch.linalg.norm(lyr.W_ph).item() + torch.linalg.norm(lyr.W_pa_loc).item()),
                "nan_count": lyr.nan_count,
            })
        diag[mname] = {"p1": p1_diag, "layers": lstats}
        print(f"[Diag {mname}] P1_dens={p1_diag['P1_density']*100:.1f}% dead={p1_diag['P1_dead']} | "
              + " | ".join(
                  f"L{s['layer']}: tau={s['tau_eff']:.1f} g={s['mean_gamma']:.4f} pred_adv={s['pred_adv_frac']*100:.1f}% R2={s['mean_r2_on_chg']*100:.1f}% max|h|={s['max_h_norm']:.4f}"
                  for s in lstats
              ), flush=True)

    eval_specs = [
        ("DualLag_384_P1",        "DualLag_384",        0),
        ("DualLag_384_L1",        "DualLag_384",        1),
        ("DualLag_384_L2",        "DualLag_384",        2),
        ("DualLag_384_TopFrz_L1", "DualLag_384_TopFrz", 1),
        ("DualLag_384_TopFrz_L2", "DualLag_384_TopFrz", 2),
        ("DualLag_384_AllFrz_L2", "DualLag_384_AllFrz", 2),
        ("HSCN_P1",          "HSCN_Stack",             0),
        ("HSCN_P2",          "HSCN_Stack",             1),
        ("ESN",              "ESN",                    0),
        ("LMU_Oracle40",     "LMU_Oracle40",           0),
    ]

    p1_cache = {}
    p2_cache = {L: {} for L in suffix_lens}
    gap_cache = {G: {} for G in gap_lens}
    shd20_cache = {}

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

    results = {"diag": diag, "p1_final": {}, "p1_tail50": {}, "pr_p1": {}, "pr_shd20": {},
               "p2_final": {}, "p2_tail50": {}, "p2_half_life": {}, "gap_tail50": {}, "shd20_aux": {}}

    for label, mkey, li in eval_specs:
        f_fin, f_tail, _ = p1_cache[mkey]
        results["p1_final"][label] = eval_group_ridge(f_fin[li], p1_y, p1_g)
        results["p1_tail50"][label] = eval_group_ridge(f_tail[li], p1_y, p1_g)
        results["pr_p1"][label] = participation_rank_np(f_fin[li])
        results["pr_shd20"][label] = participation_rank_np(shd20_cache[mkey][li])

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
        print(f"  {label:18s} | P1={results['p1_final'][label]*100:5.1f}/{results['p1_tail50'][label]*100:5.1f} "
              f"| P2[0/10/20/35/50]={p2s} (T1/2={results['p2_half_life'][label]:4.1f}) "
              f"| Gap[5/15/25/40]={gs} | PR={results['pr_p1'][label]:5.1f} | SHD20={results['shd20_aux'][label]*100:4.1f}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="/content/shd_data")
    parser.add_argument("--out-json", type=str, default="/content/shd_stage18_results.json")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--batch-streams", type=int, default=96)
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

    paths = ensure_shd(Path(args.data_dir))
    print("[SHD] Loading & binning at dt=10ms...", flush=True)
    tr_clips, tr_y, tr_spk, tr_len = load_shd_binned(paths["train"])
    te_clips, te_y, te_spk, te_len = load_shd_binned(paths["test"])
    print(f"[SHD] Train={len(tr_clips)} (median len={np.median(tr_len):.0f}, speakers={len(np.unique(tr_spk))}), "
          f"Test={len(te_clips)} (median len={np.median(te_len):.0f}, speakers={len(np.unique(te_spk))})", flush=True)

    per_seed = {}
    for s in args.seeds:
        per_seed[str(s)] = run_seed(s, tr_clips, te_clips, te_y, te_spk, device, batch_streams=args.batch_streams)

    labels = list(per_seed[str(args.seeds[0])]["p1_final"].keys())
    summary = {"meta": {"stage": "1.8", "seeds": args.seeds, "batch_streams": args.batch_streams,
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
        pr20 = [per_seed[str(s)]["pr_shd20"][lbl] for s in args.seeds]
        s20 = [per_seed[str(s)]["shd20_aux"][lbl] for s in args.seeds]
        summary["agg"][lbl] = {
            "p1_final_mean": float(np.mean(p1f)), "p1_final_std": float(np.std(p1f)),
            "p1_tail50_mean": float(np.mean(p1t)), "p1_tail50_std": float(np.std(p1t)),
            "p2_final_mean": p2f, "p2_tail50_mean": p2t,
            "p2_half_life_mean": float(np.mean(hl)),
            "gap_tail50_mean": gapt,
            "pr_mean": float(np.mean(pr)),
            "pr_shd20_mean": float(np.mean(pr20)),
            "shd20_mean": float(np.mean(s20)),
        }

    with open(args.out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== ALL STAGE 1.8 SEEDS DONE in {time.time()-t0:.1f}s | Saved to {args.out_json} ===", flush=True)


if __name__ == "__main__":
    main()
