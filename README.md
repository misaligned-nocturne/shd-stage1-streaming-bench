# SHD Stage 1 Streaming Temporal-Order Benchmark: C-DGSN vs HSCN

Head-to-head, 1-pass unlabeled streaming evaluation on the public **Spiking Heidelberg Digits (SHD)** dataset (`shd_train.h5`: 8,156 clips / 10 speakers; `shd_test.h5`: 2,264 clips / 12 speakers, binned at 10 ms), comparing two streaming architectures under strict constraints:

- **1-pass unlabeled streaming** with **O(1) time & memory per step** (no offline multi-epoch loops, no global BPTT).
- **No boundary IDs, no future lookahead, no hand-coded slower clock constants in deeper layers**.
- **Matched state capacity** (`D_tot = 384`) across all models and baselines, evaluated on **confound-free same-tail order probes** (verified `Static-Mean = 50.00%`, `Last-Frame = 50.00%`).

## Architectures Evaluated

1. **C-DGSN** (*Coherent-Innovation Dual-Hypothesis Surprise-Gated Non-Abelian Network*): Identical hyperparameters across L1/L2/L3; dual-hypothesis (`stay` vs `predict`) surprise gating + pairwise Givens non-Abelian state rotation + online local Oja/delta updates.
2. **HSCN** (*Hierarchical State-Change Network*): Strictly equal time constants (`tau_1 = tau_2`, `gamma = 0.75`) across `X -> T1 -> P1 -> T2 -> P2` with topological cochlear frequency bands, `W1 - W2` contrast prototypes, sparse `k-WTA`, and receiver frequency desensitization.
3. **Matched Baselines (`D_tot = 384`)**: `C-DGSN-1L-Wide`, `C-DGSN-3L-Frozen`, `HSCN-P1-Wide`, `HSCN-Rand-Stack`, `LPF-Fast`, `LPF-MultiScale`, `ESN (rho=0.96)`, `Online LMU-Fast (theta=10)`, and fixed-window reference ceiling `Online LMU-Oracle (theta=40)`.

## Reproduction

Run on a single NVIDIA T4 GPU (~20 min for 3 seeds):

```bash
pip install torch h5py numpy scikit-learn
python3 shd_stage1_bench.py --data-dir ./shd_data --seeds 1,2,3 --batch-streams 96 --out ./results/shd_stage1_results.json
```

The script automatically downloads `shd_train.h5.gz` and `shd_test.h5.gz` from the official Zenodo/CompNeuro SHD mirror if absent.

## 3-Seed Hard Numbers (NVIDIA Tesla T4, 1238.8s total)

### Gate 0 Confound Verification (All 3 Seeds)
- **P1** (real SHD `A||B||C` vs `B||A||C`, identical static spectrum + identical 40% tail `~286 ms`): `Static-Mean = 50.00%`, `Last-Frame = 50.00%`, `LPF_Fast = 50.00%`, `LMU_Fast10 = 50.05%`.
- **P2** (canonical disjoint digit-group pairs `{0,1,2,10,11,12}` vs `{6,7,8,16,17,18}`, identical static spectrum + identical controlled suffix `S in {0,10,20,35,50}` bins): `Static-Mean = 50.00%`, `Last-Frame = 50.00%`.

### Main Results Table (3-Seed Mean ± Std)

| Model / Layer | P1 Final (%) | P1 Tail-50ms (%) | P2 Tail-50ms `[0/10/20/35/50]` (%) | P2 `T_1/2` (bins) | Gap `[50/150/250/400ms]` (%) | PR (P1) | SHD-20 Aux (%) |
|---|---:|---:|---|---:|---|---:|---:|
| **CDGSN_3L_L1** | 64.37 ± 1.17 | 64.23 ± 1.17 | 61.2 / 54.4 / 49.5 / 49.8 / 50.0 | 8.8 | 57.1 / 57.8 / 54.3 / 55.7 | 5.2 | 21.2 |
| **CDGSN_3L_L2** | 72.57 ± 0.95 | 72.45 ± 0.82 | 59.0 / 54.5 / 50.9 / 54.2 / 51.4 | 10.7 | 57.0 / 54.8 / 55.3 / 54.3 | 5.0 | 22.2 |
| **CDGSN_3L_L3** | **72.83 ± 1.36** | **72.81 ± 0.34** | 55.2 / 53.9 / 56.0 / 54.0 / 52.9 | 13.3 | 53.3 / 52.7 / 52.8 / 54.8 | **5.0** | 20.0 |
| CDGSN_2L_L2 | 72.13 ± 1.70 | 72.33 ± 1.79 | 59.1 / 52.4 / 51.8 / 52.1 / 49.9 | 6.9 | 54.3 / 53.4 / 52.6 / 54.4 | 5.4 | 24.1 |
| CDGSN_1L_Wide | 63.52 ± 2.13 | 63.60 ± 1.92 | 57.2 / 51.6 / 50.2 / 50.2 / 50.0 | 8.7 | 54.8 / 54.8 / 54.8 / 55.8 | 7.6 | 22.3 |
| CDGSN_3L_Frozen_L3 | 60.03 ± 1.58 | 60.37 ± 1.56 | 60.5 / 55.4 / 51.5 / 54.0 / 50.9 | 10.2 | 54.5 / 53.5 / 52.2 / 56.4 | 9.9 | 23.4 |
| **HSCN_P1** | 60.21 ± 2.96 | 59.63 ± 0.16 | 67.3 / 54.7 / 54.2 / 50.0 / 49.8 | 7.0 | 55.2 / 62.0 / 59.0 / 54.0 | 3.9 | 32.4 |
| **HSCN_P2** | 62.44 ± 2.87 | 66.86 ± 2.41 | **70.9 / 68.3 / 61.6** / 54.7 / 50.3 | **22.3** | 62.4 / **70.9** / 59.0 / 60.8 | 2.7 | **37.0** |
| HSCN_P1_Wide | 59.54 ± 0.25 | 59.16 ± 1.77 | 65.3 / 54.4 / 51.6 / 50.3 / 49.8 | 7.4 | 55.3 / 59.7 / 58.4 / 53.5 | 3.8 | 30.7 |
| HSCN_Rand_P1 | 60.97 ± 0.84 | 61.39 ± 1.67 | 61.8 / 52.3 / 53.8 / 50.3 / 49.8 | 6.9 | 54.3 / 59.8 / 58.1 / 50.7 | 71.4 | 27.3 |
| HSCN_Rand_P2 | 57.70 ± 1.00 | 61.61 ± 0.52 | 64.0 / 58.7 / 54.8 / 51.6 / 50.5 | 14.1 | 56.9 / 59.5 / 57.9 / 55.3 | 100.4 | 23.8 |
| LPF_Fast | 50.00 ± 0.00 | 50.00 ± 0.00 | 61.8 / 49.8 / 50.0 / 50.0 / 50.0 | 4.9 | 50.2 / 50.0 / 50.0 / 50.0 | 203.1 | 23.5 |
| LPF_Multi | 56.28 ± 0.93 | 57.48 ± 1.00 | 64.1 / 62.4 / 57.8 / 51.8 / 51.4 | 20.8 | 59.9 / 64.1 / 62.7 / 59.2 | 9.4 | 25.9 |
| ESN (`rho=0.96`) | 60.03 ± 3.19 | 62.17 ± 2.73 | 65.9 / 65.6 / 63.7 / 54.2 / 51.3 | 30.6 | 63.5 / 64.4 / 64.8 / 59.7 | 9.4 | 30.3 |
| LMU_Fast10 | 50.02 ± 0.02 | 50.05 ± 0.04 | 61.3 / 56.8 / 50.7 / 50.0 / 50.0 | 12.8 | 57.1 / 50.2 / 50.0 / 50.0 | 153.7 | 15.4 |
| LMU_Oracle40 (ref) | 66.94 ± 0.50 | 68.29 ± 1.01 | 65.6 / 68.5 / 68.9 / 63.4 / 52.0 | 41.8 | 63.0 / 70.4 / 65.5 / 65.1 | 11.6 | 25.6 |

### Objective Audit Against Pre-Locked Falsification Criteria

1. **C-DGSN — Partial Falsification (F2 & F4 triggered despite #1 P1 and 13.9× emergent dilation)**:
   - **Surprise gate did NOT jam open on real 700-ch sparse SHD**: `tau_eff` dilated cleanly from `17.2 -> 84.4 -> 238.5` bins (`13.86×`, `pred_adv`: `5.5% -> 45.2% -> 57.4%`), vs `Frozen` `3.20×` (`4.91×` learned/frozen L3 ratio), zero NaN, `max ||h|| = 1.0000`.
   - **P1 overall #1 (`72.81%`)**: Beats `L1` (`+8.58 pp`), `1L-Wide` (`+9.20 pp`), `Frozen-L3` (`+12.44 pp`), `ESN` (`+10.64 pp`), `LPF-Multi` (`+15.33 pp`), `HSCN_P2` (`+5.95 pp`), and even fixed-window `LMU_Oracle40` (`+4.52 pp`).
   - **FAIL F4 (Participation Rank collapse)**: `PR = 4.96 ± 0.20 / 128` (`3.9% < 10%` floor). Global dense Oja projection on sparse 700-ch SHD collapses into ~5 global cochlear energy modes (`SHD-20 = 20.0%`).
   - **FAIL F2 (P2 synthetic long-suffix order)**: At `S=35`, `CDGSN_3L_L3` (`54.0%`) ties `Frozen_L3` (`54.0%`, `+0.00 ± 2.69 pp < +3.0 pp`). Because P2 compares two equally synthetic splices (`A||B||C` vs `B||A||C`), washing out fine frequency-band identity destroys P2 discriminability, whereas on P1 the surprise gate strongly detects natural vs broken speech-envelope transitions.

2. **HSCN — Core Stage-1 Hypothesis Validated on Gap-150ms & `T_1/2`, with 3 Explicit Limitations**:
   - **Health**: `P1_density = 11.6%`, `P2_density = 12.5%`, `0` dead units, `0` NaN, `max ||W1-W2|| < 1.0`. (Caveat: unlearned `HSCN_Rand_P2` drops `-3.59 pp` vs `Rand_P1` on SHD-20, slightly beyond the `-3.0 pp` Gate-0 random-stack alert, whereas learned `HSCN_P2` gains `+4.68 pp` to `37.0%`, #1 overall).
   - **PASS `T_1/2` (`3.21×` vs P1, `3.00×` vs `P1_Wide`, threshold `>= 1.8×`)**: `HSCN_P2 = 22.3` bins vs `HSCN_P1 = 7.0` and `HSCN_P1_Wide = 7.4` under strictly equal `tau_1 = tau_2`.
   - **PASS Gap 150ms (`70.91%`, threshold `>= 65%` and `>= +5 pp`)**: Beats `P1` (`+8.91 pp`), `P1_Wide` (`+11.18 pp`), `LPF_Multi` (`+6.80 pp`), `Rand_P2` (`+11.38 pp`), and matches `LMU_Oracle40` (`70.42%`).
   - **Limitations**: On active-speech suffix P2 at `S=20` (200 ms), `HSCN_P2` (`61.58%`) beats `P1_Wide` by `+10.00 pp` and `Rand_P2` by `+6.78 pp`, but falls short of the `65%` absolute line and `+5 pp` over `LPF_Multi` (`+3.78 pp`); by `S=35..50` (350–500 ms continuous speech interference), fixed `gamma=0.75` decays to `54.7% / 50.3%` without predictive gating.

3. **Architectural Synthesis**:
   - HSCN's **topological frequency bands + sparse `W1-W2` prototypes** preserve acoustic band identity (`SHD-20 = 37.0%`, `Gap-150ms = 70.9%`), while C-DGSN's **dual-hypothesis surprise gating + non-Abelian evolution** produces `13.9×` emergent timescale dilation and #1 natural-speech P1 (`72.8%`). Replacing C-DGSN's collapsing global Oja frontend with HSCN's topological sparse frontend is the direct next step.

## Files
- `shd_stage1_bench.py`: Zero-sync GPU-vectorized PyTorch benchmark script (exact run code).
- `results/shd_stage1_results.json`: Full 3-seed per-seed and aggregated metrics + internal dynamics.

---

## Stage 1.5 Fusion Benchmark: Topo-DGSN (HSCN P1 Frontend + Rank-Preserving C-DGSN)

Tests whether fusing **HSCN's topological sparse `W1-W2` frontend (`T1 -> P1`)** with **rank-preserving, silence-safe C-DGSN layers (`L1 -> L2`, 100% identical hyperparameters across L1/L2)** simultaneously resolves Stage 1's two bottlenecks on the **exact same verbatim SHD loader, probes (`P1`, `P2`, `Gap`, `SHD-20`), and 3 seeds (`1, 2, 3`)**.

### Reproduction (NVIDIA Tesla T4, 1387.7s total)

```bash
python3 shd_stage15_bench.py --data-dir ./shd_data --seeds 1 2 3 --batch-streams 96 --out-json ./results/shd_stage15_results.json
```

### Stage 1.5 Main Results Table (3-Seed Mean ± Std, Exact Same Probes as Stage 1)

| Model / Layer | P1 Final (%) | P1 Tail-50ms (%) | P2 Tail-50ms `[0/10/20/35/50]` (%) | P2 `T_1/2` (bins) | Gap `[50/150/250/400ms]` (%) | PR (P1) | SHD-20 Aux (%) |
|---|---:|---:|---|---:|---|---:|---:|
| TopoDGSN_P1 (224d) | 58.37 ± 0.44 | 58.74 ± 2.05 | 68.1 / 55.0 / 53.0 / 50.4 / 50.1 | 7.0 | 56.3 / 59.4 / 59.5 / 54.7 | 4.1 | 31.3 |
| TopoDGSN_L1 (160d) | 82.73 ± 0.44 | 83.02 ± 0.42 | 69.3 / 64.2 / 59.7 / 56.2 / 55.5 | 20.9 | 64.0 / 62.1 / 58.8 / 55.4 | 28.4 | 40.1 |
| **TopoDGSN_L2 (160d)** | 81.54 ± 1.26 | **82.34 ± 1.38** | 68.2 / 68.0 / 62.1 / **57.1 / 54.0** | **28.9** | 64.7 / 63.8 / 61.4 / 57.2 | **28.3** | **38.4** |
| TopoDGSN_TopFrozen_L2 | 81.62 ± 0.28 | 82.42 ± 1.21 | 67.5 / 67.2 / 62.5 / 55.8 / 53.2 | 28.7 | 62.6 / 62.6 / 62.4 / 58.2 | 28.2 | 41.9 |
| TopoDGSN_AllFrozen_L2 | 59.77 ± 1.67 | 61.91 ± 2.59 | 66.8 / 57.2 / 56.1 / 51.1 / 49.6 | 11.3 | 56.5 / 53.5 / 55.7 / 55.2 | 81.3 | 22.6 |
| **TopoDGSN_384_L2 (112d, D_tot=384)** | **84.77 ± 2.00** | **85.08 ± 1.98** | 70.0 / 70.0 / 62.3 / 55.7 / **54.5** | 23.5 | 67.3 / 63.2 / 62.1 / 58.5 | **21.5** | **38.3** |
| TopoDGSN_384_TopFrz_L2 | 82.49 ± 1.83 | 83.27 ± 0.70 | 69.5 / 70.9 / 61.0 / 54.6 / 52.4 | 22.2 | 66.2 / 65.2 / 63.1 / 58.9 | 20.7 | 44.9 |
| HSCN_P2 (same-run) | 62.87 ± 2.64 | 70.37 ± 2.36 | 71.4 / 69.6 / 59.9 / 53.1 / 51.0 | 19.5 | 64.9 / **69.0** / 60.8 / 60.6 | 2.7 | 38.7 |
| ESN (`rho=0.96`, same-run) | 63.03 ± 2.06 | 62.22 ± 2.75 | 62.8 / 67.8 / 62.7 / 53.9 / 51.2 | 30.2 | 66.0 / 66.5 / 65.5 / 62.2 | 8.9 | 29.9 |
| LMU_Oracle40 (same-run ref) | 64.40 ± 1.31 | 66.53 ± 1.48 | 67.1 / 63.7 / **72.5 / 63.5** / 50.8 | 31.1 | 64.8 / 69.7 / 64.4 / 56.9 | 19.7 | 23.7 |

### Stage 1.5 Objective Verdict Against Pre-Locked Criteria: **PARTIAL PASS (4 Passed, 3 Failed)**

- **PASSED**:
  1. **Participation Rank (`>= 15% d`)**: `TopoDGSN_L2` = `28.3 / 160` (`17.7%`), `TopoDGSN_384_L2` = `21.5 / 112` (`19.2%`) — F4 rank collapse completely resolved.
  2. **Phoneme Discrimination (`SHD-20 >= 35%`)**: `TopoDGSN_L2` = `38.4%`, `TopoDGSN_384_L2` = `38.3%` (up `+18.4 pp` over pure C-DGSN, matching HSCN_P2 `38.7%`).
  3. **Natural-Speech Order (`P1 >= 72.8%`)**: `TopoDGSN_L2` = `82.3%`, `TopoDGSN_384_L2` = `85.1%` (`+9.5 to +12.3 pp` above Stage 1 record, `+15.8 to +18.6 pp` above `LMU_Oracle40`).
  4. **Long-Suffix Order (`P2 S=35..50`)**: `TopoDGSN_L2` beats `HSCN_P2` (`+4.0 pp` at `S=35`), `ESN` (`+3.2 pp` at `S=35`), `TopoDGSN_AllFrozen` (`+6.04 pp` at `S=35`), and beats `LMU_Oracle40` at `S=50` (`54.0%` vs `50.8%`, `+3.3 pp`).
- **FAILED (Root-Cause Diagnosed)**:
  1. **Top-layer predictor plasticity isolation (`TopoDGSN_L2 - TopFrozen_L2 >= +3.0 pp` at `S=35`)**: Only `+1.38 ± 1.74 pp` (`+1.18 pp` for `384`). Root cause: in high-rank 160d whitened space (`PR=28.3` vs Stage 1's `PR=5.0`), a global 1-pass linear delta predictor fails to cut Euclidean norm below threshold (`pred_adv` dropped from `45-58%` to `4.7%`, dilation `1.34x`).
  2. **Mid/Long Active-Speech Suffix (`P2 S=20..35`)**: `TopoDGSN_L2` (`62.1% / 57.1%`) ties/loses to `ESN` at `S=20` (`62.7%`) and still trails `LMU_Oracle40` (`72.5% / 63.5%`) because weak predictive suppression (`4.7%`) cannot lock out active speech `C`.
  3. **Silence Gap (`Gap-150ms >= 70.9%`)**: `TopoDGSN_L2` = `63.8%` (below same-run `HSCN_P2` `69.0%`). Root cause: when the unpredictable 8-bin `tail` arrives after silence, full-open surprise gating applies multiplicative rotation `R(v_tail)` right before final readout, rotating the `A||B` linear boundary across random tails.
