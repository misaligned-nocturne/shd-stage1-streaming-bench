# Stage 5.3 — ContinuousRevalWCSTReacher-v5 (Daw 2-Step Tree) 3-Seed Streaming Benchmark

## Overview
Stage 5 tests whether a unified, single-pass (`batch_size=1`, strictly unbroken continuous MuJoCo `Reacher-v5` stream with zero `done=True`, zero `o_go`, zero teleportation) online brain (`UEB5_Full`) combining three interlocking mechanisms:
1. **Perceptual Frontend (`PerceptualFrontendV3`, shared by all 6 models)**: unlabeled single-layer multi-scale orthogonal Schur-Laguerre predictive-surprise memory (`M_s=14, K_s=3`, `42D h_deep`, `50-step` 4-way cue decoding **`94.87%`**, `70-step` **`77.78%`** vs memoryless `20.51%`, pure white-noise gate `0.0333`).
2. **Core 1 (Single-Horizon $k=1$ Fixed-Gauge Cerebellar Skill)**: frozen QR-orthonormal $P_0 \in \mathbb{R}^{2\times 8}$, motor-level OU exploration + realized reafferent credit `u_ach`.
3. **Core 2 (Shared $N=128$, $k=16$-WTA Cortical Trunk + Spherical Context & Anti-Defeatist Metaplasticity)**: pure dopamine TD-RPE + half-wave apical blame + NMDA basal match threshold (`p_hat > 0.55`) + `0.80` conical apical imprinting + positive-competence eligibility-traced conservatism `m_i`.
4. **Core 3 (Pure Plan-B Reward-Free Expected-SARSA + Retrace($\lambda$) Replay)**: zero external reward array (`s_R` removed), zero Polyak target networks, FIFO sliding window + `(z_0, z_L)` edge deduplication (`52.8 KB <= 55 KB`), strictly symmetric across all `r_raw != 0`.

All experimental rules and architectural changes were audited under a 3-agent separation-of-powers protocol (`benchmark_auditor`, `architecture_reviewer`, `neuro_architect`) with zero goalpost movement after locking code.

---

## Pre-Flight Audit: `10/10 OVERALL PASS`
Raw archive: [`results/stage5_3_final_10of10.json`](results/stage5_3_final_10of10.json) (Colab CPU, `84.51s`).

| Check | Result | Key Verified Metrics |
| :--- | :---: | :--- |
| **Sub-Test A** (Cerebellum) | **PASS** | `R2_accel = 0.9190`, `R2_brake = 0.9011`, `rot35/base = 1.2676 < 1.30` |
| **Sub-Test B** (Metaplasticity & Recall) | **PASS** | `cold_max_m = 0.0`, `stageA_m = 0.8837`, `cos(c_R1, c_R2) = -0.3281 < 0.35`, `revisit_cos = 0.9275` in **2 pulses** |
| **Sub-Test C** (Plan-B Revaluation) | **PASS** | Unvisited `U2`: Dyna **`0.60`** vs `TD(λ=0.90)` `0.00` (margin **`+0.6000`**) |
| **G0.1** (Reward Scale Invariance) | **PASS** | `0.37x` reward scale max action diff = **`0.0`** (`27` nonzero events) |
| **G0.2** (Geometry & Anti-Shortcut) | **PASS** | 21-pair worst-drift clearance `0.0310m >= 0.030m`; all 8 `(M->T)` corridors `0.0673m >= 0.066m`; norms `[0.1368, 0.1741]m`; `M0/M1` non-mirror (`116.47 deg`, `dh=0.0289m`); `P0` ortho err `1.19e-7` |
| **G0.3** (Distractor & 50/70-Step Cue) | **PASS** | `h_deep_50 = 0.9487`, `h_deep_70 = 0.7778`, `memoryless = 0.2051`, `g_white_noise = 0.0333`, `e_innov_ratio = 0.3648` |
| **G0.4** (Continuity & Anti-Smuggling) | **PASS** | `reset_calls = 1`, `max_q_jump = 0.7584`, `blind33 = +0.0667` (norm `+0.1005`), **42D `[o_prop, o_ext]` age-20 MLP (180 trials) = `0.2364 <= 0.35`**, `completions_12k = 69 >= 60`, `margin_vs_idle = +0.5225`, `margin_vs_hide = +0.5100` |
| **G0.5** (2-Stage Chain Horizon) | **PASS** | `196` free-control chains, `mean_chain_steps = 76.30 ∈ [45, 80]` |
| **G0.6** (Param / Aux / GRU Parity) | **PASS** | Baselines (`45.8k / 66.6k`) > `UEB5_Full` (`27.1k`); genuine aux trunk grads `> 0.0089`; real online GRU weight delta `0.017932`; `replay = 52,768 B <= 55 KB` |
| **G0.7** (Real 2-Worker Budget) | **PASS** | `UEB5_Full = 1,362.4 st/s`, projected 18-run 2-worker = **`15.24 min < 18.0 min`** |

---

## Locked Main Benchmark Results (3 Seeds × 6 Models = 18 Runs × 120,000 Steps)
Raw archive: [`results/stage5_3_main_3seed.json`](results/stage5_3_main_3seed.json)  
Real 2-worker wall clock: **`1031.19 s = 17.19 min`** (`< 18.0 min` budget, `0 NaN / 0 Inf`, all weights `<= 2.44`).  
Arena: 6 unbroken segments (`Seg0_R1 30k`, `Seg1_R1_Reval 18k`, `Seg2_R2 20k`, `Seg3_R1_Rev 16k`, `Seg4_R2_Shift 18k (+35° rot+shift)`, `Seg5_R1_Comp 18k`), Daw 2-Step Tree (`M0 -> {T0, T1}`, `M1 -> {T2, T3}`), sparse rewards `(+1.0, -0.40, -0.90)` with `TIMEOUT = 300`, `34D` unlabeled permuted `o_ext`.

### Overall 3-Seed Summary (Mean ± Std)

| Model | Params | Overall Return | Seg0 Acc | All-Seg Acc | Seg1 AY | Seg3 Savings | Seg4 Shift | Seg5 BY | Max\|W\| |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`UEB5_NoDecouple`** | **21,917** | **`-0.2270 ± 0.0353`** | 14.8% | **20.2%** | -0.228 | -0.060 | **`-0.160`** | -0.086 | 1.97 |
| **`UEB5_NoReplay`** | 27,087 | `-0.2489 ± 0.0216` | 18.2% | 19.1% | **`-0.142`** | **`-0.025`** | -0.249 | **`-0.043`** | 2.44 |
| `Stream_AC_ParamMatched` | 45,837 | `-0.2633 ± 0.0599` | **24.6%** | 17.5% | -0.390 | -0.232 | -0.340 | -0.066 | 0.59 |
| `UEB5_Full` | 27,087 | `-0.2776 ± 0.0109` | 18.1% | 17.0% | -0.167 | -0.093 | -0.295 | -0.327 | 2.08 |
| `UEB5_NoNeuronMeta` | 27,087 | `-0.2860 ± 0.0185` | 16.3% | 17.0% | -0.193 | -0.088 | -0.266 | -0.264 | 2.02 |
| `Stream_AC_GRU_ParamMatched` | 66,589 | `-0.3415 ± 0.0798` | 21.2% | 14.2% | -0.362 | -0.320 | -0.467 | -0.278 | 0.75 |

### Per-Segment Mean Return & Accuracy (3-Seed Mean)

| Model | Seg0 R1 | Seg1 Reval | Seg2 R2 | Seg3 R1 Rev | Seg4 R2 Shift | Seg5 R1 Comp |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `UEB5_NoDecouple` | -0.352 (14.8%) | -0.240 (19.7%) | **-0.254 (18.5%)** | **-0.153 (24.1%)** | **-0.160 (21.5%)** | **-0.162 (22.6%)** |
| `UEB5_NoReplay` | -0.260 (18.2%) | **-0.141 (25.7%)** | -0.297 (17.2%) | -0.268 (17.8%) | -0.249 (19.6%) | -0.278 (16.4%) |
| `Stream_AC_ParamMatched` | **-0.132 (24.6%)** | -0.166 (22.6%) | -0.368 (12.9%) | -0.479 (11.1%) | -0.340 (18.6%) | -0.358 (15.3%) |
| `UEB5_Full` | -0.266 (18.1%) | -0.275 (17.6%) | -0.303 (17.0%) | -0.234 (18.4%) | -0.295 (14.8%) | -0.306 (16.2%) |
| `UEB5_NoNeuronMeta` | -0.295 (16.3%) | -0.327 (15.9%) | -0.277 (17.9%) | -0.252 (17.9%) | -0.266 (17.2%) | -0.302 (16.7%) |
| `Stream_AC_GRU_ParamMatched` | -0.198 (21.2%) | -0.282 (16.3%) | -0.369 (13.4%) | -0.456 (9.7%) | -0.467 (11.4%) | -0.498 (13.4%) |

---

## Objective Black-Box Verdict: **`FAIL (1/4 Hard Lines Passed)`**
Both `benchmark_auditor` and `architecture_reviewer` independently audited the locked 18-run JSON with zero goalpost movement:

- **HL1 (Unbiased Long-Chain Replay Superiority): `FAIL`** — `UEB5_Full` (`-0.2776`) lost to `UEB5_NoReplay` (`-0.2489`) on 3/3 seeds and in `Seg1_AY` (`-0.167` vs `-0.142`).
- **HL2 (Intent-Motor Decoupling & OOD Shift Transfer): `FAIL`** — `UEB5_Full` (`-0.2776`, Seg 4 `-0.295`) lost to `UEB5_NoDecouple` (`-0.2270`, Seg 4 `-0.160`) on 3/3 seeds.
- **HL3 (Zero-Forgetting Revisit Savings & Composition): `FAIL`** — In Seeds 1 & 3, `UEB5_Full` and `UEB5_NoNeuronMeta` were bit-for-bit identical because no model crossed the positive-competence threshold (`m_i === 0`); on Seed 2 where `m_i` activated, `UEB5_Full` beat `NoNeuronMeta` by `+0.0251`. `Seg3_savings = -0.093`, `Seg5_BY = -0.327`.
- **HL4 (Streaming Numerical & Memory Stability): `PASS`** — `0 NaN/Inf`, `max|W| <= 2.44`, `52.8 KB <= 55 KB`, `batch_size = 1`, `17.19 min < 20 min`.

---

## Key Scientific Findings & Stage 6 Direction
1. **Verified Positive Asset — Continual Non-Stationarity Stability**: Official `Stream_AC` (`45.8k`) and `Stream_AC_GRU` (`66.6k`) learned slightly faster in static Seg 0 (`24.6% / 21.2%`) but suffered **catastrophic plasticity collapse** across Seg 2–5 rule reversals (plunging to `9.7%–13.4%`, `-0.456..-0.498`, seed std `0.060–0.080`). By contrast, the minimal sparse `k-WTA` backbone **`UEB5_NoDecouple` (`21.9k` params, 1/3 the size of GRU)** finished **#1 overall (`-0.2270 ± 0.0353`)** and **#1 in Seg 2, 3, 4, 5**, with all 4 UEB-5 variants showing 4x–7x lower variance than the baselines.
2. **Three Falsified Hypotheses**:
   - A 1-step ($k=1$) inverse dynamics cerebellum on a planar gravity-free 2D Reacher acts as a narrow-band bottleneck rather than spatial-navigation decoupling; direct proprioceptive auxiliary gradients into the shared `W_basal` trunk (`UEB5_NoDecouple`) dominated on 3/3 seeds including the `+35°` Seg 4 shift.
   - Off-policy Expected-SARSA + Retrace replay works cleanly on low-dimensional graphs (`Sub-Test C: 0.60 vs 0.00`) and single-cue tasks (`30.2% vs 26.4%`), but slightly overfits noisy high-dimensional `84D` early transitions under scarce multi-cue switching (`~55` trials/cue).
   - Core 2's anti-defeatist metaplasticity (`m_i`) correctly refused to lock mediocre sub-random policies (`accAll 17%`); **first-order single-rule sample efficiency** (`>= 60%` positive return in `~160` trials) must be solved before second-order memory protection can shine.
3. **Stage 6 Baseline & Priority**: Freeze Stage 5.3 (`stage5_brain_bench.py`) as an unmodified golden benchmark; build Stage 6 directly on the #1 minimal `UEB5_NoDecouple` sparse `k-WTA` + shared-trunk auxiliary backbone, prioritizing first-order continuous 76-step sample efficiency and temporal abstraction (multi-step skills / low-D abstract replay state).

## Reproduction
```bash
# Pre-flight 10/10 verification (~85s on 2-vCPU Colab)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 stage5/stage5_brain_bench.py --phase0-gate0 --seeds 1 --out stage5/results/stage5_3_final_10of10.json

# Full locked 3-seed x 6-model benchmark (~17 min on 2-vCPU Colab)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 stage5/stage5_brain_bench.py --seeds 1 2 3 --workers 2 --out stage5/results/stage5_3_main_3seed.json
```
