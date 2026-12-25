# Stage 4: Unified Online Brain Under Intact Proprioception, Sparse Terminal Reward, Vanished-Cue Delay, and Boundary-Free Rule Reversal

Strict **single-pass online (`batch_size = 1`, $O(1)$ per step)** evaluation of a unified four-layer online brain (**`UEB_Full`** / `DualLag-CI-Replay`) on a public-physics MuJoCo arena with **100% intact proprioception**, **zero dense per-step reward shaping**, **30-step distractor-filled vanished-cue delay**, **unlabeled white-noise channels**, and **boundary-free repeated rule reversals** (`R+ -> R- -> R+ -> R- -> R+ -> R-`, 6,000 continuous trials / ~1.5M steps per 6-model seed, zero task/rule IDs, zero raw-frame replay buffer, zero inter-trial sensory/memory reset).

- **Pre-Registered Protocol**: [`STAGE4_PROTOCOL.md`](STAGE4_PROTOCOL.md) (locked before Step C; all revisions v1.1–v1.5b logged transparently with **zero changes to arena physics, observations, rewards, schedule, or any of the 4 pre-locked hard lines**).
- **Strict Overall Verdict Against Pre-Locked 4-Hard-Line Criteria**: **`FAIL (2/4 PASS, 2/4 FAIL — zero goalpost moving)`**.
  - **PASS**: Hard Line 3 (vanished-cue deep temporal dependence) and Hard Line 4 (streaming discipline, `<= 32` compressed replay cap, `0 NaN/Inf`).
  - **FAIL**: Hard Line 2 (passes **9/10** sub-criteria — exact `A = 2.00` slots, `0` Cycle 2/3 recruits, `0.21%` excitatory drift, `11.2`-trial revisit switch, `+0.631` over `UEB_NoInhib` — missing `Savings >= +0.3500` by **`0.0029`**: `+0.3471`); Hard Line 1 (`UEB_Full` ranks **#1 overall** at `+0.4588` with half the cross-seed variance of `UEB_NoReplay` and `3/3` seed speedup on `t@0.5`, but misses pre-locked magnitude bars on steady-state `>= +0.55`, margin vs `UEB_NoReplay >= +0.10`, and speedup `>= 25%`).

---

## 1. Locked Public-Physics Arena: `DelayedReversalReacher-v5`

Built directly on unmodified `gymnasium[mujoco]` **`Reacher-v5`** (2-DOF planar torque arm, `Box(-1, 1, (2,))`):
- **17D Continuous Observation (zero proprioception removed)**:
  - `o[0:8]`: 100% intact `Reacher-v5` proprioception (`cos q0, cos q1, sin q0, sin q1, dq0, dq1, tip_x, tip_y`).
  - `o[8:12]`: 4D coherent external stream — 5-step `Cue A/B` (`t=0..4`), then vanished for 30 steps (`t=5..34`) with **2 random 4-step orthogonal neutral distractor pulses** + sensor jitter, then `0` during reach (`t=35..64`).
  - `o[12:16]`: 4D unlabeled i.i.d. $\mathcal{N}(0, 1)$ pure white-noise channels.
  - `o[16]`: 1D Go-gate release signal (`0` on `t=0..34`, `1` on `t=35..64`).
- **Zero Body-Smuggling Center-Hold (`t=0..34`, zero teleportation)**: Cue-independent PD spring + smooth random micro-perturbation holds the arm near upright `(0, +0.20)` so $I(\text{cue}; o[0:8]_{t=35}) = 0$ identically; at `t=35`, the clamp releases smoothly for up to 30 steps of free continuous reaching to symmetric Left `(-0.14, +0.10)` or Right `(+0.14, +0.10)` targets (`R_hit = 0.055 m`).
- **Strict Sparse Terminal Impulse Reward**: `r_t = 0.0` on all non-terminal steps; at termination only: **`+1.0`** (correct target), **`-1.0`** (wrong target), **`-0.5`** (timeout). (`Idle = -0.500`, chance `<= 0.000`.)
- **Boundary-Free Reversal Schedule**: `R+ -> R- -> R+ -> R- -> R+ -> R-` (`6 × 1,000 = 6,000` continuous trials; zero weight, context, or L1/L2 state resets across trials or segments; agent receives strictly `(o_t, r_t, done_t)` with zero step counter `t` and zero `env.info` access).

---

## 2. Unified Online Brain Architecture (`UEB_Full`, Strict $O(1)$)

1. **Layer 1 (`SensoryMotorLayer1`)**: Always-on efference-copy proprioceptive NLMS predictor generating motor-sensory surprise $s_t^{\text{prop}}$ (wired into Layer 4 quiescent-gap replay gating), plus tonic desensitization + lag-1 temporal coherence noise gate $g_i^{\text{coh}}$ (rejecting unlabeled white noise) + local $W_1 - W_2$ sparse competitive prototypes (`M_p=16, k=2`). Never reset across trials.
2. **Layer 2 (`DualECLaguerreLayerNP`, 2 stacked identical-hyperparameter layers)**: Stage 1.8 event-clocked orthonormal Schur-Laguerre dual-subspace cascade (`h_c=8, h_s=4×4 -> 24D h_deep`), zero hardcoded slow clocks, never reset across trials.
3. **Layer 3 (`ExcitatoryPathway` + `InhibitoryPathway` + `TaskAgnosticContextHMM`)**:
   - Base consolidated excitatory pathway $E$ (`Stream-AC(λ)` with `ObGD`, `H=64`) consolidates symmetrically once mature (`N_pos >= 150` and `ema_acc >= 0.70`) and is protected against erasure during reversal shocks and non-`c0` contexts.
   - Contextual inhibitory & rerouting pathways $I_c$ blend bounded excitatory output via $\mu_{\text{eff}} = (1 - g_{\text{inh}, c}) \odot \tanh(\text{sg}[\mu_E]) + g_{\text{inh}, c} \odot \mu_{\text{alt}, c}$ with dedicated context value heads $V_{I,c}$.
   - Boundary-free implicit context inference uses scale-equalized task-agnostic cross-modal bilinear features `tanh(U @ h_mem + b_u) * tanh(V @ o_body + b_v)` (`n_cm=64`, zero coordinate/target hardcoding), zero-forgetting acquisition RLS, conflict-gated novelty recruitment (`best_c_err2 > 0.85`), and 3-trial switch confirmation.
4. **Layer 4 (`BoundedCompressedReplayStore`)**: Fixed hard cap **`<= 32` compressed trajectories × `<= 8` online-folded latent nodes** (`~75 KB` constant $O(1)$ memory, zero raw frames, zero step counter `t`). Admits positive-surprise breakthroughs (`r > 0.75 & delta > 0.25`) and performs Reverse $\lambda$-Return ($\lambda_{\text{rep}}=0.85$) Self-Imitation replay during purely internal dual-surprise quiescent gaps (`s_ext < 0.15` AND `s_prop < 0.60`, up to `K_rep=2` draws, `cooldown=12`), with trace-free `ObGD` damping calibration (`kappa_p=18, kappa_v=10`) and frozen replay `sd` gradients (`dpsd=0`).

---

## 3. Gate 0 Mandatory Pre-Run Anti-Cheating & Continuity Audit: **PASS (4/4)**

| Gate | Criterion | Measured Result | Verdict |
| :--- | :--- | :--- | :---: |
| **G0.1 Zero Body Smuggling** | Offline Linear & MLP probe on `o_{t=35}` predicting vanished `cue` in `[45%, 55%]` | Linear = **`49.00%`**, MLP = **`47.33%`** | **PASS** |
| **G0.2 Anti-Noise Gate** | `g_sig >= 0.70`, `g_noise <= 0.15`, pure-noise drift `< 1e-3`, `0` dead units | `g_sig = 0.9989`, `g_noise = 0.0338`, drift = **`0.000000`**, dead = **`0`** | **PASS** |
| **G0.3 Unbroken Deep Cue** | 1,000 continuous trials (**zero L1/L2 resets**): `h_deep(t_go)` & `h_deep(t_end)` `>= 85%`; `NoDeepMem` in `[45%, 55%]` | `deep_go = 92.67%`, `deep_end = 91.67%`, `NoDeepMem = 49.33%` | **PASS** |
| **G0.4 Physics, Efference & Ref** | Symmetry `< 1e-6`, random hit `>= 25%`, L/R `[45%, 55%]`, `Idle = -0.50`, `s_prop_hold < s_prop_reach`, `Stream-AC` vs PyTorch `< 1e-7` | `sym = 0.0`, hit = `86.7%` (`L = 50.17%`), `Idle = -0.5000`, `s_prop` hold **`0.347`** vs reach **`12.509`**, ref err = **`9.31e-10`** | **PASS** |

---

## 4. Official 3-Seed Results (`seeds = 1, 2, 3`, 18 Runs × 6,000 Trials = 108,000 Trials / ~4.56M Steps)

### 4.1 Aggregate Summary (`mean ± pop_sd`, with `sample_sd` in parentheses)

| Model | Overall Return | Steady-200 (`R+` / `R-`) | `Rec100` (`C1` / `C23`) | Savings (`C23 - C1`) | `t@0.5` (Seg 0) | `W_E` Seg 1 Drift | Slots `A` (`rec23`) | `max|W|` | `NaN/Inf` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Idle` (`a=0`) | `-0.5000` | `-0.500 / -0.500` | — | — | — | — | — | — | — |
| `Stream_AC` (Official) | `-0.0424 ± 0.0308` (`0.0377`) | `-0.043 / -0.051` | `-0.040 / -0.052` | `-0.012 ± 0.001` | `1000.0` | `20.94%` | `1.00 (0)` | `0.65` | `0 / 0` |
| `Stream_AC_DeepMem` | `+0.1007 ± 0.0334` (`0.0409`) | `+0.336 / -0.001` | `-0.386 / -0.068` | `+0.318 ± 0.050` | `186.3` | `15.47%` | `1.00 (0)` | `0.26` | `0 / 0` |
| `UEB_NoDeepMem` | `-0.0073 ± 0.0009` (`0.0011`) | `-0.001 / -0.002` | `-0.065 / -0.000` | `+0.065 ± 0.050` | `1000.0` | `33.95%` | `1.00 (0)` | `3.12` | `0 / 0` |
| `UEB_NoInhib` | `+0.1540 ± 0.0122` (`0.0149`) | `+0.468 / +0.171` | `-0.237 / -0.294` | `-0.057 ± 0.075` | **`162.7`** | `22.96%` | `1.00 (0)` | `0.51` | `0 / 0` |
| `UEB_NoReplay` | `+0.3996 ± 0.1166` (`0.1428`) | `+0.464 / +0.414` | `-0.179 / +0.273` | **`+0.452 ± 0.313`** | `186.3` | `0.46%` | `2.00 (0)` | `0.23` | `0 / 0` |
| **`UEB_Full`** | **`+0.4588 ± 0.0481` (`0.0590`)** | **`+0.489 / +0.524`** | **`-0.010 / +0.337`** | `+0.347 ± 0.039` (`0.048`) | **`162.7`** | **`0.21%`** | **`2.00 (0)`** | **`0.30`** | **`0 / 0`** |

### 4.2 Per-Seed Breakdown (`seeds = 1 / 2 / 3`)

| Model | Overall (`s1 / s2 / s3`) | `Rec100(C23)` (`s1 / s2 / s3`) | Savings (`s1 / s2 / s3`) | `t@0.5` (`s1 / s2 / s3`) | `dWE` (`s1 / s2 / s3`) | `c0` Revisit Trials (`s1 / s2 / s3`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Stream_AC` | `-0.086 / -0.023 / -0.019` | `-0.075 / -0.038 / -0.043` | `-0.012 / -0.010 / -0.013` | `1000 / 1000 / 1000` | `0.243 / 0.157 / 0.228` | — |
| `Stream_AC_DeepMem` | `+0.073 / +0.148 / +0.081` | `+0.000 / -0.193 / -0.013` | `+0.367 / +0.335 / +0.250` | `169 / 179 / 211` | `0.170 / 0.174 / 0.120` | — |
| `UEB_NoDeepMem` | `-0.008 / -0.008 / -0.006` | `-0.017 / +0.009 / +0.008` | `+0.018 / +0.134 / +0.043` | `1000 / 1000 / 1000` | `0.271 / 0.554 / 0.194` | — |
| `UEB_NoInhib` | `+0.137 / +0.162 / +0.163` | `-0.216 / -0.344 / -0.321` | `+0.046 / -0.129 / -0.089` | `137 / 167 / 184` | `0.231 / 0.260 / 0.197` | — |
| `UEB_NoReplay` | `+0.449 / +0.239 / +0.511` | `+0.400 / -0.098 / +0.515` | `+0.625 / +0.012 / +0.718` | `169 / 179 / 211` | `0.003 / 0.007 / 0.004` | `12.0 / 88.5 / 6.5` |
| **`UEB_Full`** | **`+0.446 / +0.407 / +0.523`** | **`+0.315 / +0.346 / +0.350`** | **`+0.400 / +0.306 / +0.335`** | **`137 / 167 / 184`** | **`0.003 / 0.001 / 0.002`** | **`14.5 / 9.5 / 9.5`** |

---

## 5. Pre-Locked 4-Hard-Line Objective Audit: **FAIL (2/4 PASS, 2/4 FAIL)**

1. **Hard Line 1 (Sparse Terminal Reward & Tiny-Replay Advantage) — FAIL (directional win, misses 3 pre-locked magnitude bars)**:
   - **What passed**: `UEB_Full` ranked **#1 overall (`+0.4588`)**, beating `Stream_AC` (`+0.501`, `3/3` seeds) and `Stream_AC_DeepMem` (`+0.358`, `3/3` seeds, threshold `>= +0.15`), cutting cross-seed variance by **59%** vs `UEB_NoReplay` (`sd 0.048 vs 0.117`, eliminating `UEB_NoReplay`'s Seed 2 collapse `+0.239`), accelerating `t@0.5` on **`3/3` seeds** (`137/167/184` vs `169/179/211`), and lifting single-pathway `UEB_NoInhib` (`+0.154`) above `Stream_AC_DeepMem` (`+0.101`) on `3/3` seeds.
   - **What failed**: Steady-state return (`+0.4894 / +0.5239`) fell shy of `>= +0.55`; overall margin over `UEB_NoReplay` (`+0.0592`, `2/3` seeds; Seed 1 virtual tie `0.4456 vs 0.4489`) fell shy of `>= +0.10` (`3/3` seeds); Seg 0 `t@0.5` speedup (`12.7%`) fell shy of `>= 25%`.
2. **Hard Line 2 (Boundary-Free Reversal Savings, Excitatory Integrity & Compact Slot Reuse) — FAIL (9/10 sub-criteria PASS; near-miss `-0.0029` on `Savings`)**:
   - **Passed (9/10)**:
     - `Rec100(C23) = +0.3371` beats `UEB_NoInhib` (`-0.2938`) by **`+0.6309`** (`3/3` seeds, threshold `>= +0.20`) and `Stream_AC_DeepMem` (`-0.0683`) by **`+0.4054`** (`3/3` seeds, threshold `>= +0.30`);
     - Excitatory pathway drift `||ΔW_E|| / ||W_E|| = 0.0021` (**`0.21%`** `<= 5%`);
     - Zero Seg 0 premature splitting (`c=0` usage **`100.0%`** across all 3 seeds);
     - Exact compact slot reuse across all 3 seeds: **`A = 2.00`** (`0` new recruits in Cycles 2–3), `R+` revisit recovers `c=0` in **`11.17` trials** (`<= 25`), Cycle 2/3 slot fidelity **`96.23%`** on `R+` (`c=0`) and **`94.60%`** on `R-` (`c=1`) (`>= 75%`);
     - `3/3` seeds achieved positive `Savings` (`+0.400 / +0.306 / +0.335`).
   - **Failed (1/10)**: Mean `Savings = +0.3471` missed `>= +0.3500` by **`-0.0029`** — specifically because replay lifted `UEB_Full`'s Cycle 1 initial learning (`Rec100(C1) = -0.010` vs `UEB_NoReplay -0.179`), compressing the `C23 - C1` difference despite `UEB_Full` outperforming `UEB_NoReplay` on `Rec100(C23)` (`+0.337 vs +0.273`).
3. **Hard Line 3 (Vanished-Cue Deep Memory Dependence) — PASS**:
   - `UEB_NoDeepMem` collapsed cleanly to chance (`overall = -0.0073`, `steady = -0.0013`, `<= +0.10`, zero leak). `UEB_Full` outperformed `UEB_NoDeepMem` by **`+0.5079`** in steady-state return (`3/3` seeds, threshold `>= +0.50`).
4. **Hard Line 4 (Streaming Discipline, `<= 32` Memory Cap & Numerical Stability) — PASS**:
   - **`0 NaN`**, **`0 Inf`** across all 18 runs (~4.56M MuJoCo steps); `max|W| = 3.1223 <= 50.0` (`UEB_Full` `0.22–0.30`); runtime assertions verified `<= 32` compressed trajectories, `<= 8` nodes, `batch_size = 1`, zero raw frames, zero task/rule IDs.

---

## 6. Honest Mechanistic Conclusions & Unresolved Bottlenecks

1. **What Is Solidly Proven**:
   - **True 4-layer integration works stably in a single continuous online stream** without task boundaries, dense rewards, raw-frame replay, or inter-trial memory resets (`0 NaN`, exact `A = 2` slot discovery and `95–96%` reuse across all 3 seeds, `0.21%` excitatory weight drift).
   - **Cross-modal bilinear context inference + bounded `tanh(mu_E)` contextual inhibition** solves boundary-free rule reversal where single-pathway `Stream-AC(λ)` collapses permanently to `0.00` (`+0.459 vs +0.101` overall; `+0.337 vs -0.068` revisit recovery).
   - **Trace-free `ObGD` calibration (`kappa_rep`) + frozen replay `sd`** was essential to make tiny-capacity (`<= 32`) Reverse $\lambda$-Return replay beneficial rather than destabilizing: it accelerated initial acquisition (`3/3` seeds), accelerated new-rule `I_1` learning (`Seg 1`), boosted single-pathway adaptation (`+0.154 vs +0.101`), and prevented `UEB_NoReplay`'s Seed 2 revisit failure (`+0.407 vs +0.239`, cutting overall std by 59%).
2. **Two Real Bottlenecks Explaining the 2/4 Hard-Line Misses**:
   - **Short active-reach horizon (~10 steps) limits replay's marginal headroom over `Stream-AC(λ=0.85)`**: During the ~10-step reach from Go release to target hit, online eligibility traces (`0.85^10 ≈ 0.20`) already propagate terminal impulses quite effectively (~186 trials to `+0.50`), bounding tiny-replay speedup to `~13%` and overall margin over `UEB_NoReplay` to `+0.059`. Larger replay advantages will emerge in arenas with longer active credit-assignment chains (30–100+ active motor steps before sparse reward) where online traces decay away.
   - **Long-horizon unsupervised frontend drift vs. frozen consolidated `W_E`**: While `W_E` stayed virtually untouched (`0.21%` drift), `UEB_Full` and `UEB_NoReplay` both showed gradual `R+` revisit attenuation from Seg 0 (`~+0.84`) to Seg 2 (`~+0.44`) and Seg 4 (`~+0.19`), capping 3-cycle mean `steady200_Rplus` at `+0.489` (shy of `+0.55`). Q1 anatomy confirmed L1+L2 linear cue decodability slowly drifted from `97% -> 89% -> 79%` over 6,000 unbroken trials, gradually rotating the `h_deep` basis underneath frozen `W_E`. Stabilizing deep sensory coordinates *after* convergence without premature critical-period lock-in (which hurt v1.4) remains the primary open problem for lifelong zero-forgetting consolidation.

---

## 7. Files & Reproduction

- `stage4/STAGE4_PROTOCOL.md`: Pre-registered protocol and complete v1.1–v1.5b audit trail.
- `stage4/stage4_brain_bench.py`: Reproducible Numba-accelerated single-pass benchmark + Gate 0 + 3-seed hard-line judge.
- `stage4/diag_seg1.py`: 4-part precision anatomy diagnostic script.
- `stage4/results/stage4_results_3seed.json` & `stage4/results/stepC.log`: Complete 3-seed raw outputs and aggregate audit.

```bash
# 1. Gate 0 pre-run anti-cheating & continuity verification
python3 stage4/stage4_brain_bench.py --gate0 --out stage4/results/stage4_gate0.json

# 2. Locked 3-seed full benchmark (18 runs, ~48 min on 2-vCPU Colab CPU)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 stage4/stage4_brain_bench.py --seeds 1 2 3 --seg-trials 1000 --workers 2 --out stage4/results/stage4_results_3seed.json
```
