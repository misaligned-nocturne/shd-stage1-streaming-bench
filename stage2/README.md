# Stage 2: Boundary-Free Real Physical Reoccurring Streams (`DeepBlockCBBCRP`)

Strict **Prequential (Test-Then-Train)** evaluation on three locked, unmodified external real-world concept-drift streams from `river` (`0.27.0`), with **zero task boundaries**, **zero replay buffers**, **zero sample shuffling/deletion**, and **strictly causal online normalization** (`signed_log1p -> Welford z-score from 0..t-1 -> 4*tanh(z/4)`, verified prefix-invariant to `<1e-6`).

## Architecture: `DeepBlockCBBCRP`

Pure-neural, strictly online $O(1)$ per-step specialist network designed for direct composition with Stage 1 (`DualLag_384`) in Stage 3 robotics:

- **Per-Specialist Trainable 2-Layer Residual Bottleneck (`B_pl=2 × 64 = 128`, `R=32`)**: Each specialist slot $k$ owns private `(W1[k], W2a[k], W2b[k])` trained with calm online AdamW (`lr_wm=1.0e-3`, consolidated slots decay as `4e-4 / sqrt(1 + N_k / 400)` with zero forgetting while inactive).
- **Drift-Free Multi-Scale Geometric Anchor (`B_anc=6 × 64 = 384`)**: Pointwise static multi-scale SiLU + multi-scale harmonic (`0.35, 0.75, 1.40`) + input skip basis, shared across slots so newly recruited specialists inherit immediate multi-scale geometry.
- **Per-Specialist 2nd-Order Block-Diagonal Laplace-Kalman Readout (`B=8 × 64 = 512`)**: Bounded Ornstein-Uhlenbeck forgetting (`gamma_wm=0.035` + norepinephrine surprise boost `gamma_ne=0.06`) in Working Memory (`k=0`), and **zero forgetting (`gamma=0`)** in consolidated slots (`k=1..96`).
- **SafeBayes Sticky-HMM Implicit Context Routing (`K=96`, `tau=0.85`, `eps=0.01 + NE`)**: Smooth posterior inference + novelty-gated specialist recruitment + anchor-aligned WM pullback (`sync_pull=0.08`) during stable dominance.
- **Exact Ablation (`DeepBlockCBBCRP_Ablated`)**: Identical `K=0` working-memory network with consolidation & context routing disabled.

## Official 3-Seed Prequential Results (`seeds = 1, 2, 3`, 45 runs)

| Stream (`N, D, C`) | `ARF` (River) | `Fast_MLP` (2L Res, `1.5e-2`) | `Slow_MLP` (2L Res, `3e-4`) | `DeepBlockCBBCRP_Ablated` (`K=0`) | **`DeepBlockCBBCRP_Full` (`K=96`)** |
|---|---:|---:|---:|---:|---:|
| **`INSECTS_inc_reocc`** (`79,986, 33, 6`) | `77.56 ± 0.16%` | `77.23 ± 0.08%` | `80.96 ± 0.02%` | `80.00 ± 0.02%` | **`81.89 ± 0.04%`** |
| **`INSECTS_abrupt`** (`52,848, 33, 6`) | `74.27 ± 0.19%` | `73.42 ± 0.05%` | `77.82 ± 0.04%` | `76.48 ± 0.02%` | **`78.58 ± 0.09%`** |
| **`Elec2`** (`45,312, 8, 2`) | `88.06 ± 0.20%` | `87.33 ± 0.23%` | `84.50 ± 0.04%` | `91.35 ± 0.04%` | **`93.02 ± 0.06%`** |

### Pairwise Gains (`DeepBlockCBBCRP_Full - Baseline`, 3-Seed Mean, Win Count)

| Stream | vs `ARF` | vs `Fast_MLP` | vs `Slow_MLP` (2L Res) | vs `Ablated` (`K=0`) |
|---|---:|---:|---:|---:|
| `INSECTS_inc_reocc` | **`+4.32 pp`** (3/3) | **`+4.66 pp`** (3/3) | **`+0.93 pp`** (3/3) | **`+1.88 pp`** (3/3) |
| `INSECTS_abrupt` | **`+4.32 pp`** (3/3) | **`+5.16 pp`** (3/3) | **`+0.76 pp`** (3/3) | **`+2.10 pp`** (3/3) |
| `Elec2` | **`+4.96 pp`** (3/3) | **`+5.69 pp`** (3/3) | **`+8.52 pp`** (3/3) | **`+1.67 pp`** (3/3) |

`DeepBlockCBBCRP_Full` wins **12/12 pairwise comparisons (36/36 individual seed-stream runs)**.

## Revisit Recovery & Anti-Forgetting (`INSECTS_inc_reocc`, 3-Seed Mean)

| Model | Cycle 1 Acc | Cycle 2 Acc | Cycle 3 Acc | `err1500` (C1 / C2 / C3) | Initial `seg 0–1` | Cold Revisit `seg 7–8` | Cold Gain (`seg78 - seg01`) | `win1000` Mean (Min) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ARF` | `75.16%` | `82.19%` | `75.33%` | `392.0 / 281.0 / 411.0` | `70.15%` | `69.97%` | `-0.18 pp` | `77.41% (52.43%)` |
| `Fast_MLP` | `74.14%` | `82.83%` | `74.71%` | `428.0 / 183.3 / 399.3` | `68.34%` | `69.03%` | `+0.69 pp` | `77.11% (54.67%)` |
| `Slow_MLP` (2L) | `77.69%` | `86.46%` | `78.71%` | `358.0 / 138.3 / 356.7` | `72.98%` | `74.05%` | `+1.07 pp` | `80.86% (59.33%)` |
| `Ablated` (`K=0`) | `77.04%` | `85.55%` | `77.41%` | `333.0 / 149.0 / 329.3` | `72.02%` | `72.08%` | `+0.06 pp` | `79.87% (58.47%)` |
| **`Full` (`K=96`)** | **`78.68%`** | **`86.74%`** | **`80.24%`** | **`326.3 / 155.3 / 283.3`** | **`74.12%`** | **`75.63%`** | **`+1.51 pp`** | **`81.78% (61.17%)`** |

Upon revisiting the Cycle 1 physical temperature regime 53,324 steps later (Cycle 3 entry, first 1,500 steps), `DeepBlockCBBCRP_Full` cuts errors by **`-43.0` (`-13.2%`)** vs its own Cycle 1 entry (`283.3` vs `326.3`), making **`73.4` fewer errors than `Slow_MLP`**, **`46.0` fewer than `Ablated`**, **`116.0` fewer than `Fast_MLP`**, and **`127.7` fewer than `ARF`**.

## Pre-Locked 4-Hard-Line Objective Audit

1. **Line 1 (`>= +2.00 pp` & 3/3 seeds vs `Fast_MLP`, `Slow_MLP`, `Ablated` on all 3 streams)**: **FAIL** (wins 9/9 pairs & 27/27 seeds, passes `>= +2.00 pp` on 5/9 pairs; misses `+2.00 pp` margin vs upgraded 2L `Slow_MLP` on `INSECTS_inc_reocc` `+0.93 pp` and `INSECTS_abrupt` `+0.76 pp`, and vs strong trainable-2L `Ablated` on `INSECTS_inc_reocc` `+1.88 pp` and `Elec2` `+1.67 pp`).
2. **Line 2 (`INSECTS_inc_reocc >= ARF - 1.5 pp`)**: **PASS** (`+4.32 pp` above `ARF`, plus `+4.32 pp` on `INSECTS_abrupt` and `+4.96 pp` on `Elec2`).
3. **Line 3 (Revisit acceleration / anti-forgetting)**: **PASS** (`Cycle 3 err1500 = 283.3` vs `C1 326.3`; `Cold revisit seg 7–8 = 75.63%`, `+3.55 pp` vs `Ablated`, `+6.60 pp` vs `Fast_MLP`, `+1.58 pp` vs `Slow_MLP`).
4. **Line 4 (0 NaN/Inf, bounded weights, throughput)**: **PASS** (`0 NaN`, `0 Inf`, `max|W| = 3.17` vs `Fast_MLP 64.87`, `588–818 steps/s` on 2-core CPU).

**Strict Overall Verdict**: **FAIL (3/4 hard lines PASS; Line 1 FAIL on margin, zero goalpost moving).**

### Physical Bayes-Ceiling Diagnostic (Why `+2.00 pp` over 2L `Slow_MLP` Hits the `INSECTS` Ceiling)

Cheating offline multi-pass 80/20 local stationary oracles inside `W=500` windows on the exact same `INSECTS` streams:
- `INSECTS_inc_reocc`: `Global IID 3L-MLP = 65.41%` | Local `W=500`: `LR = 80.17%`, `RBF-SVM = 79.83%`, `HistGBDT = 79.89%`, `2L-MLP (30 ep) = 82.55%`.
- `INSECTS_abrupt`: `Global IID 3L-MLP = 65.19%` | Local `W=500`: `LR = 73.06%`, `RBF-SVM = 73.94%`, `HistGBDT = 73.17%`, `2L-MLP (30 ep) = 75.00%` (`W=1000: 75.65%`).

Upgrading `Slow_MLP` to a 2-layer residual architecture (`80.96%` / `77.82%`) already places it within `1.59 pp` of the 30-epoch offline local 2L-MLP oracle (`82.55%`) on `INSECTS_inc_reocc` and `+2.82 pp` above it on `INSECTS_abrupt`. Reaching `Slow_MLP + 2.00 pp = 82.96%` would require a strictly causal single-pass online model to exceed the 30-epoch offline cheating local oracle.

## Reproducibility

```bash
python3 stage2/stage2_revisit_bench.py --smoke
python3 stage2/stage2_revisit_bench.py --seeds 1,2,3 --workers 2 --out stage2/results/stage2_results.json
```
