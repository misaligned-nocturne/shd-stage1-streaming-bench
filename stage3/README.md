# Stage 3: MuJoCo Continuous-Stream Multi-Terrain / Multi-Velocity Revisit Control

## Protocol (Locked External Physical Arena)
- **Environment**: Standard `gymnasium[mujoco]` `HalfCheetah-v5` (17-dim standard obs, 6-dim continuous joint torque in `[-1, 1]`, 1000 steps/episode). Zero task-ID, friction, gravity, or target velocity exposed to the agent.
- **3 Conflicting Physical Regimes** (all `model.geom_friction` scaled uniformly so MuJoCo contact `max(f_floor, f_foot)` scales truthfully):
  - **Regime A (Normal + Medium Forward)**: `friction = 1.0x`, `gravity = 1.0x (-9.81)`, `v_g = +2.5 m/s`
  - **Regime B (Slippery Ice + Backward Run)**: `friction = 0.25x`, `gravity = 1.0x (-9.81)`, `v_g = -2.0 m/s`
  - **Regime C (High Friction Heavy Load + Slow Walk)**: `friction = 2.5x`, `gravity = 1.5x (-14.715)`, `v_g = +0.8 m/s`
- **Schedule**: `A -> B -> C -> A -> B -> C -> A -> B -> C` (3 cycles = 9 segments x `50,000` steps = **`450,000` continuous steps**; zero weight/memory reset across regime switches).
- **Reward**: `r_t = -|v_{x,t} - v_g| - 0.05 * sum(a_t^2)` (closer to `0` is better).
- **Measured Idle (`a=0`) Reference Baseline**: `A = -2499.94`, `B = -2001.01`, `C = -799.95`, `mean_ABC = -1766.97`.
- **Constraints**: Strict `batch_size = 1`, zero replay buffer, strictly causal online normalization, strict `O(1)` per-step compute, `0 NaN/Inf`, 3 random seeds (`1, 2, 3`).

## Architecture (`LagBCRP_Full`)
- **Stage 1 (`DualLagEncoder`)**: Surprise-gated $O(1)$ fast/slow Laguerre sensory traces (`lag_fast - lag_slow`) feeding the world-model context + compact 6-dim motor-momentum Laguerre trace (`n_in = 23`, preserving `ObGD` step-size scale).
- **Stage 2 (`CBBCRP` Surprise-Gated Zero-Forgetting World Models + SafeBayes Sticky-HMM)**: `K_max = 12` consolidated `Stream-AC(λ)` specialists with private causal obs/reward normalizers and zero-forgetting RLS dynamics+reward world models (`M_wm = 64`), plus Occam complexity penalty for the fast-forgetting working-memory slot (`slot 0`).
- **Baselines**: Official Elsayed et al. (NeurIPS 2024, `mohmdelsayed/streaming-drl`) `Stream-AC(λ)` (numerically verified to `2.33e-10` vs PyTorch reference), `Stream_AC_Fast`, and `LagBCRP_Ablated` (`K=0`, Stage 2 disabled).

## 3-Seed Results (`450,000` Steps, `mean ± sd`)

| Model | Overall Ep Return | Steady-20k (A / B / C) | Rec-15k (C1 / C2 / C3) | Savings (C23 - C1) | `max|W|` | `NaN/Inf` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Idle (`a=0`) | `-1767.0` | `-2499.9 / -2001.0 / -800.0` | — | — | — | — |
| `Stream_AC` (Official) | `-1748.0 ± 62.3` | `-2145.5 / -1763.7 / -818.0` | `-1937.9 / -1903.3 / -2061.6` | `-44.6 ± 16.0` | `23.15` | `0 / 0` |
| `Stream_AC_Fast` | `-1725.1 ± 163.8` | `-2214.4 / -1721.7 / -809.9` | `-1920.9 / -1927.2 / -1957.9` | `-21.7 ± 181.1` | `31.82` | `0 / 0` |
| `LagBCRP_Ablated` (`K=0`) | `-1667.9 ± 66.2` | `-1993.7 / -1896.9 / -719.8` | `-1814.1 / -1840.2 / -1915.9` | `-64.0 ± 127.5` | `24.67` | `0 / 0` |
| **`LagBCRP_Full`** | **`-1023.5 ± 82.0`** | **`-1658.1 / -761.0 / -274.0`** | **`-1762.0 / -1001.6 / -844.5`** | **`+838.9 ± 166.3`** | **`19.99`** | **`0 / 0`** |

*(Population `ddof=0` std shown to match JSON summary; sample `ddof=1` std for `LagBCRP_Full` is `±100.5` overall and `±203.7` Savings.)*

## 4-Hard-Line Verdict: **PASS (4/4)**
1. **All 3 terrains truly run**: **PASS** — `steady20k` beats Idle by `+841.8 / +1240.0 / +525.9` and beats official `Stream_AC` by `+487.3 / +1002.7 / +543.9` (`3/3` seeds on A, B, and C).
2. **True revisit fast recovery (Savings)**: **PASS** — `rec15k` improves from `-1762.0` (C1) to `-923.1` (C23 mean; Savings `+838.9`, `3/3` seeds positive), beating `Stream_AC` (`-1982.5`) by `+1059.4` and `LagBCRP_Ablated` (`-1878.1`) by `+955.0` (`3/3` seeds).
3. **#1 full-lifecycle cumulative return**: **PASS** — `-1023.5` beats `Stream_AC` (`+724.5`), `Stream_AC_Fast` (`+701.6`), and `LagBCRP_Ablated` (`+644.3`) on `3/3` seeds.
4. **Numerical stability & streaming discipline**: **PASS** — `0 NaN/Inf` across 5.4M MuJoCo steps, `max|W| = 19.99`, strict `O(1)` step, zero replay buffer, zero task-ID.

## Reproduce
```bash
python3 stage3/stage3_mujoco_bench.py --smoke
python3 stage3/stage3_mujoco_bench.py --seeds 1,2,3 --seg-len 50000 --workers 2 --out stage3/results/stage3_results.json
```
