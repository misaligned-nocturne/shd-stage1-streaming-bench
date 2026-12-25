# Stage 4 v2 Architecture Design: Unified Heterogeneous Metaplasticity Brain (`UEB-v2`)

> **Status**: Checkpoint 1 Design Document (Locked BEFORE coding or launching Colab).
> **Locked Arena & Hard Lines**: 100% identical to [`STAGE4_PROTOCOL.md`](STAGE4_PROTOCOL.md) (`DelayedReversalReacher-v5`, zero proprioception removed, strict sparse terminal impulse reward, 30-step distractor delay, 4D unlabeled white noise, 6-segment boundary-free reversal `R+ -> R- -> R+ -> R- -> R+ -> R-`, all 4 pre-locked 3-seed hard lines unchanged).
> **Direct Benchmark Reference**: Stage 4 v1.5b archived 3-seed hard numbers (`cb89c4e`, `FAIL 2/4`: `UEB_Full = +0.4588 ± 0.0481`, `UEB_NoReplay = +0.3996 ± 0.1166`, `Stream_AC_DeepMem = +0.1007 ± 0.0334`, `UEB_NoDeepMem = -0.0073 ± 0.0009`).

---

## 0. First-Principles Re-Derivation: Why v1.5b Hit a Ceiling & Why Glue Patching Stops Here

Stage 4 v1.5b proved that the 4-layer integration works (`0 NaN`, exact `A = 2` slot discovery, `0.21%` excitatory drift, `+0.631` revisit gain over `UEB_NoInhib`), yet stalled at **2/4 PASS** for two fundamental architectural reasons — both symptoms of gluing four heterogeneous engineering mechanisms (`Stream-AC` + `99×99` matrix-inversion RLS-HMM + manual `if` lock states + replay) together:

1. **Perceptual Coordinate Slow Drift vs. Blind Age-Locking Dilemma**:
   - In v1.5b, L1 prototypes (`eta1 = 0.08`) and L2 running stats (`0.008`) never stabilized, so over 6,000 unbroken trials `h_deep` slowly rotated (`cue` linear readout fell `97% -> 89% -> 79%`), dragging frozen `W_E` down on Seg 4 `R+` revisits (`+0.84 -> +0.44 -> +0.19`) and capping `steady200_Rplus = +0.489` and `Savings = +0.3471` (`-0.0029` shy of `+0.35`).
   - Conversely, v1.4's blind step-count annealing (`1 / (1 + 0.005 * count)`) froze immature half-trained prototypes, dropping Gate 0 from `92.7%` to `87.0%`.
   - **Root insight**: Plasticity must be governed by **local predictive competence (performance-earned conservatism $m_i$)**, never by wall-clock age/step count — while keeping a **permanent fast-plasticity subpopulation** so the layer never ossifies.
2. **External Matrix-Inversion HMM + Manual `if` Locks vs. Self-Organizing Heterogeneous Learning Timing**:
   - v1.5b relied on an external $O(M^2)$ `99×99` covariance-matrix RLS-HMM plus hand-coded procedural guards (`ctx_mature`, `wm_dom_streak >= 10`, `switch_streak >= 3`, `is_shock`, `best_c_err2 > 0.85`).
   - v2 replaces **all** of that glue with **one unified local neural principle — Heterogeneous Learning Timing (Metaplasticity)** operating identically across perception (L1/L2), decision/inhibition (L3), and compressed reverse replay (L4):
     - **Permanent fast subpopulation**: 15–25% of units/modules have a low consolidation ceiling ($m_{\max} \approx 0.20\text{–}0.25$) and stay permanently agile.
     - **Competence-earned conservatism $m_i \in [0, m_{\max, i}]$**: Eligible units become conservative *only* when their local prediction/outcome accuracy is persistently verified during active firing; inaccurate rookies stay wide open even after 10,000 steps.
     - **Same-layer scarce-slot competition ($k$-WTA / lateral inhibition)**: Only winning units earn conservatism for an old regime; non-winning peers naturally stay blank/young awaiting novel regimes.
     - **Use-it-or-lose-it recycling ("obsolete elder reset")**: When major surprise hits and blank slots are scarce, the least-used / lowest-contribution elder resets $m_r \to 0$ to regenerate fresh plasticity — preventing whole-layer ossification.

---

## 1. Target 1 — Drift-Free L1+L2 via Performance-Earned Conservatism + Full Numba `@njit`

### 1.1 Layer 1 (`SensoryMotorLayer1_v2`): Heterogeneous Competitive Prototypes
- Keep the verified efference-copy proprioceptive predictor ($s_t^{\text{prop}}$) and lag-1 coherence noise gate ($g_i^{\text{coh}}$, 30x separation, `0.0` drift on pure white noise) unchanged.
- Partition the $M_p = 16$ competitive contrast prototypes ($W_1 - W_2$, $k = 2$-WTA) into two innate metaplastic subpopulations:
  - **Consolidatable Slow Subpopulation ($i = 0 \dots 11$, 75%)**: ceiling $m_{\max, i} = 0.98$.
  - **Permanent Fast-Plasticity Subpopulation ($i = 12 \dots 15$, 25%)**: ceiling $m_{\max, i} = 0.25$ (can never ossify; absorbs transient disturbances or brand-new sensory shifts immediately).
- **Local Competence-Earned Conservatism $m_i \in [0, m_{\max, i}]$ (Zero Age/Count Annealing)**:
  - Whenever prototype $i$ wins competition on an active coherent event ($\|q_t^{\text{ext}}\|_2 \ge s_{\min}$), measure its **local cosine alignment** $a_i(t) = \hat{w}_i^\top \hat{q}_t^{\text{ext}} \in [-1, 1]$ (residual $r_i(t) = 1 - a_i(t)$):
    $$m_i \leftarrow \text{clip}\!\Big(m_i + \kappa_{\text{up}}^{\text{L1}} \text{ReLU}(a_i(t) - 0.88) - \kappa_{\text{dn}}^{\text{L1}} \text{ReLU}(0.65 - a_i(t)) - \kappa_{\text{glob}}^{\text{L1}} M_{\text{sens}},\; 0,\; m_{\max, i}\Big)$$
    with $\kappa_{\text{up}}^{\text{L1}} = 0.04$, $\kappa_{\text{dn}}^{\text{L1}} = 0.25$, $\kappa_{\text{glob}}^{\text{L1}} = 0.20$, where global sensory anomaly $M_{\text{sens}} = \sigma((\bar{r}_{\text{short}} - 0.45) / 0.10)$ tracks sustained sudden sensory mismatch.
  - **Effective local plasticity**:
    $$\eta_{1, i}^{\text{eff}} = \eta_1 (1 - m_i)^2, \qquad \eta_{2, i}^{\text{eff}} = \eta_2 (1 - m_i)^2$$
  - **Why this kills BOTH premature lock-in AND 6,000-trial slow drift**:
    - During trials 1–100, prototypes are still rotating toward Cue A / Cue B / Distractors ($a_i < 0.88 \implies m_i = 0 \implies$ full learning speed `0.08`, identical to v1.3!).
    - Once aligned ($a_i \approx 0.96$), those exact winners climb smoothly to $m_i \to 0.98 \implies \eta_{1,i}^{\text{eff}} \approx 3.2\times 10^{-5}$, locking the perceptual basis rock-steady through trial 6,000, while unrecruited peers stay at $m_i = 0$ and the 4 fast units stay permanently agile.
  - **Use-it-or-lose-it recycling**: Track usage EMA $u_i^{\text{L1}} \leftarrow 0.9995 u_i^{\text{L1}} + 0.0005 w_i$. If global sensory anomaly $M_{\text{sens}} > 0.7$ and fewer than 2 slow units have $m_i < 0.3$, reset $m_r \leftarrow 0$ on the least-used slow elder $r = \arg\min_{i < 12} u_i^{\text{L1}}$.

### 1.2 Layer 2 (`DualECLaguerreLayer_v2`): Competence-Gated Basis Stability
- Keep the exact Stage 1.8 orthonormal $O(2)$ Schur-Laguerre lattice and identical-hyperparameter L1/L2 equations (zero hardcoded slow clocks, never reset on `done=True`).
- Replace the fixed `0.008` forever-drifting EMA on `(v_in, mu_yc, var_yc, mu_ys, var_ys)` with a **local self-consistency conservatism $m_{\text{stat}} \in [0, 0.97]$**:
  - On active frames ($\psi > 0.3$), compute mean standardized variance ratio (expectation strictly $= 1.0$ under stationary match):
    $$r_{\text{var}} = \frac{1}{M_c} \sum_{j=1}^{M_c} \frac{(y_{c,j} - \mu_{yc,j})^2}{\text{var}_{yc,j} + \epsilon}, \qquad \bar{r}_{\text{var}} \leftarrow 0.95 \bar{r}_{\text{var}} + 0.05 r_{\text{var}}, \qquad \text{dev}_{\text{stat}} = |\bar{r}_{\text{var}} - 1|$$
  - **Competence-driven conservatism**:
    - Only when $\text{dev}_{\text{stat}} < 0.18$ (stats truly match the stationary stream!) does $m_{\text{stat}}$ rise: $m_{\text{stat}} \leftarrow \min(0.97, m_{\text{stat}} + 0.004 \cdot \text{ReLU}(0.18 - \text{dev}_{\text{stat}}))$.
    - If distribution shifts ($\text{dev}_{\text{stat}} > 0.40$), $m_{\text{stat}}$ immediately drops to reopen adaptation: $m_{\text{stat}} \leftarrow \max(0.0, m_{\text{stat}} - 0.08 \cdot \text{ReLU}(\text{dev}_{\text{stat}} - 0.40))$.
  - Effective running-stat rate:
    $$\beta_{\text{stat}}^{\text{eff}} = 0.008 \cdot (1 - m_{\text{stat}})^2 + 10^{-5}$$
  - Similarly for the online NLMS transition predictor `(W_ph, W_pa)`: track smoothed variance-explained competence $\bar{R}^2 \leftarrow 0.98 \bar{R}^2 + 0.02 (1 - \rho_t)$; once $\bar{R}^2$ stabilizes, conservatism $m_{\text{pred}} \in [0, 0.90]$ gently damps $\eta_p^{\text{eff}} = \eta_p (1 - 0.90 m_{\text{pred}})$ and reopens immediately if $\rho_t$ spikes.
- **Verification Gate (Step 1 — 40 seconds)**: Before touching RL, run Gate 0 + 6,000-trial Q1 unbroken audit. **Must pass**: `Gate 0 = 4/4 PASS` (`deep_go/end >= 90%`) **AND** `trial = 6000` held-out linear cue accuracy **`>= 90.0%`** (vs v1.5b's `79.0%`).

### 1.3 Full Numba `@njit` Acceleration (20-Minute Red Line)
- Compile the entire hot paths of `SensoryMotorLayer1_v2.step` and `DualECLaguerreLayer_v2.step` into zero-allocation `@njit(fastmath=False)` kernels operating on pre-allocated `float32` state arrays (eliminating Python loops and per-step `np.concatenate` allocations).
- Expected throughput: **`>= 2,000 steps/s`** per worker (3x speedup over v1.5b's `690 steps/s`), cutting a single 6,000-trial run to **`~1.5–2.0 min`**, a 2-model Seed 1 iteration to **`~3–4 min`**, and a full 18-run 3-seed benchmark (2 workers) to **`~12–15 min`** (comfortably under the 20-minute red line).

---

## 2. Target 2 — Zero-Matrix-Inversion, Zero-Glue Heterogeneous Microcolumn Decision & Inhibition Layer (L3)

**Completely removes**:
- The external `99×99` matrix-inversion RLS covariance matrices `P_c`, `P_wm` ($O(M^2) \to O(M)$);
- All procedural state-machine `if` glue (`ctx_mature`, `wm_dom_streak >= 10`, `switch_streak >= 3`, `is_shock`, `best_c_err2 > 0.85`, special-case `c == 0` vs `c >= 1` branching).

### 2.1 Homogeneous-Equation, Heterogeneous-Ceiling Cortical-Striatal Microcolumns ($K = 6$)
Layer 3 consists of $K = 6$ structurally identical neural microcolumns $i \in \{0, \dots, 5\}$ sharing the same input $z_t = [\text{norm}(o_t^{\text{prop}}), h_{\text{deep}}(t)] \in \mathbb{R}^{32}$:
- **Consolidatable Microcolumns ($i = 0 \dots 4$)**: consolidation ceiling $m_{\max, i} = 0.98$.
- **Permanent Fast-Adaptation Microcolumn ($i = 5$, 16.7% fast subpopulation)**: consolidation ceiling $m_{\max, 5} = 0.20$ (never becomes an elder; absorbs acute fluctuations and serves as the fast predictive reference!).

Every microcolumn $i$ owns **4 purely local $O(D)$ components**:
1. **Local Actor-Critic + Lateral Inhibition Synapses** (`H = 64`):
   - Motor mean head $\mu_i(z_t)$, std head $\sigma_i(z_t)$, value head $V_i(z_t)$, plus a local **lateral inhibition gate head** $g_{\text{lat}, i}(z_t) = \sigma(W_{\text{lat}, i} h_{2, i} + b_{\text{lat}, i})$ initialized at $b_{\text{lat}, i} = +2.5$ ($g_0 \approx 0.924$).
2. **Local Diagonal-Precision Cross-Modal Outcome Predictor $w_i^{\text{pred}} \in \mathbb{R}^{M}$ (Zero Matrix Inversion, Strict $O(M)$!)**:
   - Uses strictly **zero-bias odd-function** scale-equalized cross-modal bilinear sensory×body input:
     $$\text{cm}_t = \tanh(U h_{\text{mem}, n}) \odot \tanh(V o_{\text{body}, n}) \in \mathbb{R}^{64}, \qquad \phi_t = [\text{cm}_t,\; 0.35 h_{\text{mem}, n},\; 0.35 o_{\text{body}, n}] \in \mathbb{R}^{98}$$
     (strictly `b_u = 0, b_v = 0` and zero constant bias term: odd-function product flips sign identically on reversed cue/action and has strictly zero expectation, mathematically eliminating hidden constant-bias collapse under 95% positive trials!).
   - Each synapse $j \in \{1, \dots, 98\}$ maintains only a **local scalar synaptic calcium/precision accumulator** $d_{i, j} \ge d_0$ ($d_0 = 1.0$) — strict $O(M)$ per microcolumn, **100x faster than `99×99` RLS**:
     $$\hat{r}_i = \sum_{j=1}^M w_{i, j}^{\text{pred}} \phi_j, \qquad e_i = r_{\text{term}} - \hat{r}_i, \qquad \text{den}_i = 1 + \sum_{k=1}^M \frac{\phi_k^2}{d_{i,k}}$$
     $$w_{i, j}^{\text{pred}} \leftarrow w_{i, j}^{\text{pred}} + \eta_i^{\text{pred}} \frac{e_i}{\text{den}_i} \frac{\phi_j}{d_{i, j}}, \qquad d_{i, j} \leftarrow d_{i, j} + \eta_i^{\text{pred}} \phi_j^2$$
     For the permanent fast column $i = 5$, $d_{5,j}$ decays gently ($d_{5,j} \leftarrow 0.94 d_{5,j} + 0.06 d_0$) to stay agile; for consolidatable columns $i < 5$, $d_{i,j}$ never forgets once earned.
3. **Local Competence-Earned Conservatism $m_i \in [0, m_{\max, i}]$**:
   - Updated strictly from local firing activity $g_i \in [0, 1]$ and dual performance verification (accurate outcome prediction $e_i^2 < 0.45$ **AND** strong positive behavioral competence $\bar{r}_i > 0.55$, where $\bar{r}_i \leftarrow 0.95 \bar{r}_i + 0.05 r_{\text{term}}$ only when column $i$ is active):
     $$\text{good}_i = \sigma\!\left(\frac{0.45 - e_i^2}{0.12}\right) \cdot \sigma\!\left(\frac{\bar{r}_i - 0.55}{0.10}\right)$$
     $$m_i \leftarrow \min\!\Big(m_{\max, i},\; m_i + \alpha_{\text{up}} \cdot g_i \cdot \text{good}_i\Big), \qquad \alpha_{\text{up}} = 0.007$$
   - **Unified Metaplastic Plasticity Gate** governing *every* synapse in microcolumn $i$ (Actor, Critic, and Outcome Predictor $w_i^{\text{pred}}$):
     $$\eta_i^{\text{eff}} = (1 - m_i)^2$$
   - **Check what happens automatically (zero `if` locks!)**:
     - Novice column ($m_i \approx 0$): $\eta_i^{\text{eff}} \approx 1.0$ — learns full speed on both `-1` and `+1` trials;
     - Mature elder ($m_i \to 0.96\text{–}0.98$): $\eta_i^{\text{eff}} \to 0.0004\text{–}0.0016$ — **both $W_E$ and $w_i^{\text{pred}}$ become naturally drift-proof (`||ΔW_E|| / ||W_E|| <= 1%`)** without a single `if is_shock: safe_e = False` branch!
4. **Local Support Potential $s_i$ & Usage Activity $u_i$**:
   - At each decisive terminal outcome ($|r_{\text{term}}| > 0.75$), every microcolumn updates its leaky local support potential:
     $$s_i \leftarrow \lambda_s s_i + (1 - \lambda_s)\left(-\frac{e_i^2}{2 \sigma_r^2} - \theta_{\text{rest}, i}(M_{\text{global}})\right), \qquad \lambda_s = 0.72,\; \sigma_r^2 = 0.25$$
   - **Innate resting threshold $\theta_{\text{rest}, i}$ (prevents premature splitting AND guides clean recruitment)**:
     - Any column that has already earned competence or is currently active has $\theta_{\text{rest}, i} = 0.0$.
     - Blank young consolidatable columns ($u_i < 0.02, m_i < 0.1$) carry a resting threshold $\theta_{\text{rest}, i} = \theta_0 (1 - 0.85 M_{\text{global}}) + 0.05 \cdot i$ ($\theta_0 = 2.6$, tiny symmetry-breaking offset `0.05 * i` so only **one** blank column wakes up per novel regime, never all 4 simultaneously!).
     - Permanent fast column $i = 5$ carries Occam threshold $\theta_{\text{rest}, 5} = 0.90$ (so it stays quiet during calm known regimes, but surges immediately when all elders fail!).

### 2.2 Global Major-Shift Signal $M_{\text{global}}$ (Norepinephrine), Lateral Inhibition & Obsolete-Elder Recycling
1. **All-Elder Minimum-Error Major-Shift Signal $M_{\text{global}} \in [0, 1]$ (Immunity Against Fast-Column Premature Extinguish)**:
   - Let $E = \{j < 5 : m_j > 0.5\}$ be the set of existing mature elders. To prevent the permanent fast column ($i = 5$, $m_5 \le 0.20$) from prematurely extinguishing $M_{\text{global}}$ when it temporarily catches the first 1–2 reversal trials, define:
     $$L_{\text{shock}} = \begin{cases} \min_{j \in E} (m_j \cdot e_j^2), & E \neq \emptyset \\ 0, & E = \emptyset \end{cases}$$
     $$\bar{L}_{\text{short}} \leftarrow 0.65 \bar{L}_{\text{short}} + 0.35 L_{\text{shock}}, \qquad \bar{L}_{\text{long}} \leftarrow 0.98 \bar{L}_{\text{long}} + 0.02 L_{\text{shock}}$$
     $$M_{\text{global}} = \sigma\!\left(\frac{\bar{L}_{\text{short}} - \max(0.90, \bar{L}_{\text{long}} + 0.50)}{0.25}\right)$$
   - **Single-Wakeup Recruitment Coupling**: Each consolidatable column tracks `awake[i]` (starts `True` only for symmetry-broken seed column `0`, `False` for sleeping blanks `1..4`). Once a blank column wakes up (`awake[i] = True`), its resting threshold drops permanently to `0.0`. While **any** awake consolidatable column is still immature ($m_i < 0.5$), sleeping blanks keep their full resting threshold $\theta_0 = 2.6$ so only **one** blank column wakes per novel regime; when all awake consolidatable columns are mature and all elders fail ($M_{\text{global}} \to 1$), the next sleeping blank's threshold drops to $\theta_0(1 - 0.85 M_{\text{global}}) + 0.05 i \approx 0.44$ (beating fast column `5`'s `0.90`!) so it cleanly wakes up and takes over!
2. **Continuous Permanent Lateral Inhibition Target (`suppressed_id[i]`, Zero Mid-Flight Jump)**:
   - Every microcolumn initializes with `suppressed_id[i] = -1` (pure motor output $\mu_i(z_t)$).
   - At the exact instant a sleeping blank column $i$ wakes up for the first time (`awake[i]: False -> True`), if there is a previously dominant elder $k_{\text{prev}}$ ($m_{k_{\text{prev}}} > 0.5$), column $i$ permanently records `suppressed_id[i] = k_prev` (reset to `-1` only if column $i$ is ever recycled as an obsolete elder).
   - Motor forward pass for winning column $k^*$ is 100% smooth and invariant across $m_{k^*} \in [0, 0.98]$ (zero discontinuity at $m = 0.5$, zero special `c == 0` hardcoding):
     $$\mu_{\text{eff}}(z_t) = \begin{cases} \mu_{k^*}(z_t), & \text{suppressed\_id}[k^*] = -1 \\ \big(1 - g_{\text{lat}, k^*}(z_t)\big) \odot \tanh(\text{sg}[\mu_{\text{sup}}(z_t)]) + g_{\text{lat}, k^*}(z_t) \odot \mu_{k^*}(z_t), & \text{sup = suppressed\_id}[k^*] \ge 0 \end{cases}$$
   - With $b_{\text{lat}} = +2.5$ ($g_0 \approx 0.924$) and `dlg *= 0.25`, loud elders neither drag new exploration nor get erased.
3. **Preventing "Everyone Becomes an Elder" (Obsolete-Elder Recycling)**:
   - Usage activity per column: $u_i \leftarrow 0.998 \, u_i + 0.002 \, \mathbb{I}[i = k^*]$.
   - If $M_{\text{global}} > 0.75$ AND no blank consolidatable column remains ($\min_{i < 5} m_i > 0.50$), identify the least-used non-current elder $r = \arg\min_{i < 5,\, i \neq k^*} u_i$ and recycle it ($m_r \leftarrow 0$, re-initialize weights/precision, $s_r \leftarrow 0$). Thus the brain never runs out of plasticity even over infinite regimes.

---

## 3. Target 3 — Natural Metaplastic Integration of Tiny-Capacity (`<= 32`) Reverse Replay (L4)

- Keep the exact strict $O(1)$ `BoundedCompressedReplayStore` (`N_SLOT <= 32`, `L_SEG <= 8`, zero raw frames, zero step counter `t`, purely internal dual-surprise quiescent trigger `s_ext < 0.15 and s_prop < 0.60`).
- **Natural Metaplastic Gating (Zero Manual Protection Switches)**:
  - Every replay update to microcolumn $c_j$ is multiplied automatically by that column's own metaplastic plasticity gate $\eta_{c_j}^{\text{eff}} = (1 - m_{c_j})^2$!
  - **Consequence**:
    - When microcolumn `0` (Seg 0 trials 1–180) or microcolumn `1` (Seg 1 trials 1–180) is **young and wide open** ($m_i \approx 0 \implies \eta_i^{\text{eff}} \approx 1.0$), it absorbs high-value Reverse $\lambda$-Return positive breakthroughs (`rew > 0.75 & delta > 0.25`, `adv_j > 0.15`, `rho >= 0.35`, frozen `dpsd = 0`) at strong calibrated speed (**`kappa_p_rep = 10.0, kappa_v_rep = 6.0, lr_rep = 0.70, K_rep = 2, cooldown = 8`**) — targeting **`>= 25%` Seg 0 speedup** and **`>= +0.10` overall margin over `UEB_v2_NoReplay`**.
    - Once a column earns elderhood ($m_i \to 0.96\text{–}0.98$), its $\eta_i^{\text{eff}} \to 0.0004\text{–}0.0016$ **automatically shuts off replay disturbance on both $W_i$ and $V_i$** with zero extra `if` switches!
  - Same-column slot selection (`sl["c"] == active_k`) prevents cross-column replay contamination, and replay is applied identically to `UEB_v2_Full`, `UEB_v2_NoInhib`, and `UEB_v2_NoDeepMem`.

---

## 4. 3-Step Fast Validation Plan (Strict `< 20 min` Budget Red Line)

Add `--models` CLI flag to avoid wasting compute re-running unchanged baselines (`Stream_AC` and `Stream_AC_DeepMem` already have locked 3-seed numbers in `stage4/results/stage4_results_3seed.json`):

| Step | Command / Scope | Target Runtime (Colab CPU `0.08/hr`) | Pass / Stop Gate |
| :--- | :--- | :---: | :--- |
| **Step 1: L1+L2 Drift & Gate 0 Audit** | `--gate0` + 6,000-trial unbroken Q1 fidelity probe + Numba throughput check | **`~40–60 s`** (`< 0.002` units) | Gate 0 **4/4 PASS** (`deep_go/end >= 90%`), `trial 6000` cue readout **`>= 90.0%`** (vs v1.5b `79%`), throughput **`>= 1,800 steps/s`**. Stop immediately if failed. |
| **Step 2: 2-Line Seed 1 Fast Adjudication** | `--seeds 1 --models UEB_v2_Full UEB_v2_NoReplay` (6,000 trials × 2 models ONLY) | **`~3–4 min`** (`< 0.006` units) | `UEB_v2_Full` beats `UEB_v2_NoReplay` by `>= +0.08` overall & `>= 22%` `t@0.5` speedup, `steady(R+/R-) >= +0.58`, `Savings >= +0.40`, `A_active_elders == 2`, `dWE <= 2%`, `0 NaN`. |
| **Step 3: Final Locked 3-Seed Full Run** | `--seeds 1 2 3` across all 6 models (`18` runs, Numba-accelerated, 2 workers) | **`~12–15 min`** (`~0.02` units, strictly `< 20 min`!) | Full head-to-head against archived v1.5b (`cb89c4e`) and verbatim 4-Hard-Line objective audit (zero goalpost moving). |

---

## 5. Self-Audit of Remaining Risks (Pre-Code)

1. **Diagonal-NLMS vs. Full `99×99` RLS Separation Speed**: Removing matrix inversion reduces per-step cost 100x, but we must confirm in Step 1 (a 15-second Q4 check bundled into Step 1!) that zero-bias Diagonal-NLMS with competence gating achieves **`>= 85%` sign accuracy & strong MSE gap on balanced `R+` vs `R-`** after Seg 0 — if not, we diagnose before Step 2.
2. **Continuous Support Potential `s_i` Calibration**: If resting threshold $\theta_0 = 2.6$ is too high, Seg 1 takes too long (>25 trials) to wake column `1`; if too low, random early noise in Seg 0 or Seg 2 could wake column `2`. Checked quantitatively in Step 2 (target: Seg 0 `100%` col `0`, Seg 1 wakes col `1` in `<= 20` trials, Seg 2–5 exact alternation between col `0` and col `1`).
3. **Zero-Glue Discipline Check**: Every parameter transition (conservatism $m_i$, plasticity $(1-m_i)^2$, major-shift NE $M_{\text{global}}$, resting threshold modulation, lateral inhibition, obsolete-elder recycling) is a continuous local neural equation — zero `99×99` covariance matrices, zero procedural `streak` counters, zero `c == 0` special-case rules.
