# Portfolio Decision Memo & Consolidated Model/Data Card: NHL xGoal Control

**Date:** December 9, 2026  
**Scope:** Full 2024–25 NHL regular season (`1,312` games, `7,901` non-shootout goals, `5,844` automatically audited `ready` goals, `14,287,503` continuous 10 Hz tracking rows)  
**Interactive Artifact:** [Goal Explorer (`outputs/explorer/index.html`)](file:///c:/Users/Sean/Documents/Projects/ice-control/outputs/explorer/index.html) (`2.93 MB`, offline zero-dependency HTML5/Canvas app)

---

## 1. Executive Summary & Supported Tactical Finding

**Question:** In the buildup to NHL goals, what distinguishes *controlling valuable ice* ($B_A$) from creating *player-accessible shooting opportunities* ($O_A = \sum_i F_i q_i$), and can a strictly causal ML model ($F_i^{\text{ML}}$) predict which attacking skater will take the next shot attempt better than puck proximity, shooting location, or geometric heuristics?

**Supported Finding:**
1. **Spatial control amount and average quality are orthogonal (`Spearman r = -0.043`) and weakly linked to attacker shot quality (`r = 0.109` with `max q_i`):**
   - High valuable-space *amount* ($B_A$) over the offensive zone is dominated by power plays controlling 63–72% of outer perimeter ice while penalty killers pack the slot (low average quality $\bar{q}_A$). Compact 5-on-5 and short-handed rushes exhibit the opposite profile: small controlled area, high $\bar{q}_A$.
   - Across all `3,852` ready 5-on-5 goals in 2024–25 (`n >= 25` goal buildups, `372` qualifying skaters), the top skaters by player-aware opportunity $O_i$ are classic net-front and high-slot finishers (**Corey Perry `0.0307`**, **Zach Hyman `0.0300`**, **Brady Tkachuk `0.0276`**, **Tyler Toffoli `0.0251`**, **James van Riemsdyk `0.0244`**, **Tage Thompson `0.0242`**)—emergent purely from instantaneous geometry with zero scorer/outcome leakage—whereas top skaters by spatial $B_i$ are broad perimeter/two-way space controllers (**Jack Quinn**, **Pius Suter**, **Matt Coronato**, **Ryan Nugent-Hopkins**, **Nico Hischier**).
2. **A strictly causal, leakage-free learned opportunity model ($F_i^{\text{ML}}$) decisively outperforms every baseline on 259 held-out late-season NHL games (`2025-03-13` to `2025-04-17`, `1,215` goals, `20,002` test anchors at `H = 2.0 s`):**

| Model (`H = 2.0 s`, full 2024–25 season) | Cond. Log Loss [95% CI] | Top-1 [95% CI] | MRR [95% CI] | Joint Log Loss [95% CI] | Shot-Occ ECE / $F_i$ ECE |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`factorized_tree`** | **1.1790** [1.143, 1.217] | **50.8%** [49.0%, 52.8%] | **0.700** [0.687, 0.713] | 0.8005 [0.775, 0.828] | **0.0069** / 0.0048 |
| **`unified_tree`** | 1.1877 [1.153, 1.221] | 49.3% [47.4%, 51.3%] | 0.692 [0.678, 0.705] | **0.7901** [0.764, 0.818] | 0.0136 / **0.0027** |
| `factorized_logit` | 1.2265 [1.193, 1.264] | 47.6% [45.6%, 49.6%] | 0.680 [0.666, 0.693] | 0.8410 [0.816, 0.869] | 0.0098 / 0.0051 |
| `unified_logit` | 1.2352 [1.203, 1.270] | 46.6% [44.5%, 48.6%] | 0.673 [0.660, 0.686] | 0.8289 [0.803, 0.858] | 0.0191 / 0.0037 |
| `heuristic` ($F_i^{\text{heur}}$) | 3.6422 [3.368, 3.967] | 36.8% [34.9%, 38.8%] | 0.594 [0.581, 0.607] | 1.6842 [1.591, 1.787] | 0.1434 / 0.0445 |
| `dist_to_puck_only` | 1.4911 [1.469, 1.511] | 35.0% [33.0%, 37.1%] | 0.579 [0.565, 0.593] | 1.0464 [1.024, 1.069] | 0.0076 / 0.0016 |
| `q_i_only` | 1.5487 [1.534, 1.563] | 34.5% [32.6%, 36.4%] | 0.584 [0.570, 0.597] | 1.0634 [1.042, 1.087] | 0.0076 / 0.0029 |
| `uniform` | 1.6111 [1.606, 1.616] | 20.1% [20.0%, 20.2%] | 0.457 [0.455, 0.458] | 1.0818 [1.060, 1.104] | 0.0076 / 0.0015 |

   - Across `H = 1.0 s`, `factorized_tree` reaches **Top-1 `58.6%`** (`MRR 0.755`, `Cond LL 1.0129`, `Occ ECE 0.0053`); across `H = 3.0 s`, **Top-1 `45.4%`** (`MRR 0.660`, `Cond LL 1.2849`).
   - Scaling from 100 games (`469` ready goals) to the full season (`5,842` clean goals, `93,293` clean anchors, `511` opponent shots) shrank Stage 1 shot-occurrence ECE by **5.2×** (`0.0360 → 0.0069`).
3. **Tactical use case:** Coaches and analysts can use the Goal Explorer (`outputs/explorer/index.html`) to inspect which off-puck movements created shot access (`attacker_frozen_movement_diagnostic`, mean `+0.0095` team $O_A$ over `-2.0 s`), diagnose passing-lane breakdowns, and compare team/player buildup profiles within matched 5-on-5 strata with honest game-cluster 95% CIs.

---

## 2. Documented Failure Modes & Methodological Caveats

1. **Goal-Conditioned Sample Selection (`observed_goal_buildups_only`):** Every tracking clip ends in a scored goal. Stage 1 probabilities $P(\text{shot in } H)$ and team/player averages are strictly conditional on observed goal buildups. They **cannot** estimate full-season per-60 impact, all-play defensive quality, or how often similar ice states fail to produce chances.
2. **Naive Defender Removal Overstates Slot Impact (~2× Manpower Artifact):** Across `31` targeted review/outlier goals, removing a defending skater (`defender_removal_diagnostic`) yields mean opponent slot-value prevented `+0.01053`, whereas holding manpower constant by repositioning the defender to their `-2.0 s` location (`defender_repositioning_diagnostic`) yields `+0.00571`—confirming roughly half of naive removal's slot credit is an artificial manpower reduction. All counterfactuals are explicitly labeled as non-causal, non-additive model diagnostics.
3. **Open-Ice TTI `C_attack_puck` Is Not Stick Possession:** Under Spearman-style open-ice TTI, mean `C_attack_puck` at goal release is `0.506` (vs. `0.961` geometric) because reaction-time coasting (`0.35 s`) projects a moving shooter 4–8 ft past the puck while wide logistic tails (`0.45 s`) let nearby defenders accumulate hazard at $t_{\text{puck}} = 0$. TTI models future open-ice delivery control, so possession must be modeled separately.
4. **Small-Sample Volatility Below `n = 25` Buildups:** At `min_player_goals = 5`, top-5 5-on-5 player $O_i$ rankings are dominated by 6–8 goal depth players with wide cluster CIs (`[0.003, 0.080]`). Raising the display threshold to `n >= 25` stabilizes rankings and reveals clear positional separation.
5. **Statsyuk Compatibility & Clock Precision:** Statsyuk (`statsyuk-24aad466db6c-compat-v1`) was accepted as-is (Step 3 skipped by decision); its observed-shot training table mixes blocked shots and excludes missed shots, and `is_forward` has `0` splits across all 583 trees. PBP timestamps carry $\pm 1.0\text{ s}$ clock uncertainty relative to 10 Hz sprite frames (`8,457` ambiguous boundary anchors cleanly excluded at `H = 1.0 s`).

---

## 3. Most Valuable Next Data Acquisition

**Representative Non-Goal NHL 10 Hz Tracking Clips** (random/stratified possession windows covering missed shots, saves, blocked shots, turnovers, and zone clears without conditioning on a goal outcome).

- **Why this single dataset unlocks the biggest step-change:**
  1. Re-calibrates Stage 1 $P(\text{shot in } H)$ from goal-buildup-conditioned odds to true all-play shot-generation probabilities.
  2. Enables true tracking-aware xG (conditioning shot quality on defender and goalie positions) and honest per-60 offensive/defensive player impact.
  3. Allows empirical calibration of TTI ice-control parameters against real pass completions and interceptions.

---

## 4. Consolidated Model & Data Card

| Component | Artifact / Provenance | Verified Metrics & Runtime |
| --- | --- | --- |
| **Shot Quality (Step 1 & 4)** | Statsyuk XGBoost (`24aad466db6c`, exported UBJSON `statsyuk-24aad466db6c-compat-v1`) + vectorized `HypotheticalXGScorer` (`neutral_marginalized`, 5-shot-type weights from `n=1,707` source shots) | Parity `atol=1e-12` on 570 observed shots; 5-ft OZ grid (`219` cells) in `15 ms`; `x_att < 0` and behind-net `x_att > 89` masked |
| **NHL Data Foundation (Step 2 & Scaling)** | Zenodo `10.5281/zenodo.21608977` + `nhl-tracking-pipeline` (`804c8ce2`) via vectorized `scale.py` (`normalize_tracking_fast` **250×** faster, `audit_goals_fast` **15×** faster, 0 parity mismatches) | `1,312` games, `7,901` goals (`5,844 ready` / `74.0%`), `14.29M` tracking rows, `156,114` non-shootout attempts, median puck-PBP error `1.94 ft`, `38.9 min` build, `294.4 MB` analysis Parquet |
| **Motion & Ice Control (Step 5)** | Strictly causal trailing linear velocity filter (`0.3 s` window, gap resets `dt > 0.25 s`) + 5-ft masked `RinkGrid` + TTI (`goalie_policy="exclude"`) | `100%` convergence (`max residual 9.8e-5`), `17.8 ms/frame`, 5-ft vs. 2-ft OZ diff `0.0025`, `0` cell disagreements with Step 4 |
| **Spatial Baseline (Step 6)** | `compute_frame_spatial_baseline` over `shootable_oz`, `slot`, `home_plate` | Exact player-to-team additivity (`max err 8.3e-17`); $B_A$ vs $\bar{q}_A$ `r = -0.043` |
| **Opportunity Model (Step 7a & 7b)** | Geometric heuristic (`heuristic.py`) + Factorized/Unified Logit & XGBoost (`model.py`), 37 causal candidate + 16 frame features, chronological 60/20/20 game splits | Full-season `H = 2.0 s` (`19.6 min` train+eval): `factorized_tree` Top-1 `50.8%`, MRR `0.700`, Cond LL `1.179`, Occ ECE `0.0069` |
| **Attribution & Counterfactuals (Step 8)** | Trapezoidal duration-normalized buildup (`buildup.py`) + frozen movement, defender removal & repositioning (`counterfactuals.py`) | Exact additivity across line changes (`max err 5.6e-17`); `2s` vs `5s` rho `0.939` |
| **Honest Aggregation (Step 9)** | `aggregate_teams` & `aggregate_players` (`1 goal = 1 obs`, 6 strata, separated tenures, 500-rep game-cluster bootstrap 95% CIs) | Full season (`4m 51s`): `440` team-stratum rows, `8,363` player-tenure rows, `100%` common-complete across `5,844` ready goals |
| **Delivery & CI (Step 10)** | Offline HTML5/Canvas `outputs/explorer/index.html` (`2.93 MB`, `16.6 s` build) + `.github/workflows/ci.yml` + pure-synthetic `tests/test_ci_smoke.py` | Zero paid services or extra UI packages; full test suite and Ruff clean |
