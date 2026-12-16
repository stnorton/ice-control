# Collider-Bias & Play-Context Weighting Feasibility Investigation (2024–25 5v5)

## 1. Executive Summary & Feasibility Verdict

**Verdict: Feasible with caveats.**

Goal-only tracking samples suffer from severe **collider / outcome selection bias**: conditioning on `Goal == 1` restricts observations to high-danger plays (~10.5 ft closer to the net, +14.5 percentage points higher slot share, +9.4 pp higher rebound share, and +0.078 higher Statsyuk `xg_obs` than the true all-play `5v5_goalies` shot population).

Testing four candidate reweighting estimators across the full 2024–25 NHL regular season (**93,805** finite-xG `5v5_goalies` source shots out of 94,759 `shot-on-goal` / `blocked-shot` / `goal` events; **3,849** usable `5v5_goalies` ready tracked goals out of 3,852) demonstrates:

1. **Observable play-context bias is substantially removable:**
   - **Post-Stratified `PS_team_own_dist5`** (`close_settled`, `close_rush_reb`, `mid_settled`, `mid_rush_reb`, `perim_all` — 0 empty team cells out of 160) cuts 5v5 `goals_against` MAE on `shot_distance` by **82.6%** (10.47 → 1.82 ft), `in_slot` by **76.9%** (0.145 → 0.034), and `rebound_rate` by **89.1%** (0.094 → 0.010), while retaining high effective sample size (**median team ESS = 81.8**, min = 35.7, 100% of teams ≥ 30). With within-replicate PS re-calibration (`ps_cluster_bootstrap_ci`), `shot_distance` CI width actually *shrinks* to **0.70×** (since between-stratum distance variance is removed), and team `B_attack_shootable_oz` CI width increases by only **1.18×**.
   - **Trimmed Hajek IPW (`IPW_c0.02` / `IPW_c0.03`)** (`w_g = 1 / clip(xg_obs, c, 1.0)`) cuts 5v5 `goals_against` MAE on `shot_distance` by **78.2%** (`c=0.02`) / **72.4%** (`c=0.03`), `in_slot` by **65.0%** / **64.4%**, `rebound_rate` by **70.3%** / **74.0%**, and `xg_obs` by **84.8%** / **76.4%**, with **100% of teams ≥ 30 ESS** (median ESS **59.9** at `c=0.02`, **70.0** at `c=0.03`) and `shot_distance` CI inflation **1.81×** / **1.63×** (**1.20×** on `B_attack_shootable_oz` at `c=0.03`).
2. **Unobservable tracking-only collider bias remains non-identifiable:**
   No PBP-derived propensity score can adjust for tracking-only features (open passing lanes, screens, blown slot coverage) that increase $P(\text{Goal}=1 \mid X_{\text{shot}}, M_{\text{tracking}})$ beyond $P(\text{Goal}=1 \mid X_{\text{shot}})$. Weighted goal metrics must therefore be labeled as **play-context-reweighted goal-buildup estimates**, never true all-play tracking averages.

---

## 2. Data Scope & Cohort Audit (`5v5_goalies`)

- **All-play source population** (`data/nhl/season-20242025/analysis/shot_attempts.parquet`):
  - Total rows: **156,114** (all strengths).
  - `5v5_goalies` source events (`shot-on-goal`, `blocked-shot`, `goal`): **94,759** rows (**5,226** goals).
  - Finite Statsyuk `xg_obs` (`xg_status == "ok"`): **93,805** shots (**5,223** goals; 954 excluded due to `nonfinite_features`, primarily zero-second prior event intervals).
  - League 5v5 `xg_obs` mean = **0.0593**, empirical goal rate = **0.0557**, league calibration ratio $\bar{r} = \sum G / \sum \text{xG} = \mathbf{0.9390}$.
- **Tracked ready goal cohort** (`outputs/aggregation_season/goal_release_metrics.parquet` + `goal_audit.parquet`):
  - Ready goals across all situations: **5,844**.
  - `5v5_goalies` ready goals: **3,852** (**3,849** with finite `xg_obs`; 3 excluded due to `zero_prior_interval`).
- **On-ice player exposure cohort** (`data/nhl/season-20242025/analysis/release_roster_audit.parquet` + `rosters.parquet`):
  - **1,903** skater-team-role stints (`935` `attacking_buildup`, `968` `defending_buildup`, excluding goalies and `shift_membership == "outside"`).

---

## 3. Candidate Estimators Evaluated

1. **Estimator 1 — Trimmed Hajek IPW:**
   $$w_g = \frac{1}{\operatorname{clip}(\text{xg\_obs}_g, c, 1.0)}, \quad \hat{\mu}_{\text{IPW}} = \frac{\sum_g w_g M_g}{\sum_g w_g}, \quad c \in \{10^{-4}, 0.01, 0.02, 0.03, 0.05\}.$$
2. **Estimator 2 — Team/Goalie-Adjusted Empirical-Bayes Propensity IPW (`IPW_team_adj`):**
   $$\hat{\alpha}_t = \frac{G_t + k_{\text{xg}} \cdot \bar{r}}{\sum \text{xG}_t + k_{\text{xg}}}, \quad k_{\text{xg}} = 50, \quad w_{g,t} = \frac{1}{\operatorname{clip}(\hat{\alpha}_t \cdot \text{xg\_obs}_g, c, 0.99)}.$$
3. **Estimator 3 — Post-Stratified Play-Context Standardization (`PS_team_own` & `PS_league_std`):**
   - Primary 5-stratum partition (`dist_rush_collapsed`): `close_settled` ($\le 15\text{ ft}$), `close_rush_reb`, `mid_settled` ($15\text{–}35\text{ ft}$), `mid_rush_reb`, and `perim_all` ($> 35\text{ ft}$). This achieves **0 zero-count team cells out of 160** for both `goals_against` and `goals_for` (minimum cell count = 2), unlike finer 10–12 cell splits or `xg_rush_collapsed` (where `Q1–Q2` contains very few perimeter goals).
   - `PS_team_own`: reweights team $t$'s tracked goals to team $t$'s own all-play 5v5 shot-context distribution $\pi_{t, c}$.
   - `PS_league_std`: reweights every team's tracked goals to the common league-average 5v5 shot-context distribution $\pi_{\text{league}, c}$.
4. **Estimator 4 — Exposure-Coupled Volume Index:**
   $$\text{Exposure Index}_t = \left(\frac{\text{All-Play 5v5 Shots}_t}{\text{Games}_t}\right) \times \hat{M}_{t,\text{weighted}}.$$

---

## 4. Ground-Truth Validation on Known 5v5 PBP Variables

Across all 32 NHL teams (`goals_against`, $n_{\text{teams}} = 32$), comparing goal-sample estimates against the exact all-play 5v5 ground truth across 93,805 shots:

| Estimator (`goals_against`) | Med ESS | Min ESS | Teams $\ge 30$ | CI Infl. | `shot_distance` MAE (ft) | `in_slot` MAE | `rebound_rate` MAE | `xg_obs` MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Raw_unweighted` | 116.0 | 90.0 | 100% | 1.00× | 10.47 (0%) | 0.145 (0%) | 0.094 (0%) | 0.0781 (0%) |
| `IPW_c0.0001` | 34.3 | 20.9 | 71.9% | 2.11× | 2.59 (-75.3%) | 0.048 (-66.8%) | 0.036 (-61.8%) | 0.0065 (-91.7%) |
| `IPW_c0.01` | 44.8 | 33.9 | 100% | 2.13× | 2.42 (-76.9%) | 0.052 (-64.4%) | 0.033 (-64.4%) | 0.0067 (-91.4%) |
| `IPW_c0.02` | 59.9 | 47.1 | 100% | 1.81× | 2.28 (-78.2%) | 0.051 (-65.0%) | 0.028 (-70.3%) | 0.0118 (-84.8%) |
| `IPW_c0.03` | 70.0 | 55.5 | 100% | 1.63× | 2.89 (-72.4%) | 0.052 (-64.4%) | 0.024 (-74.0%) | 0.0184 (-76.4%) |
| `IPW_team_adj_c0.03` | 72.4 | 60.2 | 100% | 1.60× | 3.12 (-70.2%) | 0.053 (-63.7%) | 0.024 (-74.1%) | 0.0197 (-74.7%) |
| `IPW_c0.05` | 84.8 | 66.7 | 100% | 1.37× | 4.67 (-55.4%) | 0.056 (-61.5%) | 0.022 (-76.3%) | 0.0294 (-62.3%) |
| `PS_team_own_dist5` | **81.8** | 35.7 | 100% | **0.70×** | **1.82 (-82.6%)** | **0.034 (-76.9%)** | **0.010 (-89.1%)** | 0.0423 (-45.8%) |
| `PS_team_own_xg5` | 35.8 | 6.7 | 78.1% | 2.15× | 3.05 (-70.9%) | 0.066 (-54.7%) | 0.021 (-77.2%) | **0.0063 (-91.9%)** |

Key observations:
- **Post-stratification bootstrap re-calibration (`ps_cluster_bootstrap_ci`):** Treating post-stratification weights as fixed inside a cluster bootstrap adds spurious between-stratum sample-composition variance (yielding a conservative `1.46×` CI width ratio on `shot_distance`). Re-calibrating stratum means and target shares inside each cluster replicate eliminates that artificial variance (`0.70×` on `shot_distance`, because distance defines the strata; `1.18×` on `B_attack_shootable_oz`).
- **`goals_for` mirrors `goals_against` closely:** `IPW_c0.02` cuts `shot_distance` MAE by **80.0%** (median ESS = 61.5, CI infl = 1.86×), `IPW_c0.03` by **72.2%** (median ESS = 72.2, CI infl = 1.64×), and `PS_team_own_dist5` by **82.6%** (median ESS = 84.0, CI infl = 1.18× on `B_attack_shootable_oz`).
- **Note on `rush_rate`:** In 5v5 all-play shots, `rush_proxy` is rare (~1.9% overall) and slightly *lower* on raw goals (signed bias `-0.0098` for GA). Reweighting shifts this slightly (`-0.0134` at `c=0.03`), changing MAE from 0.0122 to 0.0141 (~0.2 pp).
- **Why `PS_team_own_dist5` leaves residual `xg_obs` bias (0.0423) while `IPW` cuts it 76–85%:** Within the 15-ft `close` and 15–35 ft `mid` zones, goals still cluster on higher-xG sub-locations (crease/slot center vs. wide angles), which continuous `1 / xg_obs` IPW corrects while coarse 5-cell distance strata do not. Conversely, `PS_team_own_xg5` hits sparse cells (min ESS = 6.7). Thus `IPW_c0.02`/`IPW_c0.03` and `PS_team_own_dist5` represent complementary bias-variance operating points.

---

## 5. Team & Player Tracking Metrics, GSAx Collider Check, and Correlations

### 5.1 Why Scalar Team/Goalie Adjustment (`IPW_team_adj`) Cancels Within-Team and Shifts Clipping
Under within-team Hajek normalization:
$$\hat{\mu}_t = \frac{\sum_{g \in t} \frac{1}{\operatorname{clip}(\hat{\alpha}_t p_g, c, 0.99)} M_g}{\sum_{g \in t} \frac{1}{\operatorname{clip}(\hat{\alpha}_t p_g, c, 0.99)}},$$
**any** team-level scalar multiplier $\hat{\alpha}_t$ cancels identically inside within-team Hajek ratios unless the propensity model includes a **team $\times$ shot-context interaction** $\alpha_t(X)$ (which `PS_team_own` captures across 5 strata, whereas scalar `IPW_team_adj` cannot).

It only alters weights on observations pushed across the clipping boundary $[c, 0.99]$ (e.g., WPG with $\text{GSAx} = +39.4$, $\hat{\alpha}_{\text{WPG}} = 0.796$). This explains why `IPW_team_adj_c0.03` produced nearly identical `B_attack` estimates (max absolute difference **$8.4 \times 10^{-5}$** vs. `IPW_c0.03`), yet slightly worse `shot_distance` MAE (`2.89 -> 3.12 ft`) and higher median ESS (`70.0 -> 72.4`): because the league calibration factor $\bar{r} = 0.939 < 1$ shrinks $\hat{\alpha}_t p_g$ below `c = 0.03` for typical teams, effectively raising the unclipped threshold to `c / \hat{\alpha}_t`, clipping more low-xG perimeter shots, tightening weight variance, and reintroducing slight distance bias. Note also that we evaluated grouped-team $\hat{\alpha}_t$ within team-role cohorts rather than opponent-goalie $\hat{\alpha}_{t_{\text{opp}}}$ across games (where $\alpha_{t_{\text{opp}}}$ would vary across observations and not cancel).

### 5.2 Rank Stability & Correlations with All-Play `xGA/g`, `GA/g`, and `GSAx`
- **Rank preservation vs. raw tracking metrics (`5v5_goalies`):**
  - `goals_against` `B_attack_shootable_oz`: Spearman $\rho = 0.820$ (`IPW_c03`), $0.780$ (`IPW_c02`), $0.853$ (`PS_team_own`), $0.847$ (`PS_league_std`).
  - `goals_for` `B_attack_shootable_oz`: Spearman $\rho = 0.787$ (`IPW_c03`), $0.809$ (`PS_team_own`), $0.825$ (`PS_league_std`).
- **Correlation with all-play 5v5 `xGA/g` (`goals_against`):**
  - Raw `B_attack_shootable_oz`: $\rho = +0.388$ ($p = 0.028$).
  - `PS_team_own` `B_attack_shootable_oz`: $\rho = +0.430$ ($p = 0.014$).
  - `IPW_c03` `B_attack_shootable_oz`: $\rho = +0.390$ ($p = 0.027$), while reducing the residual `GSAx` correlation from $\rho = -0.114$ (raw) to $\rho = -0.020$.
  - **Exposure-coupled volume index (`shots_per_game * weighted_B_attack`)**: achieves $\rho = +0.794$ (`IPW_c03`, $p = 6.0 \times 10^{-8}$) and $\rho = +0.813$ (`PS_team_own`, $p = 1.5 \times 10^{-8}$) against all-play `xGA/g` (compared to $\rho = +0.712$ for `shots_per_game` alone).
- **Player-level on-ice weighting (`1,903` skater-team-role stints):**
  - For skaters, we evaluate `IPW_c03` alongside a coarse 5-stratum global IPW estimator **`ipw_stratum5`** ($w_g = \pi_{\text{league}, c(g)} / p_{\text{league-goals}, c(g)} \propto 1 / P(G=1 \mid C=c(g))$, estimating each player's own all-play shot-context mix while avoiding sparse-cell weight blowup on small-sample stints).
  - Only **39.7%** of stints (**755 / 1,903**) meet `n_goals >= 10` AND `ESS >= 15` under both `IPW_c03` and `ipw_stratum5` (median ESS across all stints is only **12.1** for `IPW_c03` and **13.5** for `ipw_stratum5`). Among supported stints, rank correlation with raw on-ice `B_attack` is $\rho = 0.804$ (`attacking_buildup`) and $\rho = 0.756$ (`defending_buildup`) for `IPW_c03` ($\rho = 0.843$ and $0.816$ for `ipw_stratum5`).

![Collider Weighting Diagnostics](../outputs/collider_weighting/ipw_diagnostics.png)

---

## 6. Irreducible Identifiability Boundary (Mathematical Proof)

Let $S = 1$ denote a 5v5 shot attempt, $G \in \{0, 1\}$ denote whether that shot resulted in a goal, $X_{\text{shot}}$ denote observable PBP coordinates/context (used by Statsyuk to estimate $p(X) = P(G = 1 \mid X, S=1)$), and $M_{\text{track}}$ denote pre-release tracking metrics (`B_attack`, `O_attack`, passing lanes, screen/coverage geometry).

By Bayes' rule, the goal-conditioned expectation $\mathbb{E}[M_{\text{track}} \mid G=1, S=1]$ relates to the all-shot expectation $\mathbb{E}[M_{\text{track}} \mid S=1]$ via the Horvitz–Thompson identity:
$$\mathbb{E}\!\left[\frac{G}{P(G=1 \mid X, M_{\text{track}}, S=1)}\, M_{\text{track}} \;\middle|\; S=1\right] = \mathbb{E}[M_{\text{track}} \mid S=1].$$

If we only observe PBP propensity $p(X) = P(G=1 \mid X, S=1)$ and weight by $w(X) = 1 / p(X)$, the weighted expectation over goals equals:
$$\frac{\mathbb{E}\!\left[\frac{G}{p(X)} M_{\text{track}} \;\middle|\; S=1\right]}{\mathbb{E}\!\left[\frac{G}{p(X)} \;\middle|\; S=1\right]} = \mathbb{E}\!\left[\frac{P(G=1 \mid X, M_{\text{track}}, S=1)}{P(G=1 \mid X, S=1)}\, M_{\text{track}} \;\middle|\; S=1\right] = \mathbb{E}[M_{\text{track}} \mid S=1] + \mathbb{E}\!\left[\operatorname{Cov}\!\left(\frac{P(G=1 \mid X, M_{\text{track}})}{P(G=1 \mid X)},\, M_{\text{track}} \;\middle|\; X, S=1\right)\right].$$

Therefore:
1. **What IPW / Post-Stratification CAN fix:** All selection bias mediated by $X_{\text{shot}}$ (shot distance, angle, slot vs. perimeter mix, rebound/rush rate, and team-level overall conversion rate differences).
2. **What NO weighting of goal-only tracking can fix:** Whenever pre-release spatial control $M_{\text{track}}$ raises goal probability *within* fixed PBP coordinates $X$ (e.g., an open cross-ice seam or blown defensive coverage at the exact same `(x, y)` shot coordinate), the conditional covariance term above is strictly non-zero and **unidentifiable without non-goal tracking frames** (verified in `tests/test_collider_weighting.py::test_unobservable_collider_negative_control`).

---

## 7. Recommendation for the Goal Explorer Dashboard

1. **Team 5v5 View (Primary Recommendation):**
   - Provide **`PS_team_own_dist5`** (lowest variance, `0.70×` distance CI width and `1.18×` `B_attack` CI inflation, median ESS = 81.8, 0 empty team cells) and **`IPW_c03`** (best continuous xG correction, 72–76% bias reduction, median ESS = 70.0, 100% teams $\ge 30$ ESS) as **"Play-Context Reweighted (5v5)"** columns estimating each team's own all-play context expectation alongside raw goal-buildup metrics, plus **`exposure_coupled_B_oz`** (`shots_per_game × weighted_B_attack`) for volume-scaled defensive/offensive danger.
   - Optionally expose **`PS_league_std`** (team-level direct standardization to $\pi_{\text{league}}$) as a companion "League-Standardized Context" view for head-to-head team comparisons free of team-specific shot-mix differences (note: `PS_league_std` is excluded from the Section 4 team-own PBP ground-truth validation because its target estimand is the *league* shot-context mix, not team $t$'s own shot-context mix).
2. **Player View Guardrail:** Because 60.3% of player-team-role stints fall below `ESS >= 15` (median ESS = 12.1 for `IPW_c03`, 13.5 for `ipw_stratum5`), only display weighted player estimates (`IPW_c03` and `ipw_stratum5`) when `meets_ess_support == True` (`n_goals >= 10` and `ESS >= 15`) and keep raw `observed_goal_buildup` counts prominent.
3. **Mandatory Label:** Label all weighted outputs explicitly as *"Play-Context-Reweighted Goal Buildups (PBP-Adjusted, Non-Goal Tracking Unobserved)"*.
