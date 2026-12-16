# Technical & Statistical Reference Guide: NHL xGoal Control

This formal reference guide mirrors **Tab 6 (Technical & Statistical Reference)** of the interactive Goal Explorer (`outputs/explorer/index.html`), detailing the exact mathematical definitions, domains, denominators, invariants, and advanced leaderboard column specifications for every metric family in the NHL xGoal Control framework.

---

## 1. Shot-Quality Family (Statsyuk xG & Surface $q$)

- **Observed Shot Quality ($\text{xg\_obs}$):**
  - *Source / Provenance:* Statsyuk 583-tree **XGBoost** ensemble (`statsyuk-24aad466db6c-compat-v1`, **not** a linear logistic regression), trained on a mixed source table of `shot-on-goal`, `blocked-shot`, and `goal` events (with **no** `missed-shot` events).
  - *Domain & Calibration:* $\text{xg\_obs} \in [0.0, 1.0]$. On the 2024–25 `5v5_goalies` Statsyuk source population (`93,805` finite-xG shots), the calibration ratio is $\sum G / \sum \text{xG} = 0.939$ (`5,223 / 5,562.4`; league mean $\text{xg\_obs} = 0.0593$ vs. empirical goal rate $0.0557$). On 2026–27 (509 games so far, `33,565` finite-xG 5v5 source shots), the calibration ratio is `0.969` (`2,096 / 2,162.5`).
  - *Model Form:*
    $$\text{xg\_obs} = \sigma\!\left(\text{base\_margin} + \sum_{m=1}^{583} f_m(X_{\text{shot}})\right)$$
    where $\sigma(\cdot)$ is the logistic sigmoid applied to the boosted tree log-odds sum over observable PBP shot features $X_{\text{shot}}$ (distance to net, shot angle, pre-shot movement, and shot type). Shots originating behind the goal line ($x_{\text{att}} > 89$) or in the defensive half ($x_{\text{att}} < 0$) are masked/flagged.
- **Hypothetical Player-Position Quality ($q_i(t)$) & Spatial Surface ($q(z)$):**
  - Counterfactual shot quality $q_i(t) \in (0, 1)$ if attacker $i$ shoots immediately from tracking coordinates $(x_i(t), y_i(t))$ using `HypotheticalXGScorer` (`neutral_marginalized`) and player $i$'s position code.
  - On the 5-ft offensive-zone grid $z \in R_{\text{OZ}}$ (`common_forward` position encoding, empirical shot-type weights $w_s$), prediction-level marginalization preserves non-linear tree interactions across shot types:
    $$q(z) = \sum_{s} w_s \cdot \hat{p}(z, s), \qquad s \in \{\text{wrist}, \text{snap}, \text{slap}, \text{backhand}, \text{tip}, \dots\}.$$

---

## 2. Motion & Spatial Control Family (TTI)

- **Strictly Causal Trailing Velocity:**
  $$\vec{v}_i(t) = \frac{\vec{r}_i(t) - \vec{r}_i(t - \Delta t)}{\Delta t}$$
  estimated at pre-release frames $t \le 0$ using trailing weighted linear regression over a strictly causal $0.3\text{-s}$ window with gap resets whenever $\Delta t > 0.25\text{ s}$ (zero future frames used).
- **Open-Ice Time-to-Ice ($C_i(z, t)$) — Time-Integrated Intercept Hazard (`goalie_policy="exclude"`):**
  - *Reaction-Coast Position (ft):* $p_{\text{react}, i} = p_i + v_i \tau_{\text{react}}$ ($\tau_{\text{react}} = 0.35\text{ s}$).
  - *Skater & Puck Arrival Times (s):*
    $$T_i(z) = \tau_{\text{react}} + \frac{\|z - p_{\text{react}, i}\|}{v_{\max}} \quad (v_{\max} = 28\text{ ft/s}), \qquad T_{\text{puck}}(z) = \frac{\|z - p_{\text{puck}}\|}{v_{\text{puck}}} \quad (v_{\text{puck}} = 65\text{ ft/s}).$$
  - *Logistic Intercept CDF:*
    $$f_i(T, z) = \left[1 + \exp\!\left(-\frac{\pi}{\sqrt{3}\,\sigma}\big(T - T_i(z)\big)\right)\right]^{-1} \quad (\sigma = 0.45\text{ s}).$$
  - *Time-Integrated Hazard Accumulation:* Integrating forward from $T = T_{\text{puck}}(z)$ in steps $\Delta t = 0.05\text{ s}$ with hazard rate $\lambda = 4.3\text{ s}^{-1}$ and remaining unclaimed probability $p_{\text{rem}}(T, z) = \max\!\big(0,\, 1 - \sum_j C_j(T, z)\big)$:
    $$\Delta C_i(z) = p_{\text{rem}}(T, z)\, f_i(T, z)\, \lambda\, \Delta t, \qquad C_A(z, t) = \sum_{i \in A} C_i(z, t)$$
    with proportional overshoot scaling and goalies excluded (`goalie_policy="exclude"`, avoiding double-counting goaltending already embedded in Statsyuk xG), ensuring exact partition of unity $\sum_i C_i(z) + p_{\text{res}}(z) = 1$.

---

## 3. Weighted Value & Spatial Baseline Family ($C_A \cdot q, B_A, \bar{q}_A, S_A, B_i$)

- **Cell-Level Weighted Value ($V_A(z, t) = C_A(z, t) \cdot q(z)$) — Default Goal-Analysis Surface:** Multiplies dynamic attacking ice control $C_A(z, t)$ by static hypothetical shot quality $q(z)$ at every 5-ft offensive-zone cell. Unweighted $C_A(z, t)$ naturally concentrates along the perimeter/blue line because defenses pack 4–5 skaters into the slot; multiplying by $q(z)$ down-weights harmless perimeter control ($0.95 \times 0.015 \approx 0.014$) and spotlights dangerous interior ice pried open by the offense ($0.45 \times 0.25 \approx 0.113$).
- **Shootable Offensive Zone Grid ($R_{\text{OZ}}$):** Masked 5-ft grid covering the shootable offensive zone (`219` cells inside the rounded rink with $x_{\text{att}} \in [25, 89]\text{ ft}$, each of area $a(z) = 25\text{ ft}^2$). Secondary regions: Statsyuk slot (`in_slot`) and `home_plate`.
- **Fixed-Region Valuable-Space Amount ($B_A$, fixed-region denominator):**
  $$B_A(t) = \frac{\sum_{z \in R} a(z)\, C_A(z, t)\, q(z)}{\sum_{z \in R} a(z)} = \sum_{i \in A} B_i(t).$$
- **Controlled-Area Average Quality ($\bar{q}_A$, `avg_q_controlled`):**
  $$\bar{q}_A(t) = \frac{B_A(t)}{\bar{C}_A(t)} = \frac{\sum_{z \in R} a(z)\, C_A(z, t)\, q(z)}{\sum_{z \in R} a(z)\, C_A(z, t)} \quad (\text{NaN if } \sum_{z \in R} a(z)\, C_A(z, t) = 0).$$
  Orthogonal to $B_A$ under TTI (`Spearman r = -0.043` on pilot goals: power plays dominate $B_A$, compact 5v5/SH rushes dominate $\bar{q}_A$).
- **Danger Share ($S_A$) & Additive Player Shares ($B_i$):**
  $$S_A(t) = \frac{\sum_{z \in R} a(z)\, C_A(z, t)\, q(z)}{\sum_{z \in R} a(z)\, \big(C_A(z, t) + C_D(z, t)\big)\, q(z)}, \qquad B_i(t) = \frac{\sum_{z \in R} a(z)\, C_i(z, t)\, q(z)}{\sum_{z \in R} a(z)}.$$
  *(Defending sign convention: Team `goals_against` $B_A$ measures attacking danger allowed, where **lower is better**; individual defender `defending_buildup` $B_i$ measures opponent danger controlled/denied by defender $i$, where **higher is better**.)*

---

## 4. Opportunity Family ($F_i^{\text{heur}}$, 5-Fold OOF ML $F_i^{\text{ML}}$, $O_A$, $O_i$, $O_i^{\text{share}}$)

- **Heuristic Access Probability ($F_i^{\text{heur}}$):** Deterministic geometric baseline (`src/ice_control/opportunity/heuristic.py`) separating puck-carrier shot feasibility from off-puck receiver pass-distance decay, passing-lane clearance, shot-lane clearance, and defender marking pressure, normalized against a possession-state-dependent outside option $a_0$:
  $$F_i^{\text{heur}}(t) = \frac{a_i(t)}{a_0(t) + \sum_{k \in \text{att}} a_k(t)}, \qquad \sum_{i \in \text{att}} F_i^{\text{heur}}(t) + F_{\text{other/no-shot}}^{\text{heur}}(t) = 1.$$
- **5-Fold Game-Grouped OOF `factorized_tree` ($F_i^{\text{ML}}$):** XGBoost trained strictly out-of-fold by game at horizon $H = 2.0\text{ s}$ (37 causal candidate features + 16 frame features over `5,842` clean goals / `93,293` anchors in 2024–25):
  $$F_i^{\text{ML}}(t) = P(\text{attack\_shot in } H \mid \text{frame}) \cdot P(\text{shooter} = i \mid \text{attack\_shot}, \text{frame})$$
  with exact probability conservation $\sum_{i \in \text{att}} F_i^{\text{ML}}(t) + P(\text{opp\_shot} \mid \text{frame}) + P(\text{no\_shot} \mid \text{frame}) = 1$.
  - *2024–25 5-Fold OOF Benchmarks ($H = 2.0\text{ s}$):* `oof_cond_log_loss = 1.189`, `oof_top1 = 49.3%`, `oof_mrr = 0.691`, `oof_joint_log_loss = 0.809`, `oof_shot_occ_ece = 0.0085`, `oof_F_i_ece = 0.0035`.
- **Player Opportunity ($O_i$), Team Opportunity ($O_A$), & Finisher Share ($O_i^{\text{share}}$):**
  $$O_i(t) = F_i(t) \cdot q_i(t), \qquad O_A(t) = \sum_{i \in \text{att}} O_i(t), \qquad O_{i,\text{share}}(t) = \frac{O_i(t)}{O_A(t)}.$$

---

## 5. Attribution & Non-Causal Counterfactuals

- **Trapezoidal Integration & Duration-Normalized Mean:** Over pre-release buildup $[-W, 0]$ (default $W = 5.0\text{ s}$ at $0.5\text{ s}$ cadence, zero-padded on the shared goal grid across line changes to preserve exact additivity):
  $$I_i = \int_{t_{\min}}^{t_{\max}} M_i(t)\, dt, \qquad \bar{M}_i = \frac{I_i}{t_{\max} - t_{\min}}, \qquad \sum_{i \in \text{att}} \bar{M}_i = \bar{M}_{\text{team}}.$$
- **Counterfactual Diagnostics (strictly non-causal, non-additive):**
  - *Attacker Frozen-Movement Spillover Identity:* Freezing attacker $i$ at $t_{\text{anchor}} = -2.0\text{ s}$ ($v_i = 0$) while holding all other players and the puck fixed at $t = 0$ satisfies $\Delta O_A = O_A^{\text{actual}} - O_A^{\text{frozen},i} = \Delta O_i^{\text{self}} + \Delta O_{-i}^{\text{spillover}}$.
  - *Defender Removal vs. Constant-Manpower Repositioning:* Compares deleting defender $d$ (`manpower_change_model_diagnostic_not_causal`) against moving defender $d$ to their $-2.0\text{ s}$ position (`constant_manpower_reposition_model_diagnostic_not_causal_non_additive`), isolating the ~2× manpower-reduction artifact in naive removal.

---

## 6. Honest Denominators, All-Play Context & Uncertainty

- **1-Goal = 1-Observation Rule:** Every team/player summary reports exact denominators (`all_goals_count`, `metric_usable_count`, `excluded_goals_count`, `coverage_fraction`) with zero silent imputation of missing tracking clips.
- **All-Play 5v5 Shift-Sweep Context:** Exact 5v5 TOI (`toi_5v5_min`) is swept across all `1,312` regular-season games in 2024–25 (`453,078` 5v5 stints, `99.99%` shot-shift match rate) and `509` games so far in 2026–27 (`170,420` stints, `99.97%` match rate):
  $$\text{GA}/60 = \frac{\text{GA}_{5\text{v}5} \times 3600}{\text{TOI}_{5\text{v}5,\text{sec}}}, \quad \text{GF}/60 = \frac{\text{GF}_{5\text{v}5} \times 3600}{\text{TOI}_{5\text{v}5,\text{sec}}}, \quad \text{GSAx} = \text{xGA}_{\text{PBP}} - \text{GA}_{5\text{v}5}, \quad \text{Finishing} = \text{GF}_{5\text{v}5} - \text{xGF}_{\text{PBP}}.$$
- **Game-Cluster & Calibrated Bootstrap:** Confidence intervals resample whole games $g$ with replacement (500 reps) via ratio-of-sums $(\sum S_g)/(\sum n_g)$ to respect within-game correlation. Calibrated post-stratification bootstrap (`ps_cluster_bootstrap_ci`) re-estimates stratum cell means and renormalizes target proportions inside every resampled cluster replicate, inflating raw CI widths by `~1.18×` (median) on `B_A`.

---

## 7. Collider Bias & Reweighting Identifiability Boundary

- **Why Goal-Conditioned Tracking Has Collider Bias:** Conditioning on scored goals ($G = 1$) selects on a collider downstream of both tracking geometry $M_{\text{tracking}}$ and shot/goalie luck $X_{\text{shot}}$.
- **Trimmed Hájek IPW (`IPW_c03`):** Using all `93,805` finite-xG 5v5 PBP shots (2024–25) as reference population:
  $$\hat{\mu}_{\text{IPW}} = \frac{\sum_g w_g M_g}{\sum_g w_g}, \qquad w_g = \frac{1}{\operatorname{clip}(\text{xg\_obs}_g, c, 1.0)} \quad (c = 0.03), \qquad \text{ESS} = \frac{\left(\sum_g w_g\right)^2}{\sum_g w_g^2}.$$
  (`IPW_c03` achieves median team $\text{ESS} = 70.0$, $100\%$ of teams $\ge 30$ ESS, and cuts 5v5 `goals_against` `shot_distance` MAE by `-72.4%` and `xg_obs` MAE by `-76.4%`.)
- **Post-Stratification & Exposure Coupling:**
  - `PS_team_own`: Post-stratifies across 5 distance/rush strata (`close_settled`, `close_rush_reb`, `mid_settled`, `mid_rush_reb`, `perim_all`; $0$ empty cells out of $160$) to match each team's own all-play 5v5 shot mix $\pi_{t,c}$ (cuts `shot_distance` MAE by `-82.6%`, median $\text{ESS} = 81.8$).
  - `PS_league_std`: Direct standardization of each team's tracked goals to the common league-average 5v5 shot-context mix $\pi_{\text{league}, c}$.
  - `exposure_coupled_B_oz`: Volume-scaled danger index defined as $\text{shots\_per\_game} \times B_A^{\text{weighted}}(\text{OZ})$ (Spearman $\rho = +0.813$ vs. all-play 5v5 `xGA/g` under `PS_team_own`).
  - Player-level `ipw_stratum5`: Global 5-stratum IPW ($w_g = \pi_{\text{league}, c(g)} / p_{\text{league-goals}, c(g)} \propto 1 / P(G = 1 \mid C = c(g))$) strictly gated on `n_goals >= 10` and `ESS >= 15`.
- **Exact Identifiability Boundary:** Reweighting recovers true all-play averages if and only if $M \perp G \mid X_{\text{shot}}$:
  $$\frac{\mathbb{E}\!\left[\frac{G}{p(X_{\text{shot}})} M \;\middle|\; S=1\right]}{\mathbb{E}\!\left[\frac{G}{p(X_{\text{shot}})} \;\middle|\; S=1\right]} - \mathbb{E}[M \mid S=1] = \mathbb{E}\!\left[\operatorname{Cov}\!\left(\frac{P(G=1 \mid X_{\text{shot}}, M)}{P(G=1 \mid X_{\text{shot}})},\, M \;\middle|\; X_{\text{shot}}, S=1\right)\right].$$
  Observable PBP reweighting removes ~72–83% of shot-distance bias and ~76–85% of `xg_obs` bias, but cannot observe unrecorded tracking-only confounders (e.g., blown coverage on a shot the goalie saved or shooter missed).

---

## 8. Executive 0–100 Relative Strength Composite Weights (5v5)

Implemented in `src/ice_control/aggregation/strength.py` on `5v5_goalies` (population SD `ddof=0`, renormalized weighted blend over finite terms, mapped to `0–100` empirical percentiles where **higher is always better**):

- **Team Pillars (32 NHL teams):**
  - `offense_pct`: $0.50\, z(\text{xGF}/60) + 0.50\, z(\text{exp\_coupled}_{\text{for}})$
  - `defense_pct`: $0.50\, [-z(\text{xGA}/60)] + 0.50\, [-z(\text{exp\_coupled}_{\text{against}})]$
  - `goaltending_pct`: $z(\text{GSAx})$
  - `finishing_pct`: $z(\text{GF} - \text{xGF})$
  - `overall_skater_pct`: $0.50\, \text{Offense}_z + 0.50\, \text{Defense}_z$
  - `overall_total_pct`: $0.40\, \text{Offense}_z + 0.40\, \text{Defense}_z + 0.15\, \text{Goaltending}_z + 0.05\, \text{Finishing}_z$
- **Skater Pillars (scored separately within Forwards `F` and Defensemen `D`; Empirical-Bayes shrinkage `k = 15`, `[-3.0, +3.0]` winsorization, and season-scaled qualification):**
  - `finishing_pct`: $0.50\, z(\text{ixG}/60) + 0.30\, z(O_i^{\text{ML,EB}}) + 0.20\, z(O_{i,\text{share}}^{\text{ML,EB}})$ (falls back to $0.60\, z(O_i^{\text{ML,EB}}) + 0.40\, z(O_{i,\text{share}}^{\text{ML,EB}})$ if `ixG/60` is unavailable, and to heuristic $O_i$ if ML is missing)
  - `play_driving_pct`: $0.40\, z(\text{On-Ice xGF}/60) + 0.35\, z(\text{On-Ice } O_A^{\text{ML,EB}}) + 0.25\, z(B_i^{\text{att,EB}})$
  - `defense_pct`: $0.50\, [-z(\text{On-Ice xGA}/60)] + 0.25\, [-z(\text{On-Ice } B_A^{\text{IPW(c=0.03),EB}})] + 0.25\, z(B_i^{\text{def,EB}})$
  - `overall_pct` (**Forwards `F`**): $0.35\, \text{Finishing}_z + 0.40\, \text{PlayDriving}_z + 0.25\, \text{Defense}_z$
  - `overall_pct` (**Defensemen `D`**): $0.10\, \text{Finishing}_z + 0.35\, \text{PlayDriving}_z + 0.55\, \text{Defense}_z$
  - *Empirical-Bayes Shrinkage & Winsorization:* Goal-conditioned tracking metrics are shrunk toward the position-group qualified-peer mean $\mu_{\text{prior}}$ via $(n \cdot x + 15\,\mu_{\text{prior}})/(n + 15)$ before z-scoring ($n = n_{\text{goals,for}}$ for attacking metrics, $n = n_{\text{goals,against}}$ for defending metrics); unconditional all-play 5v5 `ixG/60`, `xGF/60`, and `xGA/60` are unshrunk. Every component z-score and pillar z-score (`finishing_z`, `play_driving_z`, `defense_z`) is clipped to $[-3.0, +3.0]$ before combining into `overall_z`.
- **Confidence Tiers (Season-Scaled via $\text{season\_fraction} = \operatorname{clip}(\max \text{Team TOI}_{5\text{v}5} / 4000, 0.25, 1.0)$):**
  - *Skaters (Full Season, $\text{season\_fraction} = 1.0$):* `High` ($\text{TOI}_{5\text{v}5} \ge 500\text{ min}$, $n_{\text{goals,total}} \ge 40$, $n_{\text{GF}} \ge 12$, $n_{\text{GA}} \ge 12$), `Medium` ($\ge 300\text{ min}$, $\ge 25\text{ total}$, $\ge 8$ GF & $\ge 8$ GA; `is_qualified=True`), `Low` (below qualified gates down to $\ge 100\text{ min}$, mapped onto qualified peers via `np.searchsorted`). Partial seasons scale each threshold proportionally (e.g., `2026–27` uses `200m / 17g / 5` High, `125m / 11g / 3` Medium, `40m` minimum).
  - *Teams:* `High` (both roles meet min support & $\min\text{coverage} \ge 0.60$), `Medium` ($\ge 1$ role supported & $\min\text{coverage} \ge 0.40$), else `Low`.

---

## 9. Advanced Leaderboard & Diagnostics Column Reference (Tabs 3 & 4)

| Column / Estimator | Formula / Estimator | Population & Denominator | Support Gate | Sign Direction |
| :--- | :--- | :--- | :--- | :--- |
| `B_attack_shootable_oz` | $(1/\|R_{\text{OZ}}\|) \sum_{z \in R_{\text{OZ}}} C_A(z,t)\,q(z)$; buildup mean over $[t_0, 0]$ normalized by $\Delta t_{\text{obs}}$. | Goal-conditioned tracking clips; denominator = 219 shootable OZ 5-ft cells × usable goals. | Team: `>= 5` usable goals per role × stratum. | `goals_for`: Higher = more OZ threat. `goals_against`: **Lower = tighter**. |
| `avg_q_controlled` | $B_A(t) / \bar{C}_A(t)$, where $\bar{C}_A(t) = (1/\|R_{\text{OZ}}\|) \sum C_A(z,t)$ (NaN if $\bar{C}_A = 0$). | Goal-conditioned tracking clips; denominator = controlled OZ ice mass $\sum C_A(z,t)$. | Team: `>= 5` usable goals. | Higher = higher average shot danger per unit of controlled ice (compact rush/slot). |
| `B_attack_slot` | $(1/\|R_{\text{slot}}\|) \sum_{z \in R_{\text{slot}}} C_A(z,t)\,q(z)$ over Statsyuk `in_slot` cells. | Goal-conditioned tracking clips; denominator = slot cells × usable goals. | Team: `>= 5` usable goals. | `goals_for`: Higher = more inner-slot control. `goals_against`: **Lower = better**. |
| `C_attack_shootable_oz` | $(1/\|R_{\text{OZ}}\|) \sum_{z \in R_{\text{OZ}}} C_A(z,t)$ (unweighted attacking TTI ice control). | Goal-conditioned tracking clips; denominator = 219 OZ cells × usable goals. | Team: `>= 5` usable goals. | Higher = larger share of OZ ice reachable first (naturally perimeter-heavy). |
| `O_attack_ml` | $\sum_{i \in A} F_i^{\text{ML}}(t)\,q_i(t)$ from 5-fold game-grouped OOF `factorized_tree` ($H = 2.0\text{ s}$). | Goal-conditioned buildup clips (usable OOF frames); averaged per usable goal. | Team: `>= 5` usable goals. | `goals_for`: Higher = higher reachable 2s shot quality. `goals_against`: Lower = less allowed. |
| `F_attack_total_ml` | $\sum_{i \in A} F_i^{\text{ML}}(t) = P(\text{attack\_shot in } 2\text{s} \mid \text{frame})$ (Stage 1 OOF probability). | Goal-conditioned buildup clips; bounded in $[0, 1]$, averaged across usable goals. | Team: `>= 5` usable goals. | Higher = higher probability that an attacking shot occurs within $2.0\text{ s}$. |
| `O_i_ml` | $F_i^{\text{ML}}(t)\,q_i(t)$, duration-normalized over skater $i$'s pre-release buildup frames. | Skater-team-role buildup stints on `attacking_buildup`; denominator = skater usable goals. | Standard: `>= 3` goals; High-Support 5v5: `>= 25` goals & `>= 300m` TOI. | Higher = greater individual expected scoring chance in next $2.0\text{ s}$. |
| `O_i_ml_share` | $O_i^{\text{ML}} / O_A^{\text{ML}}$ (skater's share of on-ice attacking ML opportunity). | `attacking_buildup` stints with $O_A^{\text{ML}} > 0$; denominator = on-ice team ML opportunity. | Standard: `>= 3` goals; High-Support 5v5: `>= 25g` & `>= 300m`. | Higher = focal trigger/finisher on ice; lower = off-puck spacer or D-man role. |
| `on_ice_O_attack_ml` | Team $O_A^{\text{ML}} = \sum_{k \in A} O_k^{\text{ML}}$ while skater $i$ is on ice for attacking goals. | Skater-team-role `attacking_buildup`; averaged over goals with skater $i$ on ice. | Standard: `>= 3` goals; High-Support 5v5: `>= 25g` & `>= 300m`. | Higher = line/pairing generates higher total 2s shot quality when skater is on ice. |
| `B_i` (att vs. def) | $(1/\|R_{\text{OZ}}\|) \sum_{z \in R_{\text{OZ}}} C_i(z,t)\,q(z)$; sums exactly to $B_A$ over skaters on ice. | Skater-team-role buildup goals (`attacking_buildup` or `defending_buildup`). | Standard: `>= 3` goals; High-Support 5v5: `>= 25g` & `>= 300m`. | **Att:** Higher = more OZ danger created. **Def (SIGN FLIP):** **Higher = more OZ danger controlled/denied**. |
| `PS_team_own` | Post-stratified Hájek mean matching each team's 5-bin all-play shot-distance/rush mix $\pi_{t,c}$. | `5v5_goalies` ready goals with finite `xg_obs` reweighted to team's 5v5 PBP shot strata. | Team: `>= 5` usable goals (all 160 team-stratum cells populated). | Same direction as underlying $B_A$ (`goals_against`: **Lower = better**). |
| `IPW_c03` | Trimmed Hájek IPW mean: $(\sum w_g Y_g)/(\sum w_g)$ with $w_g = 1/\operatorname{clip}(\text{xg\_obs}_g, 0.03, 1)$. | `5v5_goalies` usable goals (or skater on-ice goals) with finite `xg_obs`. | Teams: 100% `ESS >= 30`; Skaters: `ESS >= 15` & `n >= 10`. | Same direction as underlying metric (`goals_against` / `on_ice_B_attack` def: **Lower = better**). |
| `PS_league_std` | Direct post-stratification standardizing every team to league-average 5-bin shot mix $\pi_{\text{league},c}$. | `5v5_goalies` ready goals with finite `xg_obs`; common league reference weights. | Team: `>= 5` usable goals per role. | Cross-team standardized comparison (`goals_against`: **Lower = better**). |
| `ipw_stratum5` | Global 5-stratum IPW: $w_g = \pi_{\text{league},c(g)} / p_{\text{goals},c(g)} \propto 1/P(G=1 \mid C=c)$. | Skater-team-role `5v5_goalies` on-ice goals (`on_ice_B_attack`, `on_ice_O_attack`). | `meets_ess_support`: `n_goals >= 10` & both `ESS >= 15`. | Attacking: Higher = better. Defending on-ice $B_A$: **Lower = tighter**. |
| `ESS` | Kish Effective Sample Size: $(\sum w_g)^2 / (\sum w_g^2)$. | Weighted goal sample under `PS_team_own`, `IPW_c03`, or `ipw_stratum5`. | Teams: target `ESS >= 30`; Skaters: gated at `ESS >= 15`. | **Higher = better** (less weight concentration / lower variance inflation). |
| `exposure_coupled_B_oz` | $(\text{All-Play 5v5 Shots / Game}) \times B_A^{\text{weighted}}(\text{OZ})$ (`ps_own`, `ipw_c03`, or `raw`). | `5v5_goalies` teams combining full-season PBP shot pace with reweighted OZ space. | Team: `5v5_goalies` support & finite `xg_obs`. | `goals_for`: Higher = stronger. `goals_against`: **Lower = better** ($\rho = +0.813$ vs. `xGA/g`). |
| `toi_5v5_min` | Total regular-season 5v5 shift-sweep minutes with both goalies in net ($\text{seconds} / 60$). | All-play 5v5 shift stints across every regular-season game (unconditional). | Strength table: `>= 100m`; Qualified / High-Support: `>= 300m`; High Conf: `>= 500m`. | Volume / sample-size denominator (higher = more reliable rate estimates). |
| `GA/60` | $(\text{GA}_{5\text{v}5} \times 3600) / \text{TOI}_{5\text{v}5,\text{sec}}$ (analogous for `GF/60`). | All-play 5v5 PBP goals & shift-sweep TOI (unconditional across all games). | All-play 5v5; skater high-support `>= 300m` TOI. | `GA/60`: **Lower = better**. `GF/60`: **Higher = better**. |
| `xGA/60` | $(\sum \text{xg\_obs}_{5\text{v}5} \times 3600) / \text{TOI}_{5\text{v}5,\text{sec}}$ over Statsyuk source shots (analogous for `xGF/60`). | All-play 5v5 finite-xG source shots (SOG + blocked + goals) & shift-sweep TOI. | All-play 5v5; skater high-support `>= 300m` TOI. | `xGA/60`: **Lower = better**. `xGF/60`: **Higher = better**. |
| `GSAx` | $\text{xGA}_{\text{PBP},5\text{v}5} - \text{GA}_{5\text{v}5}$ (for offense: $\text{Finishing} = \text{GF}_{5\text{v}5} - \text{xGF}_{\text{PBP},5\text{v}5}$). | All-play 5v5 finite-xG shots & goals across team or skater on-ice 5v5 minutes. | All-play 5v5 (volatile in small samples; interpret cautiously `< 40` GP). | **Higher (positive) = better** (goalie saved above expected / hot finishing). |
| `95% game-cluster CIs` | 500-rep bootstrap resampling whole games $g$ with replacement via ratio-of-sums $(\sum S_g)/(\sum n_g)$. | Raw tracking means ($B_A$, $O_A$, $B_i$, $O_i$) grouped by `game_id`. | Computed for all usable rows; narrowest when `n_games` is large. | Uncertainty band (2.5th–97.5th percentiles); overlapping CIs warn against over-ranking. |
| `calibrated PS bootstrap CIs` | 500-rep game-cluster bootstrap that recomputes cell means & renormalizes target proportions $\pi_c$ inside every replicate. | Reweighted team metrics (`PS_team_own`, `PS_league_std`) on `5v5_goalies`. | Team `5v5_goalies` with finite `xg_obs` (~`1.18×` median width vs. raw). | Honest uncertainty band accounting for both game clustering & stratum-weight variance. |
