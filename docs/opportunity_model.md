# Learned Opportunity Model ($F_i^{\text{ML}}$) & Expected-Goal Opportunity ($O_A^{\text{ML}}$)

> [!IMPORTANT]
> **Goal-Buildup Conditioning Notice:** All models in this report are trained and evaluated on pre-release frames extracted from observed goal buildup clips (`data/nhl/bench-100g-20242025`). Consequently, Stage 1 shot-occurrence probabilities $P(\text{attack\_shot in } H \mid \text{frame})$ and joint probabilities $F_i^{\text{ML}}$ are **conditioned on observed goal buildups** rather than unconditional all-play NHL exposure. Formulation A (Factorized) intentionally separates Stage 1 (which absorbs clip-truncation / buildup-selection bias and can later be recalibrated on non-goal all-play tracking) from Stage 2 (conditional shooter choice $P(\text{shooter}=i \mid \text{attack\_shot}, \text{frame})$).

---

## 1. Anti-Leakage & Horizon Labeling Design

Implemented in [`dataset.py`](file:///c:/Users/Sean/Documents/Projects/ice-control/src/ice_control/opportunity/dataset.py):

1. **Eligible pre-release anchors:** Filtered to `quality_status == "ready"` goals and strictly pre-release frames (`seconds_to_shot < 0.0`, i.e., $\tau = -\text{seconds\_to\_shot} > 0.0$; release $\tau = 0$ and `post_release == True` frames are never used as anchors and are dropped before velocity estimation). Anchors are sampled on a $0.5\text{ s}$ grid (`round(tau * 10) % 5 == 0`, deduplicated per `(game_id, event_id, tau_grid)`).
2. **Per-goal inverse-anchor weighting:** Each clean anchor receives $\alpha_f = 1 / n_{\text{anchors\_in\_goal}}$ so $\sum_{f \in g} \alpha_f = 1.0$ for every goal $g$.
3. **Horizon labeling & clock-ambiguity exclusion ($H \in \{1.0, 2.0, 3.0\}\text{ s}$):**
   - Identifies the first shot attempt in $(t_a, t_a + H]$ using both the tracking-aligned eventual goal ($\tau \le H$) and same-game/same-period play-by-play events in `shot_attempts.parquet` (`other.event_id != goal.event_id`).
   - **Clock-ambiguity policy:** Anchors with an intermediate PBP shot in $[t_a - 1.0, t_a]$ or $(t_a + H, t_a + H + 1.0]$ (not resolved by a clearly earlier tracking-aligned goal $t_{\text{goal}} < t_s - 1.0$), or within $\pm 1.0\text{ s}$ of $t_{\text{goal}}$, are flagged `clock_ambiguous = True` and excluded. Anchors with missing puck rows or where the target shooter is not on ice at $t_a$ (`shooter_not_on_ice_at_anchor`) are also excluded.
   - Mutually exclusive outcomes: `"attack_shot"` (with `target_shooter_id` on ice), `"opponent_shot"`, or `"no_shot"`.
4. **Strictly causal predictors:** Zero retrospective columns (`FORBIDDEN_COLUMNS`: `is_scorer`, `is_assist1`, `is_assist2`, `pbp_scorer_id`, `shot_type`, `shot_made`, `seconds_to_shot`, `seconds_to_goal`, `post_release`, `post_goal`, `home_score_post`, `away_score_post`, etc.) are permitted. Velocities use strictly trailing `estimate_velocities` (`ice_control.control`), hypothetical xG uses `HypotheticalXGScorer` (`ice_control.xg.hypothetical`), and lane/marking geometry reuses `classify_possession`, `lane_clearance`, and `marking_clearance` (`ice_control.opportunity.heuristic`).

---

## 2. Cohort & Chronological Split Summary (`bench-100g-20242025`)

Out of `623` total goals (`469` `ready` across `99` games, `152` `review`, `2` `unavailable`), `0.5 s` pre-release sampling yields `8,243` grid anchors (`79` excluded for missing puck row):

| Horizon $H$ | Clean Anchors | Excluded Ambiguous | Excluded Not On Ice | `attack_shot` | `opponent_shot` | `no_shot` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$1.0\text{ s}$** | 7,463 (469 goals) | 697 | 4 | 1,099 (14.7%) | 33 (0.44%) | 6,331 (84.8%) |
| **$2.0\text{ s}$** | 7,462 (469 goals) | 694 | 8 | 2,102 (28.2%) | 55 (0.74%) | 5,305 (71.1%) |
| **$3.0\text{ s}$** | 7,463 (469 goals) | 688 | 13 | 3,050 (40.9%) | 71 (0.95%) | 4,342 (58.2%) |

Chronological game-grouped split (60% / 20% / 20% with zero `game_id` overlap) at $H = 2.0\text{ s}$:
- **Train:** `59` games (`282` goals, `4,378` anchors; `1,252` `attack_shot`, `32` `opponent_shot`, `3,094` `no_shot`; dates `2024-10-04` to `2025-01-23`)
- **Validation:** `20` games (`94` goals, `1,534` anchors; `424` `attack_shot`, `7` `opponent_shot`, `1,103` `no_shot`; dates `2025-01-25` to `2025-03-08`)
- **Test (held-out):** `20` games (`93` goals, `1,550` anchors; `426` `attack_shot`, `16` `opponent_shot`, `1,108` `no_shot`; dates `2025-03-09` to `2025-04-17`)

---

## 3. Model Formulations

Implemented in [`model.py`](file:///c:/Users/Sean/Documents/Projects/ice-control/src/ice_control/opportunity/model.py):

- **Formulation A — Factorized Opportunity Model (`factorized_logit`, `factorized_tree`):**
  - **Stage 1 (Shot Occurrence):** 3-class frame-level classifier over `("attack_shot", "opponent_shot", "no_shot")` using `FRAME_FEATURE_COLS` (`LogisticRegression` and CPU `XGBClassifier`, weighted by `anchor_weight`).
  - **Stage 2 (Conditional Shooter Choice):** Trained on `attack_shot` anchors over variable-size attacking skater sets:
    - `ConditionalLogitModel`: shared-parameter L2-regularized Plackett-Luce softmax fitted via `L-BFGS-B` with exact analytical gradient.
    - `TreeConditionalChoiceModel`: CPU `xgb.train` with custom per-frame softmax gradient/Hessian objective and validation temperature calibration.
  - **Combined:** $F_i^{\text{ML}} = P(\text{attack\_shot in } H) \cdot P(\text{shooter}=i \mid \text{attack\_shot})$, guaranteeing $\sum_i F_i^{\text{ML}} + P(\text{opponent\_shot}) + P(\text{no\_shot}) = 1.0$.
- **Formulation B — Unified Conditional-Choice Model (`unified_logit`, `unified_tree`):**
  - Jointly models attacking skater utilities $u_i = w^\top x_i$ and explicit outside-option utility $u_0 = w_0^\top z_{\text{frame}} + b_0$ in one per-frame softmax (`L-BFGS-B` for `unified_logit`; custom group-softmax `xgb.train` + outside row for `unified_tree`).

---

## 4. Held-Out Chronological Test Results

### A. Primary Horizon ($H = 2.0\text{ s}$, 20 Test Games, 93 Goals, 1,550 Clean Anchors)

All metrics are weighted by per-goal `anchor_weight` with 1,000-resample game-level cluster bootstrap 95% CIs:

| Model / Baseline | Cond. Log Loss [95% CI] | Cond. Brier | Top-1 Acc [95% CI] | Top-2 | MRR [95% CI] | Joint Log Loss [95% CI] | Joint Brier | Shot-Occ ECE | $F_i$ ECE |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`unified_tree`** | **1.1764** [1.0821, 1.2736] | **0.6201** | **0.498** [0.420, 0.575] | **0.740** | **0.694** [0.647, 0.741] | **0.8352** [0.7690, 0.9111] | **0.4029** | 0.0540 | 0.0092 |
| **`factorized_tree`** | 1.1970 [1.0921, 1.3023] | 0.6264 | 0.490 [0.411, 0.572] | 0.732 | 0.688 [0.637, 0.738] | 0.8422 [0.7709, 0.9261] | 0.4041 | 0.0360 | 0.0070 |
| **`unified_logit`** | 1.2339 [1.1238, 1.3556] | 0.6479 | 0.456 [0.369, 0.538] | 0.702 | 0.666 [0.612, 0.715] | 0.8767 [0.8009, 0.9672] | 0.4106 | 0.0461 | 0.0071 |
| **`factorized_logit`** | 1.2395 [1.1229, 1.3583] | 0.6487 | 0.483 [0.403, 0.561] | 0.713 | 0.680 [0.629, 0.728] | 0.8870 [0.8091, 0.9765] | 0.4224 | **0.0354** | **0.0061** |
| `heuristic` ($F_i^{\text{heur}}$) | 3.7030 [2.5791, 4.9649] | 0.9603 | 0.321 [0.252, 0.393] | 0.609 | 0.572 [0.524, 0.624] | 1.6722 [1.3428, 2.0654] | 0.5067 | 0.1406 | 0.0455 |
| `dist_to_puck_only` | 1.4967 [1.4421, 1.5558] | 0.7599 | 0.314 [0.263, 0.363] | 0.572 | 0.563 [0.527, 0.596] | 1.0345 [0.9784, 1.1039] | 0.4748 | 0.0136 | 0.0027 |
| `q_i_only` | 1.5189 [1.4625, 1.5763] | 0.7630 | 0.370 [0.311, 0.423] | 0.643 | 0.605 [0.561, 0.643] | 1.0409 [0.9736, 1.1138] | 0.4743 | 0.0136 | 0.0048 |
| `uniform` | 1.5993 [1.5793, 1.6216] | 0.7968 | 0.203 [0.198, 0.208] | 0.406 | 0.460 [0.454, 0.466] | 1.0642 [0.9993, 1.1402] | 0.4778 | 0.0136 | 0.0027 |

Mean test $O_A^{\text{ML}}$ at $H = 2.0\text{ s}$: `0.0228` (`factorized_logit`), `0.0227` (`factorized_tree`), `0.0222` (`unified_logit`), `0.0238` (`unified_tree`), vs `0.0113` (`heuristic`). Three-class shot-occurrence log loss: `0.5695` (`factorized_logit`) and `0.5401` (`factorized_tree`).

### B. Horizon Sensitivity ($H = 1.0\text{ s}$ and $H = 3.0\text{ s}$)

| Horizon | Model | Cond. Log Loss | Top-1 | MRR | Joint Log Loss | Shot-Occ ECE | $F_i$ ECE |
| :---: | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **$1.0\text{ s}$** | `factorized_tree` | **1.0468** | **0.582** | **0.751** | **0.5054** | 0.0288 | **0.0040** |
| **$1.0\text{ s}$** | `unified_tree` | 1.0775 | 0.552 | 0.729 | 0.5068 | 0.0386 | 0.0064 |
| **$1.0\text{ s}$** | `factorized_logit` | 1.1230 | 0.551 | 0.722 | 0.5398 | 0.0259 | 0.0056 |
| **$1.0\text{ s}$** | `heuristic` | 3.0582 | 0.406 | 0.620 | 0.9336 | 0.1445 | 0.0338 |
| **$3.0\text{ s}$** | `unified_tree` | **1.2928** | **0.424** | **0.646** | **1.1243** | 0.0582 | 0.0090 |
| **$3.0\text{ s}$** | `factorized_tree` | 1.3065 | 0.417 | 0.641 | 1.1366 | 0.0581 | **0.0072** |
| **$3.0\text{ s}$** | `factorized_logit` | 1.3240 | 0.411 | 0.634 | 1.1699 | 0.0546 | 0.0111 |
| **$3.0\text{ s}$** | `heuristic` | 4.8649 | 0.282 | 0.543 | 2.7675 | 0.2067 | 0.0657 |

---

## 5. Clip-Truncation, Possession & Team Generalization Diagnostics ($H = 2.0\text{ s}$)

1. **Clip-truncation diagnostic (stratified by $\tau$ on test games):**
   - $\tau \le 2\text{ s}$ ($n = 345$ anchors, $345$ `attack_shot`): Cond. Log Loss / Top-1 = `1.1565 / 0.533` (`factorized_logit`), `1.1571 / 0.517` (`factorized_tree`), `1.1407 / 0.524` (`unified_tree`), vs `4.0158 / 0.352` (`heuristic`).
   - $2\text{ s} < \tau \le 5\text{ s}$ ($n = 519$ anchors, $41$ intermediate `attack_shot`): `1.5362 / 0.250` (`factorized_logit`), `1.3780 / 0.380` (`factorized_tree`), `1.3381 / 0.410` (`unified_tree`), vs `2.5850 / 0.189` (`heuristic`).
   - $\tau > 5\text{ s}$ ($n = 686$ anchors, $40$ intermediate `attack_shot`): `1.5307 / 0.370` (`factorized_logit`), `1.2942 / 0.407` (`factorized_tree`), `1.2641 / 0.408` (`unified_tree`), vs `2.6065 / 0.239` (`heuristic`).
   - Tree models retain strong shooter ranking even $> 2\text{ s}$ before the eventual goal on non-goal intermediate shots.
2. **Possession-state breakdown (test Cond. Log Loss / Joint Log Loss):**
   - `attack_possessed` ($n = 793$, $252$ `attack_shot`): `factorized_logit` `1.1713 / 0.9470`, `factorized_tree` `1.1721 / 0.9043`, `unified_tree` `1.1561 / 0.9011`, `heuristic` `3.1423 / 1.6286`.
   - `loose_or_contested` ($n = 616$, $153$ `attack_shot`): `factorized_logit` `1.3132 / 0.8820`, `factorized_tree` `1.2255 / 0.8303`, `unified_tree` `1.1951 / 0.8133`, `heuristic` `4.4973 / 1.8532`.
   - `defend_possessed` ($n = 141$, $21$ `attack_shot`): `factorized_logit` `1.4563 / 0.5909`, `factorized_tree` `1.2654 / 0.5645`, `unified_tree` `1.2619 / 0.5801`, `heuristic` `4.2419 / 1.1311`.
3. **5-fold Team-Grouped CV (`scoring_team_id` held out on train+val):**
   - `factorized_tree`: Cond. Log Loss `1.176 ± 0.089`, Top-1 `0.510 ± 0.044`, MRR `0.704 ± 0.034`, Joint Log Loss `0.851 ± 0.055`.
   - `factorized_logit`: Cond. Log Loss `1.191 ± 0.085`, Top-1 `0.487 ± 0.032`, MRR `0.692 ± 0.025`, Joint Log Loss `0.872 ± 0.057`.
   - `unified_logit`: Cond. Log Loss `1.194 ± 0.080`, Top-1 `0.475 ± 0.036`, MRR `0.684 ± 0.029`, Joint Log Loss `0.868 ± 0.058`.
   - `heuristic`: Cond. Log Loss `3.589 ± 0.377`, Top-1 `0.359 ± 0.031`, MRR `0.594 ± 0.022`, Joint Log Loss `1.720 ± 0.143`.

---

## 6. Generated Artifacts

- Model artifacts: `outputs/opportunity_model/artifacts/{factorized_logit,factorized_tree,unified_logit,unified_tree}.pkl`
- Held-out test predictions (`7,748` candidate rows): [`test_predictions.parquet`](file:///c:/Users/Sean/Documents/Projects/ice-control/outputs/opportunity_model/test_predictions.parquet)
- Full metrics & CIs: [`model_evaluation.json`](file:///c:/Users/Sean/Documents/Projects/ice-control/outputs/opportunity_model/model_evaluation.json)
- Diagnostic plot: [`calibration_and_tau_diagnostics.png`](file:///c:/Users/Sean/Documents/Projects/ice-control/outputs/opportunity_model/calibration_and_tau_diagnostics.png)
