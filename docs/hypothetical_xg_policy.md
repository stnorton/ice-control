# Hypothetical-Shot xG Scoring Policy (`q(z)`) — Step 4

Implemented in [hypothetical.py](file:///c:/Users/Sean/Documents/Projects/ice-control/src/ice_control/xg/hypothetical.py) and evaluated in [run_hypothetical_xg.py](file:///c:/Users/Sean/Documents/Projects/ice-control/scripts/run_hypothetical_xg.py). This policy defines how the exported observed-shot Statsyuk booster (`statsyuk-24aad466db6c-compat-v1`) is evaluated as a spatial shot-quality surface $q(z)$ at arbitrary attack-oriented rink locations without coordinate mirroring, row loops, or future-event leakage.

## 1. Coordinate Frame & Support Masks

All hypothetical evaluations use **attack-oriented** coordinates $(x_{\text{att}}, y_{\text{att}})$ in feet:

- Attacked net at $(+89.0, 0.0)$, offensive blue line at $x_{\text{att}} = +25.0$, rink bounds $[-100, 100] \times [-42.5, 42.5]$ with rounded corners of radius $28.0\text{ ft}$ ($|x|>72 \land |y|>14.5 \implies (|x|-72)^2 + (|y|-14.5)^2 \le (28 + \tau)^2$).
- **Grid tolerance $\tau = 0.0\text{ ft}$** for spatial surfaces; **tracking tolerance $\tau = 1.0\text{ ft}$** for tracked skaters (matching Step 2 release audit).

Explicit support/eligibility masks enforced in `HypotheticalXGScorer.score_points`:

1. `missing_coordinates`: non-finite $x_{\text{att}}$ or $y_{\text{att}}$ $\rightarrow q = \text{NaN}$.
2. `outside_rink`: outside the rounded rink with tolerance $\tau$ $\rightarrow q = \text{NaN}$.
3. `defensive_half_excluded`: $x_{\text{att}} < 0$ $\rightarrow q = \text{NaN}$. **Never** mirrors negative-$x$ positions to $+x$ (unlike observed-shot Statsyuk, which mirrors $x < 0$ to $+x$).
4. `behind_net_excluded`: $x_{\text{att}} > 89.0$ $\rightarrow q = \text{NaN}$ by default. Passing `allow_behind_net=True` permits QA inspection up to $x_{\text{att}} \le 99.0$ with flag `behind_net_extrapolation`.
5. `outside_upstream_bounds`: $x_{\text{att}} > 99.0$ or $|y_{\text{att}}| > 42.0$ $\rightarrow q = \text{NaN}$ (matching upstream geometry bounds).

Canonical offensive-zone region: $25.0 \le x_{\text{att}} \le 89.0$ inside the rounded rink. On the canonical 5-ft grid ($x \in \{27.5, 32.5, \dots, 87.5\}$, $y \in \{-40.0, -35.0, \dots, 40.0\}$), 219 of 221 cells are eligible (`outside_rink`: 2 corner cells at $(87.5, \pm 40.0)$).

## 2. Vectorized Feature Construction & Model Integrity

- `HypotheticalXGScorer` verifies `exported_model_sha256` and `feature_contract_sha256` from `models/statsyuk/manifest.json` on startup and loads `model.ubj` on CPU (`nthread=4` by default). It does not import or modify `_upstream.py` or `features.py`.
- `build_hypothetical_feature_matrix` constructs the exact 32 ordered features in `feature_contract.json` purely with vectorized NumPy operations (zero `df.apply` or Python row loops), including vectorized ray-casting for the `home_plate` polygon `[(89,-3.5), (89,3.5), (69,22), (52,0), (69,-22)]`.
- Numerical parity against `_upstream.py` + `features.py` on positive-$x$ shots (including boundary points) holds to machine precision (`atol=1e-12`).
- Note on spatial symmetry: geometric features (`shot_distance_calc`, `abs(shot_angle_calc)`, `in_slot`, `home_plate`, `dist_bin`, `radial_distance`) are exact mirror-symmetric in $\pm y_{\text{att}}$, whereas `shot_angle_calc` and `dist_x_angle` are signed (`arctan2(y_att, 89 - x_att)`). Because the upstream XGBoost trees split on signed angles, $q(x_{\text{att}}, +y_{\text{att}})$ and $q(x_{\text{att}}, -y_{\text{att}})$ exhibit small, bounded left-right tree asymmetry (typically $< 0.015$, e.g., at $(69, \pm 10)$ wrist xG is $0.1299$ vs $0.1415$).

## 3. Hypothetical Context Policies & Shot-Type Marginalization

### Primary Default: `neutral_marginalized` (`common_forward`)

- **Neutral prior-event baseline**: `time_since_last_event = 0`, `distance_from_last_event = 0`, `delta_x = 0`, `delta_y = 0`, `movement_angle = 0`, `movement_speed = 0`. This matches Statsyuk's zero-filled missing-prior-event baseline and isolates pure spatial shot quality from noisy PBP event intervals.
- **Standardized game state**: `period = 2`, `time_fraction = 0.5`, `scoreDiff_tie = 1` (all other `scoreDiff_*` = 0).
- **Shot-type marginalization**: empirical weights are pinned in `DEFAULT_SHOT_TYPE_WEIGHTS` from the 2024–25 NHL pilot non-shootout Statsyuk source population (`shot-on-goal` + `goal`, $n = 1{,}707$):

| Shot type | Source-pop count ($n=1{,}707$) | Pinned weight | All unblocked ($n=2{,}499$) |
| --- | ---: | ---: | ---: |
| `wrist` | 760 | `0.44522554` | `0.43057223` |
| `snap` | 427 | `0.25014646` | `0.24169668` |
| `slap` | 192 | `0.11247803` | `0.11964786` |
| `backhand` | 134 | `0.07850029` | `0.08123249` |
| `other` | 194 | `0.11364968` | `0.12685074` |

- **Why predictions (not features) are averaged**: XGBoost trees are nonlinear in the one-hot `shotType_*` indicators. Averaging the one-hot indicators produces fractional inputs (e.g., `shotType_wrist = 0.445`) that fall into a single arbitrary branch of each tree. Instead, `HypotheticalXGScorer` evaluates each shot-type scenario separately (stacked into one `DMatrix` batch) and computes $q(z) = \sum_k w_k \hat{p}_k(z)$.
- **`is_forward_mode`**: supports `"common_forward"` (`is_forward=1`, default shooting standard), `"roster_position"`, and `"common_defense"` (`is_forward=0`). Inspection of `model.ubj` confirms `is_forward` has **0 splits** across all 583 trees, so all three modes yield identical predictions under the current booster while preserving the interface contract for future models.

### Secondary Sensitivity Policies

- **`single_wrist`**: fixed `shotType_wrist = 1` with neutral prior context and standardized game state.
- **`frame_context`**: pilot-only release-frame sensitivity policy using strictly-prior PBP context from `release_context.parquet` (`context_period_seconds`, `context_x`, `context_y`, `context_home_score`, `context_away_score`), oriented via `flip * context_x, flip * context_y`. Rows with missing context or `time_since_last_event <= 0` are flagged (`missing_frame_context`, `zero_prior_interval`, `negative_prior_interval`) and withheld (`q = NaN`, `invalid_frame_context`) rather than inventing values. Never touches `is_scorer`, eventual `shot_type`, `shot_made`, or `post_release` rows.

## 4. Pilot Sensitivity & Performance Summary

Evaluated across all **760 attacking-skater rows** at release frames on the **152 `ready` pilot goals** (666 `ok`, 67 `defensive_half_excluded`, 26 `behind_net_excluded`, 1 `outside_upstream_bounds` at $|y_{\text{att}}| = 42.89 > 42$):

| Policy comparison ($n = 666$ jointly `ok`) | Spearman $r$ | MAD | Max $|\Delta q|$ | Mean $\Delta q$ |
| --- | ---: | ---: | ---: | ---: |
| `neutral_marginalized (common_forward)` vs `roster_position` | `1.0000` | `0.00000` | `0.00000` | `0.00000` |
| `neutral_marginalized` vs `single_wrist` | `0.9939` | `0.00531` | `0.03301` | `-0.00040` |
| `neutral_marginalized` vs `frame_context` | `0.8932` | `0.02615` | `0.35185` | `+0.01474` |
| `single_wrist` vs `frame_context` | `0.8859` | `0.02647` | `0.35849` | `+0.01514` |

`neutral_marginalized` preserves strong rank agreement with both `single_wrist` ($r = 0.994$, $\text{MAD} = 0.0053$) and `frame_context` ($r = 0.893$, $\text{MAD} = 0.0262$), while avoiding the large localized spikes ($\max |\Delta q| = 0.352$) induced when observed prior-event timestamps fall within 0.1–2.0 s of release.

**Vectorized runtime (`nthread=4`, CPU):**
- 10,000 arbitrary points (50,000 stacked booster evaluations): **0.256 s**
- Canonical 5-ft offensive-zone grid (221 cells, 219 eligible; $q \in [0.0135, 0.2746]$, median `0.0336`, mean `0.0546`): **0.014 s**
- Fine 2-ft offensive-zone grid (1,419 cells, 1,399 eligible; $q \in [0.0129, 0.2746]$, median `0.0335`, mean `0.0536`): **0.052 s**

Outputs written to [outputs/hypothetical_xg](file:///c:/Users/Sean/Documents/Projects/ice-control/outputs/hypothetical_xg): `qz_grid_5ft.parquet`, `qz_grid_2ft.parquet`, `attacker_release_scores.parquet`, `sensitivity_summary.json`, and `qz_heatmap.png`.
