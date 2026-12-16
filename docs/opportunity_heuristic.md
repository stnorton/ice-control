# Deterministic Geometric Access Heuristic ($F_i^{\text{heur}}$) & Pilot $O_A^{\text{heur}}$

## 1. Purpose & Causal Guardrails

`src/ice_control/opportunity/heuristic.py` implements a strictly causal, single-frame geometric baseline for attacking shooter access $F_i^{\text{heur}}(t)$ and team expected-goal opportunity $O_A^{\text{heur}}(t) = \sum_{i \in A} F_i^{\text{heur}}(t)\, q_i(t)$.

Key upstream design constraints enforced by construction:

1. **Instantaneous skater-only possession (not TTI open-ice control).** Because reaction-time coasting in TTI ice control (`C_attack_puck`) pushes a moving carrier past the puck, possession is classified directly from instantaneous puck-to-skater distance. Goalies are excluded from skater possession assignment, lane clearance, and marking pressure because `HypotheticalXGScorer` (`q_i`) already conditions on the defending goaltender in net.
2. **Ineligible shooter masking.** Attackers are scored via `HypotheticalXGScorer().score_points(..., policy="neutral_marginalized", is_forward_mode="common_forward", rink_tolerance=1.0)`. Any attacker with `q_status != "ok"` (e.g., `defensive_half_excluded` when $x_{\text{att}} < 0$ or `behind_net_excluded` when $x_{\text{att}} > 89$) has `q_i = NaN` and receives $a_i = 0$, $F_i = 0$, and $O_i = 0$.
3. **Zero outcome or future-frame leakage.** Velocities `(vx, vy)` come strictly from `estimate_velocities` (trailing-only), and scoring never reads `is_scorer`, `is_assist1`, `shot_type`, `shot_made`, or future frames.

## 2. Mathematical Formulation

Default parameters in `HeuristicParams`:

- **Possession classification (`classify_possession`)**: using `carrier_radius_ft = 5.0` and `carrier_margin_ft = 1.0` on skaters only:
  - `attack_possessed`: $d_{\min,\text{att}} \le 5.0\text{ ft}$ and $d_{\min,\text{def}} - d_{\min,\text{att}} \ge 1.0\text{ ft}$ (carrier is nearest attacking skater).
  - `defend_possessed`: $d_{\min,\text{def}} \le 5.0\text{ ft}$ and $d_{\min,\text{att}} - d_{\min,\text{def}} \ge 1.0\text{ ft}$.
  - `loose_or_contested`: all other frames.
- **Lane clearance (`lane_clearance`)**: for a segment $p_{\text{start}} \to p_{\text{end}}$ of length $L$, each defending skater $j$ is evaluated at both $p_j$ and $p_j + v_j \min(L / v_{\text{puck}}, t_{\max})$ (`puck_speed_fps = 65.0`, `max_intercept_lead_s = 0.35`). Defenders whose unclamped projection falls in $[0.05, 0.95]$ contribute with minimum distance $d_j$:
  $$\text{clearance} = \prod_{j \in \text{interior}} \left(1 - (1 - \epsilon_{\text{floor}}) \exp\!\left(-(d_j / w)^2\right)\right),$$
  with $\epsilon_{\text{floor}} = 0.02$, $w_{\text{pass}} = 4.0\text{ ft}$, and $w_{\text{shot}} = 3.0\text{ ft}$.
- **Marking clearance (`marking_clearance`)**: from nearest defending skater distance $d_{\min}$ (`pressure_radius_ft = 5.0`):
  $$m(p_i) = 0.25 + 0.75 \left(1 - \exp\!\left(-(d_{\min} / 5.0)^2\right)\right).$$
- **Raw access score $a_i$** (for `q_status == "ok"`):
  - Carrier: $a_i = 1.0 \cdot \text{shot\_lane}(p_i \to (89,0)) \cdot m(p_i)$.
  - Off-puck receiver (`attack_possessed`): $a_i = 0.65 \cdot \exp(-d_{\text{pass}}/35.0) \cdot \text{pass\_lane}(p_{\text{puck}} \to p_i) \cdot \text{shot\_lane}(p_i \to (89,0)) \cdot m(p_i)$.
  - Loose / defender-possessed candidate: $a_i = 0.65 \cdot \exp(-d_{\text{puck}}/12.0) \cdot \text{shot\_lane}(p_i \to (89,0)) \cdot m(p_i)$.
- **Normalization**: with $a_0 \in \{0.50, 1.25, 2.50\}$ for `{attack_possessed, loose_or_contested, defend_possessed}`,
  $$F_i^{\text{heur}} = \frac{a_i}{a_0 + \sum_k a_k}, \qquad F_{\text{other/no\_shot}} = \frac{a_0}{a_0 + \sum_k a_k}, \qquad O_A^{\text{heur}} = \sum_i F_i^{\text{heur}} q_i.$$

## 3. Canonical Synthetic Scenario Verification

Exact outputs from `outputs/opportunity_heuristic/canonical_scenarios.json`:

| Scenario | Possession State | Target Player $F_i$ | $F_{\text{other}}$ | $O_A^{\text{heur}}$ |
| --- | --- | --- | --- | --- |
| `puck_carrier` (70, 0) | `attack_possessed` | `0.6533` (carrier) | `0.3467` | `0.1344` |
| `open_receiver` (72, -12) | `attack_possessed` | `0.1493` (receiver) | `0.2836` | `0.0602` |
| `marked_receiver` (def at 72, -13.5) | `attack_possessed` | `0.0523` (receiver) | `0.3159` | `0.0521` |
| `blocked_passing_lane` (def at 67, 3) | `attack_possessed` | `0.0035` (receiver) | `0.3322` | `0.0480` |
| `loose_puck` (att 70, 8 vs def 70, -8) | `loose_or_contested` | `0.2107` (loose) | `0.7893` | `0.0299` |
| `behind_net_player` (93, 2) | `attack_possessed` | `0.0000` (ineligible) | `0.3333` | `0.0794` |

## 4. Pilot Evaluation on 152 Ready Goals

Scored across the final 5-second buildup (`0.5 s` cadence, `1,669` frames; `23.0 ms/frame`, `40.9 s` total runtime including velocity estimation and plotting):

- **Release (`seconds_to_shot = 0.0`, $n = 152$):**
  - Possession mix: `138` `attack_possessed`, `13` `loose_or_contested`, `1` `defend_possessed`.
  - Mean $F_{\text{attack\_total}} = 0.451$, mean $F_{\text{other}} = 0.549$.
  - Mean $O_A^{\text{heur}} = 0.0495$ (median `0.0490`, p90 `0.0977`, max `0.1256`).
- **Buildup trajectory (`1,669` frames):** `943` `attack_possessed`, `619` `loose_or_contested`, `107` `defend_possessed`; mean $O_A^{\text{heur}}$ rises monotonically from `0.0059` at `-5.0 s` to `0.0135` (`-2.0 s`), `0.0187` (`-1.0 s`), `0.0229` (`-0.5 s`), and `0.0495` (`0.0 s`).
- **Retrospective shooter-ranking sanity check** (*untrained heuristic on observed goal buildups only, never calibrated all-play probability*):

| Offset | `F_i_heur` Top-1 / MRR | `O_i_heur` Top-1 / MRR | `dist_to_puck_only` Top-1 / MRR | `q_i_only` Top-1 / MRR |
| --- | --- | --- | --- | --- |
| `-2.0 s` | `0.217` / `0.491` | `0.270` / `0.524` | `0.184` / `0.463` | `0.322` / `0.562` |
| `-1.0 s` | `0.362` / `0.594` | `0.355` / `0.602` | `0.322` / `0.574` | `0.428` / `0.644` |
| `-0.5 s` | `0.467` / `0.659` | `0.526` / `0.698` | `0.520` / `0.700` | `0.467` / `0.669` |
| `0.0 s` | `0.691` / `0.806` | `0.730` / `0.828` | `0.993` / `0.997` | `0.467` / `0.673` |

At `-2.0 s` and `-1.0 s`, combining geometric access with hypothetical xG (`O_i_heur`) outperforms pure puck proximity (`dist_to_puck_only`), while at `0.0 s` puck proximity naturally identifies the shooter (`99.3%`) whereas the heuristic sometimes favors an unscreened off-puck teammate when the carrier shoots through a tight lane.

## 5. Generated Artifacts

- `outputs/opportunity_heuristic/release_opportunity.parquet`
- `outputs/opportunity_heuristic/buildup_opportunity.parquet`
- `outputs/opportunity_heuristic/player_release_opportunity.parquet`
- `outputs/opportunity_heuristic/heuristic_summary.json`
- `outputs/opportunity_heuristic/canonical_scenarios.json`
- `outputs/opportunity_heuristic/sample_opportunity_panels.png`
