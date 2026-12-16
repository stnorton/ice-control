# xG-Weighted Spatial Baseline ($B_A$, $B_i$) & QA Overlays — Step 6

Implemented in [baseline.py](file:///c:/Users/Sean/Documents/Projects/ice-control/src/ice_control/spatial/baseline.py), executed across all 152 `ready` pilot goals in [run_spatial_baseline.py](file:///c:/Users/Sean/Documents/Projects/ice-control/scripts/run_spatial_baseline.py), and verified in [test_spatial_baseline.py](file:///c:/Users/Sean/Documents/Projects/ice-control/tests/test_spatial_baseline.py).

---

## 1. Definitions & Formulas

Let $G$ be the canonical 5-ft attack-oriented `RinkGrid` (656 cells total, 219 in `shootable_oz`, 34 in `home_plate`, 13 in `slot`), $a(z) = 25\text{ ft}^2$ the cell area, and $q(z)$ the hypothetical-shot xG surface from `HypotheticalXGScorer` (`policy="neutral_marginalized"`, `is_forward_mode="common_forward"`, `rink_tolerance=0.0`), which is finite in $(0, 1)$ on all 219 `shootable_oz` cells (`mean = 0.05455`, `slot = 0.17239`, `home_plate = 0.13998`) and `NaN` outside eligible cells.

For each region $R \in \{\text{shootable\_oz}, \text{slot}, \text{home\_plate}\}$:

1. **Valuable-space amount (fixed-region denominator):**
   $$B_{\text{attack}, R} = \frac{\sum_{z \in R} a(z)\, C_A(z)\, q(z)}{\sum_{z \in R} a(z)}, \qquad B_{\text{defend}, R} = \frac{\sum_{z \in R} a(z)\, C_D(z)\, q(z)}{\sum_{z \in R} a(z)}$$
   bounded above by $\text{total\_xg\_density}_R = \frac{\sum_{z \in R} a(z)\, q(z)}{\sum_{z \in R} a(z)}$.
2. **Average quality of controlled space (controlled-area denominator):**
   $$\overline{q}_{\text{ctrl, attack}, R} = \frac{\sum_{z \in R} a(z)\, C_A(z)\, q(z)}{\sum_{z \in R} a(z)\, C_A(z)}$$
   returning `NaN` cleanly when controlled area $\sum_{z \in R} a(z)\, C_A(z) \le 0$.
3. **Danger-weighted control share:**
   $$\text{danger\_share}_{\text{attack}, R} = \frac{\sum_{z \in R} a(z)\, C_A(z)\, q(z)}{\sum_{z \in R} a(z)\, (C_A(z) + C_D(z))\, q(z)}$$
   (Because $C_A + C_D \approx 1$ under TTI and $= 1$ under Geometric, `danger_share` is a near-exact rescaling of $B_{\text{attack}, R} / \text{total\_xg\_density}_R$.)
4. **Exact additive player components:**
   $$B_{i, R} = \frac{\sum_{z \in R} a(z)\, C_i(z)\, q(z)}{\sum_{z \in R} a(z)}, \qquad \sum_{i \in \text{attack}} B_{i, R} = B_{\text{attack}, R}, \qquad \sum_{i \in \text{defend}} B_{i, R} = B_{\text{defend}, R}$$

---

## 2. Pilot Results ($N = 152$ `ready` Goals, `goalie_policy="exclude"`)

### Release Snapshot: TTI vs. Geometric

| Region | Metric | TTI Mean (Median, p90) | Geometric Mean (Median, p90) |
| :--- | :--- | :--- | :--- |
| `shootable_oz` | `B_attack` | `0.02450` (`0.02442`, `0.02937`) | `0.02439` (`0.02544`, `0.03295`) |
| `shootable_oz` | `avg_q_controlled_attack` | `0.04911` (`0.04814`, `0.05506`) | `0.04640` (`0.04318`, `0.06198`) |
| `shootable_oz` | `danger_share_attack` | `0.4491` (`0.4477`, `0.5385`) | `0.4471` (`0.4663`, `0.6041`) |
| `shootable_oz` | `C_attack` (unweighted) | `0.5034` (`0.5093`, `0.6156`) | `0.5400` (`0.5571`, `0.7489`) |
| `slot` | `B_attack` | `0.06656` (`0.06784`, `0.08383`) | `0.05861` (`0.05682`, `0.11975`) |
| `slot` | `avg_q_controlled_attack` | `0.17389` (`0.17365`, `0.17709`) | `0.17607` (`0.17638`, `0.20312`) |
| `slot` | `danger_share_attack` | `0.3861` (`0.3936`, `0.4863`) | `0.3400` (`0.3296`, `0.6947`) |
| `home_plate` | `B_attack` | `0.05412` (`0.05408`, `0.06674`) | `0.04640` (`0.04431`, `0.07913`) |
| `home_plate` | `avg_q_controlled_attack` | `0.14019` (`0.14000`, `0.14465`) | `0.14162` (`0.14047`, `0.16720`) |
| `home_plate` | `danger_share_attack` | `0.3866` (`0.3864`, `0.4768`) | `0.3315` (`0.3166`, `0.5653`) |

- **5-s Pre-Release Buildup (TTI, $0.5\text{ s}$ cadence, $1{,}669$ frames across $152$ goals, strictly `seconds_to_shot <= 0.0`):**
  - `n_frames_sampled`: min `8`, median `11`, max `11`; `observed_window_seconds`: min `3.5 s`, median `5.0 s`.
  - `buildup_mean_B_attack_shootable_oz`: mean `0.02213` (median `0.02307`, p90 `0.02764`) vs. release mean `0.02450`.
  - `buildup_mean_B_attack_slot`: mean `0.05781` (median `0.06007`, p90 `0.07860`) vs. release mean `0.06656`.
- **Numerical Invariants:** Maximum player-to-team additivity error across all 3 regions is `5.55e-17` (release TTI & Geometric) and `8.33e-17` (buildup TTI), well within `1e-12`. Under Geometric release, 4/152 goals have zero attacking control in `shootable_oz` (17/152 in `slot`, 7/152 in `home_plate`) and cleanly emit `NaN` for `avg_q_controlled`.

---

## 3. Spearman Rank Correlations & Amount vs. Quality Divergence (TTI Release)

| Metric ($n=152$ grid; $n=148$ with `q_i`) | `C_attack_OZ` | `B_attack_OZ` | `avg_q_ctrl_OZ` | `danger_share_OZ` | `max_attacker_qi` | `sum_attacker_qi` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `C_attack_shootable_oz` | `1.000` | `0.828` | `-0.533` | `0.828` | `0.051` | `0.354` |
| `B_attack_shootable_oz` | `0.828` | `1.000` | `-0.043` | `1.000` | `0.109` | `0.512` |
| `avg_q_controlled_attack_shootable_oz` | `-0.533` | `-0.043` | `1.000` | `-0.043` | `0.016` | `0.043` |
| `danger_share_attack_shootable_oz` | `0.828` | `1.000` | `-0.043` | `1.000` | `0.109` | `0.512` |
| `max_attacker_qi` | `0.051` | `0.109` | `0.016` | `0.109` | `1.000` | `0.553` |
| `sum_attacker_qi` | `0.354` | `0.512` | `0.043` | `0.512` | `0.553` | `1.000` |

Key structural findings:
1. **xG weighting re-ranks offensive-zone control:** Spearman $r(C_A, B_A) = 0.828$ (TTI) and $0.777$ (Geometric), showing substantial rank reordering compared to unweighted area control.
2. **Amount ($B_A$) and Average Quality ($\overline{q}_{\text{ctrl}}$) are orthogonal ($r = -0.043$):**
   - **High $B_A$ amount / Low $\overline{q}_{\text{ctrl}}$ (top-5 divergences):** All 5 are **power-play** goals (e.g., `2024021288/571`: `C_A=0.702`, `B_A=0.0309` [96.7th pct], `avg_q=0.0439` [11.2th pct]; `2024020410/144`: `B_A` 91.4th pct vs `avg_q` 13.2th pct; `2024021189/667`: `B_A` 99.3th pct vs `avg_q` 21.7th pct). Attackers control ~63–72% of outer OZ perimeter while defenders pack the high-xG slot box.
   - **Low $B_A$ amount / High $\overline{q}_{\text{ctrl}}$ (bottom-5 divergences):** **Even-strength / short-handed** compact attacks (e.g., `2024020239/146`: `C_A=0.266`, `B_A=0.0169` [5.3rd pct], `avg_q=0.0637` [99.3rd pct]; `2024020075/944`: `C_A=0.204`, `B_A=0.0129` [3.9th pct], `avg_q=0.0630` [98.0th pct]). Attackers own a small high-slot pocket while defenders hold the outer OZ.
3. **Controlled space vs. skater locations:** `B_attack_shootable_oz` correlates moderately with `sum_attacker_qi` ($r = 0.512$) and weakly with `max_attacker_qi` ($r = 0.109$), confirming that spatial control baseline captures team territorial structure beyond point-location xG alone.

---

## 4. Runtime & Generated Artifacts

- **Runtimes (`run_spatial_baseline.py`):**
  - Causal velocity estimation: `0.55 s`
  - Grid build + cached `q_grid` scoring: `0.19 s`
  - Attacker `q_i` scoring (152 release frames): `0.05 s`
  - Release TTI (152 frames): `2.53 s`; Release Geometric (152 frames): `1.04 s`
  - 5-s Buildup TTI (1,669 frames): `30.98 s`
  - Total script runtime (including Parquet writes & 6 QA plots): `41.20 s`
- **Outputs (`outputs/spatial_baseline/`):**
  - [release_baseline.parquet](file:///c:/Users/Sean/Documents/Projects/ice-control/outputs/spatial_baseline/release_baseline.parquet)
  - [buildup_baseline.parquet](file:///c:/Users/Sean/Documents/Projects/ice-control/outputs/spatial_baseline/buildup_baseline.parquet)
  - [buildup_frames.parquet](file:///c:/Users/Sean/Documents/Projects/ice-control/outputs/spatial_baseline/buildup_frames.parquet)
  - [player_release_shares.parquet](file:///c:/Users/Sean/Documents/Projects/ice-control/outputs/spatial_baseline/player_release_shares.parquet)
  - [baseline_summary.json](file:///c:/Users/Sean/Documents/Projects/ice-control/outputs/spatial_baseline/baseline_summary.json)
  - 6 three-panel QA overlays in `outputs/spatial_baseline/qa_overlays/` (`2024020738/1047`, `2024021189/206`, `2024020455/758`, `2024020332/504`, `2024020349/948`, `2024020410/1177`).
