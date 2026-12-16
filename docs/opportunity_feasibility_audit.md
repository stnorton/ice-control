# Pilot Horizon & Label Feasibility Audit Report (Step 7a - Revised)

This document provides the formal audit and feasibility assessment for the NHL xGoal Control project (`c:\Users\Sean\Documents\Projects\ice-control`), analyzing pilot data (`goal_audit.parquet`, `tracking.parquet`, and `shot_attempts.parquet`) to evaluate opportunity horizons, buildup durations, intermediate shot frequencies, strict vs. expanded clip windows, and anchor label distributions across $H \in \{1.0, 2.0, 3.0\}$ seconds with enforced $0.5\text{ s}$ anchor spacing.

---

## 1. Data Reconciliation Summary

Reconciliation against pilot baseline artifacts confirms complete alignment:
- **Goal Audit (`goal_audit.parquet`)**: Total 203 goals.
  - `ready`: 152
  - `review`: 49
  - `unavailable`: 2
- **Shot Attempts (`shot_attempts.parquet`)**: Total 3,455 non-shootout shot attempts (`shot-on-goal`: 1,504; `blocked-shot`: 956; `missed-shot`: 792; `goal`: 203).

---

## 2. Clip Buildup Duration Distribution

Analysis of observed tracking buildup durations (`observed_buildup_seconds`) from clip start to release:

| Metric / Threshold | All Goals with Release ($N = 201$) | Ready Goals ($N = 152$) |
| :--- | :--- | :--- |
| **Minimum** | 1.40 s | 3.50 s |
| **10th Percentile ($p_{10}$)** | 7.70 s | 7.71 s |
| **25th Percentile ($p_{25}$)** | 8.50 s | 8.50 s |
| **Median ($p_{50}$)** | 9.00 s | 9.00 s |
| **75th Percentile ($p_{75}$)** | 9.60 s | 9.60 s |
| **Maximum** | 13.20 s | 11.00 s |
| **$\ge 2.0\text{ s}$ Count / Fraction** | 199 (99.0%) | 152 (100.0%) |
| **$\ge 3.0\text{ s}$ Count / Fraction** | 199 (99.0%) | 152 (100.0%) |
| **$\ge 5.0\text{ s}$ Count / Fraction** | 198 (98.5%) | 151 (99.3%) |
| **$\ge 8.0\text{ s}$ Count / Fraction** | 175 (87.1%) | 134 (88.2%) |

---

## 3. Intermediate Shots: Strict vs. Expanded Pre-Release Windows

For the 152 `ready` goals, intervening play-by-play shot events (`shot_attempts.parquet`) were audited across two window definitions:
1. **Strict Window**: $(t_{\text{start}}, t_{\text{release}})$ strictly inside the tracking time span.
2. **Expanded Window**: $[t_{\text{start}} - 1.0, t_{\text{release}} + 1.0]$ incorporating $\pm 1.0\text{ s}$ clock uncertainty buffers.

| Window Type | Goals with $\ge 1$ Shot | Total Shots | Event-Type Breakdown | Team Attribution |
| :--- | :---: | :---: | :--- | :--- |
| **Strict Window** | 45 / 152 (29.6%) | 55 | `shot-on-goal`: 29<br>`missed-shot`: 14<br>`blocked-shot`: 12 | Same Team: 49 (89.1%)<br>Opponent: 6 (10.9%) |
| **Expanded Window** | 49 / 152 (32.2%) | 62 | `shot-on-goal`: 32<br>`missed-shot`: 17<br>`blocked-shot`: 13 | Same Team: 56 (90.3%)<br>Opponent: 6 (9.7%) |

---

## 4. Anchor Horizon Label Distribution ($H \in \{1.0, 2.0, 3.0\}$ s, Enforced $0.5\text{ s}$ Grid Spacing)

Sampling pre-release anchor frames at a strict $0.5\text{ s}$ grid ($\tau > 0$, rounded to $0.5\text{ s}$ with deduplication per clip) across the 152 `ready` goals yielded exactly **$2,660$ total anchor frames** per horizon.

### A. Mutually Exclusive Primary Classification (Summing to 100%)
| Horizon $H$ | Total Anchors | Eventual Goal in Horizon ($0 < \tau \le H$) | Future Horizon Intermediate Shot ($t_a < \text{shot} < t_a + H$) | Clock-Ambiguous Boundary Only ($\pm 1\text{ s}$ buffer) | Clean No-Shot ($\tau > H$, No Shots) | Median $\tau$ (Clean / Goal / Intermed.) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$1.0\text{ s}$** | 2,660 | 304 (11.4%) | 81 (3.0%) | 188 (7.1%) | 2,087 (78.5%) | $5.0\text{ s} / 0.75\text{ s} / 4.0\text{ s}$ |
| **$2.0\text{ s}$** | 2,660 | 608 (22.9%) | 145 (5.5%) | 146 (5.5%) | 1,761 (66.2%) | $5.5\text{ s} / 1.25\text{ s} / 4.5\text{ s}$ |
| **$3.0\text{ s}$** | 2,660 | 912 (34.3%) | 176 (6.6%) | 121 (4.5%) | 1,451 (54.5%) | $6.0\text{ s} / 1.75\text{ s} / 5.5\text{ s}$ |

### B. Overlapping Diagnostic Flags
| Horizon $H$ | Same-Team Shot in Future Horizon | Opponent Shot in Future Horizon | Clock-Ambiguous Intermediate Shot ($\pm 1\text{ s}$ of $t_a$ or $t_a + H$) |
| :---: | :---: | :---: | :---: |
| **$1.0\text{ s}$** | 83 (3.1%) | 10 (0.4%) | 299 (11.2%) |
| **$2.0\text{ s}$** | 167 (6.3%) | 19 (0.7%) | 370 (13.9%) |
| **$3.0\text{ s}$** | 242 (9.1%) | 24 (0.9%) | 362 (13.6%) |

---

## 5. Concrete Takeaways & Recommendations for Step 7b

1. **Robust Sample Power**: Enforcing $0.5\text{ s}$ grid spacing yields exactly $2,660$ independent anchor frames per horizon across the 152 `ready` goals, providing clean, non-redundant training samples.
2. **Horizon Selection & Interference**:
   - $H = 1.0\text{ s}$ provides dense positive labeling ($11.4\%$) with minimal future shot interference ($3.0\%$) and clean negative dominance ($78.5\%$).
   - $H = 2.0\text{ s}$ and $H = 3.0\text{ s}$ expand positive coverage ($22.9\%$ and $34.3\%$) while retaining strong clean negative separation ($66.2\%$ and $54.5\%$).
3. **Clock Uncertainty & Fallback Handling**: Clock ambiguity ($\pm 1.0\text{ s}$) affects $11\% - 14\%$ of anchors, and `NaN` team attributions correctly fall back to event-owner team IDs.
