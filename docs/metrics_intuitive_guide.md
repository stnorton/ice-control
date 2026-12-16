# Reader's Guide (Non-Technical): NHL xGoal Control

This plain-English interpretation guide mirrors **Tab 5 (Reader's Guide)** of the interactive Goal Explorer (`outputs/explorer/index.html`), explaining what powers the tool, what feeds every 0–100 bar, and how coaches, scouts, and fans should read the dashboard without falling into small-sample or goal-only traps.

---

## 0. What Was Done (Plain-English Walkthrough)

This tool combines **NHL 10 Hz player- and puck-tracking clips** around scored goals with **all-play 5v5 play-by-play (PBP) shots and shift charts** across two seasons: the complete **2024–25** season (82 games per team, 1,312 NHL games) and the in-progress **2026–27** season (~30–34 games per team, 509 games so far). Everything runs in four intuitive steps anchored to full-season 5v5 context:

1. **Ice Control (Time-to-Ice / TTI):** Using each skater's position, skating speed, and direction *strictly before the shot is released*, the model asks who can skate to every 5-foot spot in the offensive zone first.
2. **Shot Danger (Statsyuk xG):** Maps how likely a shot from every offensive-zone spot is to become a goal based on historical NHL shot distance, angle, and shot type.
3. **Weighted Value (Default Goal-Analysis Surface):** Multiplies Ice Control by Shot Danger at every spot on the ice so harmless perimeter possession fades out and open slot or net-front ice lights up.
4. **2-Second Shot Access ML + All-Play 5v5 Anchor:** A machine-learning model asks *"How likely is a shot in the next 2 seconds, and which attacker can actually receive a pass and pull the trigger?"* — then anchors goal clips to all-play 5v5 shot rates, expected goals, and shift minutes so no team is judged on goal highlights alone.

---

## 1. What Feeds Each Metric in the Simplified View (Tab 1: Overview & Strength)

Tab 1 turns all 5v5 team and skater signals into **0–100 NHL percentiles** (`50` = league/position average, `100` = best; **higher is always better** with zero sign flips).

### Team 5v5 Pillars & Overall Composites
- **Team Offense (50% / 50%):** **50%** all-play 5v5 expected goals created per 60 minutes (`xGF/60`) + **50%** exposure-coupled offensive space (how often the team generates 5v5 shots multiplied by how much dangerous offensive-zone ice it controls before goals).
- **Team Defense (50% / 50%):** **50%** all-play 5v5 expected goals allowed per 60 minutes (`xGA/60`, flipped so fewer chances allowed = higher score) + **50%** exposure-coupled defensive space allowed (flipped so tighter slot coverage and fewer shots allowed = higher score).
- **Team Goaltending:** 5v5 Goals Saved Above Expected (`GSAx = xGA − GA`) — positive means goalies stopped more than average shot quality predicted.
- **Team Finishing:** 5v5 Goals For minus Expected Goals For (`GF − xGF`) — captures shooting talent or hot/cold finishing streaks above shot quality.
- **Team Overall Modes:**
  - *Skater Strength* = **50% Offense / 50% Defense** (evaluates pure 5v5 skater process without goalie or shooting-percentage swings).
  - *Total Strength* = **40% Offense / 40% Defense / 15% Goaltending / 5% Finishing** (reflects total 5v5 results while heavily weighting process over noisy finishing).

### Skater 5v5 Pillars (Scored Separately for Forwards vs. Defensemen)
- **Finishing Threat (50% / 30% / 20%):** **50%** all-play 5v5 individual expected goals per 60 minutes (`ixG/60`) + **30%** Empirical-Bayes-shrunk (`k = 15`) personal 2-second ML scoring opportunity (`O_i_ml`) + **20%** EB-shrunk personal share of the team's on-ice opportunity (`O_i_ml_share`), balancing full-sample 5v5 shooting danger with high-leverage goal-clip timing (falls back to `60% / 40%` when `ixG/60` is unavailable).
- **Play Driving & Space (40% / 35% / 25%):** **40%** on-ice `xGF/60` + **35%** EB-shrunk on-ice team ML opportunity + **25%** EB-shrunk personal dangerous space created off-puck (`k = 15`).
- **Defensive Prevention (50% / 25% / 25%):** **50%** on-ice `xGA/60` (flipped) + **25%** EB-shrunk context-adjusted opponent dangerous space allowed while on ice (flipped) + **25%** EB-shrunk personal dangerous space controlled or denied by that defender (`k = 15`).
- **Position-Specific Overall Composites & Guardrails:**
  - *Forwards:* **35%** Finishing Threat / **40%** Play Driving & Space / **25%** Defensive Prevention.
  - *Defensemen:* **10%** Finishing Threat / **35%** Play Driving & Space / **55%** Defensive Prevention.
  - *Outlier Capping:* Every component and pillar z-score is winsorized to `[-3.0, +3.0]` before combining so a single noisy outlier cannot dominate an overall rating.

---

## 2. How to Read the Dashboard & Why Weighted Value Is Default

- **0–100 Percentiles & Color Bands:** Every bar and dot on Tab 1 sits on a 0–100 scale (`50` = median, defensive metrics already flipped so `95` = elite suppression):
  - **85–100 Emerald:** Elite
  - **65–85 Sky:** Above average
  - **45–65 Slate:** Average
  - **25–45 Amber:** Below average
  - **0–25 Rose:** Bottom quartile
- **Power Matrix Quadrants:**
  - *Teams* plot **Offensive Creation** (horizontal) vs. **Defensive Suppression** (vertical) with bubble color = Goaltending: **Two-Way Dominant** (Top-Right), **Defense-First** (Top-Left), **Run-and-Gun** (Bottom-Right), **Outplayed Both Ways** (Bottom-Left).
  - *Forwards* plot Finishing vs. Play Driving; *Defensemen* plot Play Driving vs. Defense (`382` qualified Forwards and `219` qualified Defensemen in 2024–25; `153` F and `128` D so far in 2026–27).
- **Style & Role Badges:** Plain-English scouting labels summarizing each team or skater's pillar mix (e.g., `Volume Machine` = elite offense + defense with below-average saves; `Tight Defense + Goalie` = strong suppression + saves; `Goalie-Carried` = weak defense rescued by elite saves; `Skater-Driven` / `Complete Two-Way` / `Two-Way Star` / `Elite Two-Way D`).
- **Why Weighted Value (`C_A · q`) Is the Default Goal-Analysis Surface:**
  - *Raw ice control concentrates away from the net:* NHL defenses pack 4–5 skaters into the home-plate slot while conceding the blue line and outer boards. Because raw ice control only asks *"who can skate there first?"*, offenses routinely control `85–100%` of the perimeter and only `20–55%` of the crowded slot.
  - *Perimeter vs. slot in practice:* Multiplying dynamic ice control by static shot danger down-weights harmless blue-line control (`0.95 × 0.015 ≈ 0.014`, faint) and spotlights dangerous slot ice (`0.45 × 0.25 ≈ 0.113`, **~8× larger threat**).
  - *Rollup to team spatial threat:* Averaging Weighted Value across all 219 shootable offensive-zone cells produces the clip-level spatial threat metric, making **Weighted Value** the default Tab 2 playback layer and Tab 3 leaderboard baseline.

---

## 3. Uncertainty, Sample Size & Limitations (How Not to Misread It)

- **Confidence Pills (`High` / `Medium` / `Low`, Season-Scaled + Two-Way Goal Minimums):**
  - *Skaters (Full Season, e.g. `2024–25`):* **`High`** (`500+` 5v5 min, `40+` total tracked goals, and `12+` GF & `12+` GA) = full-season regulars; **`Medium`** (`300+` 5v5 min, `25+` total goals, and `8+` GF & `8+` GA, qualified) = role or injury-shortened skaters; **`Low`** (down to `100+` min or below side/total goal gates) = small-sample noise, mapped onto the qualified peer distribution without distorting league averages.
  - *In-Progress Season Scaling (`2026–27`):* Thresholds scale proportionally by `season_fraction = clip(max_team_5v5_TOI / 4000, 0.25, 1.0)` (so `2026–27` uses `200+` min / `17+` total / `5+` per side for **`High`**, `125+` min / `11+` total / `3+` per side for **`Medium`**, and `40+` min for **`All`**). Goal-conditioned metrics are Empirical-Bayes shrunk (`k = 15`) toward position-group peer means and z-scores are capped at `[-3, +3]`.
  - *Teams:* **`High`** = minimum goal support for and against plus `>= 60%` clip coverage; **`Medium`** = at least one role supported and `>= 40%` coverage; else **`Low`**.
- **Full Season (`2024–25`, 82 GP) vs. Early / In-Progress Season (`2026–27`, ~32 GP):**
  - Over ~30–34 games, **Finishing (`GF − xGF`)** and **Goaltending (`GSAx`)** swing wildly on a handful of hot or cold shooting/save nights, whereas skating and shot-generation volume (`xGF/60`, `xGA/60`) stabilize much faster. Always check Confidence Pills before drawing conclusions on an in-progress season.
- **Goals-Only Tracking Caveat (Collider Bias in Plain English):**
  - Tracking frames only exist for plays that ended in a goal — not shots the goalie saved or shooters missed. On goals against, a low defensive space number by itself is ambiguous: it can mean tight defense forcing low-danger shots, OR soft perimeter goals slipping past a cold goalie. That is why Tab 1 blends tracking with all-play `xGF/60` and `xGA/60`, and Tab 3 pairs tracking with `GA/60`, `GSAx`, and reweighted estimates.
- **Strictly 5v5 Scope on Tab 1:**
  - Every bar and dot on Tab 1 covers **5v5 play with goalies in net** (Power Play, Penalty Kill, 3v3 OT, and empty-net situations are excluded; use Tab 3's Stratum filter to inspect PP and SH).

---

## 4. Plain-English Metric Cheat Sheet

| Metric | Everyday Hockey Translation | High vs. Low Means... | Watch Out For... |
| :--- | :--- | :--- | :--- |
| **Shot Danger (`q`)** | How dangerous a shot would be if an attacker shot right now from that spot. | High = prime slot/net-front; Low = perimeter/boards. | Doesn't ask whether a pass lane is open. |
| **Raw Ice Control (`C_A`)** | Chance attacking skaters reach a spot before defenders do. | High = wide-open ice; Low = boxed out. | Concentrates near the blue line because defenses pack the slot. |
| **Weighted Value (`C_A · q`)** | **Default playback layer:** Ice Control × Shot Danger at every spot. | Bright = dangerous slot ice pried open; Faint = guarded slot or harmless perimeter. | Ignores pass-lane clearance (see 2s ML Opportunity). |
| **Valuable-Space Amount (`B_A`)** | Average Weighted Value controlled across the 219 shootable offensive-zone spots. | Offense: high = big dangerous footprint. Defense (GA): **LOW = tighter defense**. | Goal-conditioned only; low GA space can still pair with high GA/60 if saves are poor. |
| **Avg Controlled Quality (`avg_q_controlled`)** | Average shot danger per unit of ice the offense controls. | High = compact rush/slot threats (SH); Low = spread perimeter (PP). | Measures quality concentration, not total controlled area. |
| **2s ML Finisher Access (`F_i` ML)** | ML probability a shot occurs within 2s AND this skater takes it. | High = primary carrier or open backdoor trigger. | Conditioned on pre-goal clips. |
| **Team ML Opportunity (`O_A` ML)** | Expected shot quality reachable in the next 2s given puck & lanes. | High = imminent, reachable high-danger shot; Low = guarded perimeter. | Can spike sharply in the final 1.0s before release. |
| **Finisher Share (`O_i_ml_share`)** | Fraction of the team's 2s ML opportunity belonging to one skater. | High (`>35%`) = focal finisher; Low = decoy or space driver. | Low share doesn't mean low value — check `B_i` for off-puck space creation. |
| **Skater Defensive Space (`B_i` def)** | Valuable OZ ice controlled/denied by an individual defending skater. | **SIGN FLIP:** **HIGH = strong coverage & gap control**. | Opposite direction from team `goals_against` `B_A`! Always check on-ice `GA/60` + `GSAx`. |
| **5v5 `GA/60` & `GF/60`** | True all-play 5v5 goals allowed or scored per 60 minutes from shift sweeps. | Unconditional 5v5 rate across all games. | Includes finishing and goalie variance; pair with `xGA/60` and `GSAx`. |
| **5v5 `GSAx` (`xGA − GA`)** | Goals Saved Above Expected during a team or skater's 5v5 minutes. | Positive = goalie saving above expected; Negative = leaky. | Reflects goalie performance, not skater gap coverage alone. |
| **`PS_team_own` & `IPW_c03`** | Goal-clip space reweighted to match all-play 5v5 shot mix. | Removes ~72–83% of distance bias & ~89% of rebound skew. | Cannot observe tracking frames from saved or missed shots. |
| **`exposure_coupled_B_oz`** | All-play 5v5 Shots/Game multiplied by reweighted `B_A`. | Combines shot-volume pace with spatial looseness. | Sensitive to shot-volume pace; read alongside standalone `B_A` and `GA/60`. |

---

## 5. Real 2024–25 NHL Archetypes (Full-Season Verified Numbers)

- **Tab 1 Strength Standouts (`outputs/strength/strength_summary.json`):**
  - **Teams:** **CAR** (`100.0` overall total & `#1` skater strength, `96.8` Off / `96.8` Def) earns **`Volume Machine`** — dominating 5v5 play despite `19.4`th-pct goaltending (`-6.18` GSAx). **FLA** ranks `#2` (`96.8` overall, `100.0` Def, `Volume Machine`), **EDM** ranks `#3` (`93.6` overall, `100.0` Off / `74.2` Def, **`Skater-Driven`**), **LAK** ranks `#4` (`90.3` overall, `93.6` Def / `87.1` Goaltending, **`Tight Defense + Goalie`**), while **ANA** (`6.5` overall total, `0.0` Def, `93.6` Goaltending / `+32.48` GSAx) exemplifies **`Goalie-Carried`**.
  - **Top High-Confidence Skaters:** Among `High`-confidence forwards, **Brady Tkachuk** (OTT, L, `99.7` overall, `#2` F, `985` min / `52` goals) and **Zach Hyman** (EDM, L, `99.5` overall, `#3` F, `1,080` min / `75` goals) headline as `Two-Way Star` drivers. Among `High`-confidence defensemen, **Evan Bouchard** (EDM, `100.0` overall, `#1` D, `1,524` min / `95` goals) and **Miro Heiskanen** (DAL, `99.5` overall, `#2` D, `971` min / `64` goals) lead as `Elite Two-Way D`.
- **High-Share Net-Front Finishers vs. Space Drivers (Tab 3 Advanced Metrics):**
  - **Brady Tkachuk** (OTT, `O_i_ml = 0.0442`, `42.1%` share across 25 attacking goals) and **Zach Hyman** (EDM, `O_i_ml = 0.0375`, `36.5%` share across 38 attacking goals) anchor interior finishing gravity; **Nico Hischier** (NJD, `B_i = 0.0065`, `O_i_ml = 0.0346`, `38.6%` share, `2.57` on-ice GF/60) pairs both traits; **Jack Quinn** (BUF, `B_i = 0.00722`) and **Pius Suter** (VAN, `B_i = 0.00686`, `40.7%` ML share, `3.09` GF/60) lead offensive spatial control.
- **Team 5v5 Defense, Goaltending & Situation Contrasts:**
  - **WPG & LAK (Tight Spatial Defense + Elite Goalies):** Low reweighted space allowed (`PS_team_own B_A = 0.0235`), low 5v5 `GA/60` (`1.74` and `1.86`), and huge positive `GSAx` (`+39.4` for WPG, `+28.5` for LAK).
  - **PHI (Leaky Goaltending / Non-Spatial):** Moderate reweighted `B_A = 0.0242`, yet high `2.87 GA/60` driven by `GSAx = -23.7`.
  - **SJS (Perimeter Volume + Below-Avg Saves):** Low `PS_team_own B_A = 0.0235` on goals against, yet `3.06 GA/60` and `GSAx = -6.6`.
  - **Situation Contrast:** **Power Play** averages huge perimeter ice control (`B_A = 0.0284`, avg controlled quality `0.0471`); **5v5** sits at `B_A = 0.0243` (`0.0486`); **Short-Handed** has low total ice (`B_A = 0.0200`) but lethal breakaway/rush quality per controlled cell (`0.0552`).

---

## 6. How to Read the 2×2 Collider Quadrant & Sign Flip (Tab 3)

Pairing tracking space `B_A` with all-play `GA/60` and `GSAx` on Tab 3 separates defensive structure from goaltending — and watch the **sign flip** between teams and individual defenders:

- **Sign-Flip Rule (Tab 3 Advanced Tables):**
  - *Team `goals_against` `B_attack_*`:* **LOWER is better** — less opponent danger allowed before a goal against (left side of plot).
  - *Player `defending_buildup` `B_i_*`:* **HIGHER is better** — more opponent danger controlled or denied by that defender (right side of plot). *(Tab 1 already flips everything so higher is always better.)*
- **The Four Defensive Quadrants:**
  - **Top-Left (Low Team `B_A`, High `GA/60`):** *Leaky Goaltending / Non-Spatial* — opponents aren't controlling huge dangerous space before scoring, yet goals go in at a high rate (negative `GSAx` or high shot volume).
  - **Top-Right (High Team `B_A`, High `GA/60`):** *Structural Coverage Breakdowns* — opponents routinely control valuable OZ ice in goal buildups AND convert it into high `GA/60`.
  - **Bottom-Left (Low Team `B_A`, Low `GA/60`):** *Tight Spatial Defense* — best defensive quadrant for teams (e.g., WPG, LAK).
  - **Bottom-Right (High Team `B_A`, Low `GA/60`):** *Goalie Bailing Out Loose Coverage* — opponents control lots of dangerous ice when they score, yet `GA/60` stays low thanks to strong goaltending (`GSAx > 0`).

---

## 7. What Reweighted Numbers Can & Cannot Fix — Do / Don't Checklist

Because raw goal clips over-represent close-range shots, rebounds, and soft leaks compared to all `93,805` 5v5 shots (2024–25), **`PS_team_own`**, **`IPW_c03`**, and player **`ipw_stratum5`** down-weight weird rebounds and up-weight perimeter shots, removing **72–83%** of shot-distance bias and **76–85%** of observable shot-quality bias. However, **tracking frames from saved shots and missed shots are not in our dataset**, so neither raw nor reweighted goal-tracking metrics can see non-goal plays like wide-open backdoor passes that opponents fan on or goalies rob.

- **DO** start on **Tab 1** for quick 0–100 scouting, and always check **Confidence Pills** (especially in partial-season 2026–27).
- **DO** inspect **Play-Context-Reweighted** (`PS_team_own` / `IPW_c03`) alongside **All-Play 5v5 `GA/60` & `GSAx`** on Tab 3.
- **DO** use the **High-Support Filter (`>= 25` goals & `>= 300` min 5v5 TOI)** when comparing individual finishers and space drivers, and check **95% CIs** and **ESS** before splitting tiny differences.
- **DO** remember the Tab 3 defending sign flip: **team `goals_against` `B_attack_*` is LOWER = better**, whereas **player `defending_buildup` `B_i_*` is HIGHER = better**.
- **DON'T** treat goal-conditioned `B_A` or `O_A` as true all-play per-60 rates, or treat single-player frozen/removal counterfactual deltas as additive WAR/xGAR credit.
- **DON'T** interpret open-ice TTI (`C_i`) as immediate stick possession, and don't compare pooled `all_situations` numbers across teams with different PP/SH shares.
