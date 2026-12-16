# Model Requirements

## 1. Purpose
This document defines the modeling requirements for the dangerous-takeaway project, including the primary `xT` methodology and the secondary `xG` integration path.

## 2. Modeling Goals
- quantify the threat swing created by each takeaway sequence
- identify which takeaway sequences lead to dangerous shots
- support player-, team-, and area-level ranking outputs

## 3. Primary Metric
The primary project metric is takeaway-driven `xT` swing.

The modeling layer must support:
- opponent pre-takeaway threat scoring
- takeaway-team post-takeaway threat scoring
- opponent post-recovery threat scoring when the opponent regains possession

## 4. xT Requirements

### v1 Modeling Direction
- Start with a simple spatial baseline for `xT`.
- Keep the first version easy to validate and easy to rerun.
- Reserve a more advanced Markov-style or richer state-based implementation for a later iteration.

### Minimum Method Requirements
- define the target variable clearly
- define the scoring state clearly
- define feature inputs clearly
- define how rink coordinates are normalized or orientation-corrected
- define how possession state affects the scored side
- provide a repeatable training or scoring script
- persist model artifacts or lookup outputs for reuse

### Acceptable v1 Approaches
- grid-based expected threat surface
- zone and coordinate-based transition baseline
- simple possession-state probability model

The chosen method must be documented well enough that another agent can reproduce it.

## 5. xT Input Features
The model design must be able to use, at minimum:
- event coordinates
- normalized rink position
- possession side
- game state context if available
- sequence phase such as pre-takeaway or post-takeaway

Optional v1 features may include:
- skater density
- puck location
- lane or distance-to-goal features
- pressure proxies derived from tracking

## 6. xT Output Requirements
The xT layer must output:
- `xT_opponent_pre_takeaway`
- `xT_takeaway_team_post_takeaway`
- `xT_opponent_post_recovery`
- model version identifier
- feature version identifier

## 7. Threat Delta Logic

### Scenario A
Takeaway team establishes possession:
- `net_value = xT_takeaway_team_post_takeaway + xT_opponent_pre_takeaway`

### Scenario B
Opponent retains or regains possession:
- `net_value = xT_opponent_pre_takeaway - xT_opponent_post_recovery`

### Ambiguous Cases
- If the possession path cannot be resolved confidently, do not force a primary formula assignment.
- Preserve these cases separately for QA and possible later review.

## 8. xG Requirements
The project must also identify takeaway sequences that lead to high-`xG` shots before the play ends.

### Integration Direction
- Reuse existing `xG`-related work from `../hockey_proj` where practical.
- Prefer wrapping or porting reusable Python logic before rebuilding a separate xG workflow.
- Preserve compatibility with downstream shot records linked from the takeaway pipeline.

### Existing Asset Reference
The current codebase can draw on [get_shot_embeddings_ind.py](/abs/path/C:/Users/Sean/Documents/Projects/hockey_proj/ingest_scripts/get_shot_embeddings_ind.py:1) as a reuse candidate, though the takeaway project should focus on shot scoring or enrichment rather than embedding generation unless embeddings are directly useful.

### High-xG Definition
- A high-`xG` shot is any linked shot with `xG > 0.2`.

## 9. Model Reuse and Packaging Requirements
- Package xT and xG scoring so the pipeline can call them repeatably.
- Avoid notebook-only modeling logic for production workflow steps.
- Version model artifacts and keep metadata on training inputs and parameters.
- Make the scoring interface clear enough for parallel agent work.

## 10. Evaluation Requirements

### xT Evaluation
- provide sanity checks on spatial outputs
- compare high-threat and low-threat regions for face validity
- document limitations of the simple v1 baseline

### xG Evaluation
- confirm linked downstream shot records receive valid `xG`
- validate high-`xG` threshold behavior
- document whether `xG` is consumed directly, recalculated, or ported from `hockey_proj`

## 11. Data Dependencies
The modeling layer depends on:
- event sequences derived from the takeaway pipeline
- normalized location features
- possession outcome labels
- linked downstream shot events
- optional tracking-derived features

## 12. Deliverables
- repeatable xT scoring module or script
- repeatable xG enrichment module or adapter
- model documentation for assumptions and limitations
- versioned outputs consumable by the pipeline and dashboard
