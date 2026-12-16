# Pipeline Requirements

## 1. Purpose
This document defines the data ingestion, transformation, enrichment, aggregation, and export requirements for the dangerous-takeaway pipeline.

## 2. Scope
The pipeline must:
- ingest Big Data Cup 2026 event, tracking, and shifts CSVs
- normalize and validate source schemas
- identify `Takeaway`-started possession sequences
- follow each sequence until the play is dead
- join tracking context for all skaters where available
- compute sequence-level `xT` swing
- link downstream shots and enrich them with `xG`
- aggregate outputs to player, team, and area levels
- export dashboard-ready Parquet datasets

## 3. Source Data Requirements

### Event Data
Required source fields include:
- date
- home and away team labels
- period
- clock
- team
- player
- event
- x and y coordinates
- detail fields
- player 2
- secondary coordinates when present

Supported event taxonomy must include:
- `Takeaway`
- `Puck Recovery`
- `Play`
- `Incomplete Play`
- `Shot`
- `Goal`
- `Dump In/Out`
- `Zone Entry`
- `Faceoff Win`
- `Penalty Taken`

### Tracking Data
Required source fields include:
- image or game identifier
- period
- game clock
- player or puck flag
- team
- player id
- jersey number when available
- rink x and y location
- rink z location

### Shifts Data
Required source fields include:
- game identifier
- team identifier
- player identifier
- shift number
- period
- shift start and end clock
- shift length

## 4. Key Identifier Rules
- Use source team and player IDs as authoritative join keys.
- Use names and labels only for presentation when they exist.
- Preserve raw IDs through every pipeline stage.

## 5. Ingestion Requirements
- Read all available Big Data Cup 2026 source files from configurable local or Databricks-managed paths.
- Use the full available dataset for v1 unless a smaller subset is needed temporarily for debugging.
- Define explicit schemas where practical.
- Validate required columns before downstream processing.
- Normalize column names and data types.
- Persist cleaned Bronze tables for events, tracking, and shifts.
- Persist a run manifest containing source files, load timestamp, and config values.

## 6. Sequence Construction Requirements
- Start a sequence at each `Takeaway` event.
- Treat the takeaway as a possession gain by the takeaway team at sequence start.
- Continue the sequence through subsequent events in order within the same game and period until the play is dead.
- Terminal events include at minimum:
  - `Shot`
  - `Goal`
  - explicit opponent possession gain
  - whistle-driven stoppage
  - puck out of play
  - other documented terminal states
- Track whether the sequence ends with a shot, possession loss, stoppage, or ambiguity.

## 7. Possession Logic Requirements
- Carry possession forward for the takeaway team through same-team continuation events.
- Transfer possession when an explicit opponent possession-gain event occurs, including opponent `Takeaway` or `Puck Recovery`.
- Allow event-type heuristics for cases such as completed plays, failed plays, dumps, and recoveries.
- If possession cannot be resolved confidently before the play ends, classify the sequence as `ambiguous`.
- Exclude `ambiguous` outcomes from primary possession-based metrics while retaining them in QA outputs.

## 8. Tracking Join Requirements
- Join tracking frames for all skaters and the puck where data is available.
- Capture a pre-takeaway snapshot at approximately T-minus 1.0 seconds.
- Capture an early post-takeaway snapshot at approximately T-plus 1.5 seconds.
- Capture downstream shot-frame context when the sequence ends in a shot.
- Define nearest-frame matching rules and tolerances explicitly.
- Preserve frame-quality flags for missing or low-confidence matches.

## 9. Feature Engineering Requirements
Minimum sequence-level features must include:
- game identifier
- period
- sequence identifier
- takeaway event identifier
- takeaway team identifier
- takeaway player identifier
- opponent player identifier when derivable
- pre-takeaway coordinates
- post-possession coordinates
- takeaway-origin hexbin identifier
- downstream shot hexbin identifier when present
- possession outcome
- terminal event type
- sequence duration
- downstream shot flag
- downstream shot event identifier
- downstream shot `xG`
- high-`xG` shot flag
- tracking completeness flags
- ambiguity flags

## 10. xT and xG Enrichment Requirements
- Score `xT` for opponent pre-takeaway state.
- Score `xT` for takeaway-team post-takeaway state when possession is established.
- Score `xT` for opponent post-recovery state when the opponent regains control.
- Link downstream shots generated before the play ends.
- Enrich linked shots with `xG` using reusable assets from `../hockey_proj` or a compatible port.
- Flag high-`xG` shots where `xG > 0.2`.

## 11. Metric Calculation Requirements

### Scenario A
Takeaway team establishes possession:
- `net_value = xT_takeaway_team_post_takeaway + xT_opponent_pre_takeaway`

### Scenario B
Opponent retains or regains possession:
- `net_value = xT_opponent_pre_takeaway - xT_opponent_post_recovery`

### Required Output Fields
- formula path used
- all component `xT` values
- final `xT` swing
- downstream shot `xG` when present
- high-`xG` flag when present

## 12. Aggregation Requirements

### Player-Level
- takeaway count
- qualifying takeaway count
- average `xT` swing
- total `xT` swing
- median `xT` swing
- share leading to maintained team possession
- count leading to shots
- count leading to high-`xG` shots
- average downstream shot `xG`

### Team-Level
- takeaway count
- qualifying takeaway count
- average `xT` swing
- total `xT` swing
- median `xT` swing
- share leading to maintained team possession
- count leading to shots
- count leading to high-`xG` shots
- average downstream shot `xG`

### Area-Level
- team and area identifiers
- takeaways generated in area
- takeaways conceded in area
- total `xT` swing generated in area
- total `xT` swing conceded in area
- count of high-`xG` shots generated from takeaways in area
- count of high-`xG` shots conceded from takeaways in area
- average downstream shot `xG` generated in area
- average downstream shot `xG` conceded in area

## 13. Export Requirements
- Export final datasets in `Parquet` format.
- Support optional CSV debug exports only if needed.
- Include run-date or version metadata.

Minimum exports:
- takeaway-level events
- player-level aggregates
- team-level aggregates
- area-level aggregates

## 14. Technical Constraints
- Use Spark Connect compatible DataFrame APIs only.
- Do not use RDD-based operations.
- Persist intermediate outputs to Delta tables rather than relying on temporary session state.
- Keep transformation logic in Python modules rather than notebooks where possible.

## 15. Testing Requirements
- unit tests for possession logic
- unit tests for sequence termination logic
- unit tests for `xT` formula selection
- unit tests for shot linkage and high-`xG` flagging
- unit tests for hexbin assignment
- data-contract tests for required source and output columns
- smoke test for a full pipeline run
