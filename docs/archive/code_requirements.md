# Code Requirements Document

## 1. Purpose
This document translates [proj_req.md](/abs/path/C:/Users/Sean/Documents/Projects/ice-control/proj_req.md:1) into implementation requirements for the codebase needed to deliver the project.

The goal is to define:
- what code must be written
- how the system should be structured
- what inputs and outputs each part must support
- what assumptions are currently being made
- what questions still need confirmation before implementation begins

## 2. Project Goal
Build an end-to-end hockey analytics system that:
- ingests filtered Stathletes Big Data Cup event, tracking, and shifts CSVs
- processes them in Databricks Free Edition using PySpark DataFrame APIs only
- identifies takeaway events and the possession outcome within a short time horizon
- computes an `xT` swing value for each qualifying takeaway as the primary metric
- identifies qualifying takeaways that lead to high-`xG` shots as a secondary outcome
- aggregates those results to the player and team levels
- identifies the areas of the ice where teams generate and concede the most dangerous takeaway sequences
- exports analysis-ready data for a local Streamlit dashboard

## 3. Scope

### In Scope
- local configuration for Databricks Connect / Spark Connect development
- CSV ingestion and schema normalization
- event filtering for takeaway-related defensive sequences
- time-window event matching and tracking joins
- feature engineering for pre-takeaway and post-takeaway spatial context
- expected threat model training or inference pipeline
- downstream shot linkage and xG enrichment for takeaway-generated chances
- threat delta computation logic
- aggregated player-level and team-level outputs
- area-level spatial outputs for takeaway creation and concession
- exported data artifacts for local dashboard use
- local Streamlit app for event-level and player-level exploration

### Out of Scope
- direct web scraping or GitHub ingestion inside Databricks
- application hosting inside Databricks Free Edition
- unsupported Spark APIs such as RDD-based processing
- real-time streaming ingestion
- production-grade orchestration beyond reproducible local and Databricks workflows

## 4. Assumptions
- Source data will be manually downloaded and filtered before ingestion into Databricks storage.
- The first release will target the full available Big Data Cup 2026 dataset, with optional smaller debug subsets only if needed for smoke tests or Databricks Free Edition troubleshooting.
- The expected threat model will be implemented in Python and its outputs will be available to the ETL layer as either a lookup table, a scored dataset, or a callable local scoring step after export.
- The existing xG-related code in `../hockey_proj`, including [get_shot_embeddings_ind.py](/abs/path/C:/Users/Sean/Documents/Projects/hockey_proj/ingest_scripts/get_shot_embeddings_ind.py:1), can be reused, wrapped, or ported for downstream shot scoring or high-xG shot identification.
- The Streamlit application will read local exported files rather than querying Databricks live.
- Temporary views are not reliable enough for the workflow; intermediate persisted Delta tables are required.

## 5. Required Code Deliverables

### 5.1 Repository Structure
The codebase should be organized into the following logical areas:
- `src/ingestion/`: CSV loading, schema definitions, normalization
- `src/pipeline/`: event filtering, time-window joins, tracking joins, feature engineering
- `src/modeling/`: xT dataset preparation, model training, scoring, evaluation
- `src/xg/`: adapters or wrappers for the existing xG model assets from `../hockey_proj`
- `src/metrics/`: threat delta logic and player aggregation
- `src/export/`: local export utilities
- `src/app/`: Streamlit dashboard code
- `config/`: paths, thresholds, schema config, environment settings
- `tests/`: unit and data-contract tests
- `docs/` or root docs: setup, runbook, assumptions

This exact folder naming can change, but equivalent separation of responsibilities is required.

Implementation recommendation:
- use a module-first repository structure with notebooks optional for exploration only, because the Databricks Free Edition constraints and the need for multi-agent collaboration favor testable Python modules over notebook-centric logic

### 5.2 Databricks / Spark Requirements
The PySpark implementation must:
- use Spark Connect compatible DataFrame APIs only
- avoid RDD operations entirely
- avoid assumptions that session state will persist across idle shutdowns
- write intermediate outputs to persisted Delta tables
- support execution from VS Code through Databricks Connect

### 5.3 Ingestion Requirements
The ingestion layer must:
- read event, tracking, and shifts CSVs from configurable input locations
- define explicit schemas where practical rather than relying on full inference
- normalize column names and data types
- validate required columns before processing
- support filtering to a selected tournament, competition, team path, or explicit game subset
- emit cleaned Bronze or equivalent base tables for downstream processing

Minimum required ingestion outputs:
- cleaned events table
- cleaned tracking table
- cleaned shifts table
- run metadata log or manifest capturing source files and filter parameters

Source-driven schema expectations from the Big Data Cup 2026 dataset:
- event data includes `Team` and `Player` identifier fields, and may include `Player 2` for secondary involvement
- shifts data includes `team_name` and `Player_Id`
- tracking data includes `Team`, `Player Id`, and `Player Jersey Number`

Identifier recommendation:
- treat source player and team IDs as authoritative keys for joins and aggregation
- treat human-readable names or labels as presentation fields when available

### 5.4 Event Isolation Requirements
The event-processing layer must:
- isolate `Takeaway` events
- isolate relevant follow-up possession or recovery events using the published Big Data Cup 2026 event taxonomy, including `Play`, `Incomplete Play`, `Shot`, `Goal`, `Puck Recovery`, `Dump In/Out`, `Zone Entry`, `Faceoff Win`, and `Penalty Taken` where needed
- partition logic by at least `game_id` and `period`
- sequence events by trusted event timestamp fields
- follow the takeaway sequence until the play is dead, including terminal events such as a shot, turnover, whistle, puck out of play, or other stoppage
- mark whether a takeaway event has no qualifying follow-up event

Required configurable parameters:
- event types to include
- allowed recovery event labels
- terminal event labels that end the takeaway sequence
- high-xG threshold

Possession recommendation:
- treat the `Takeaway` event itself as establishing possession for the takeaway team at sequence start, because the dataset definition describes takeaways as steals, interceptions, and won battles that lead to a change in possession
- continue possession for that team through same-team continuation events until an explicit opponent possession-gain event occurs, such as opponent `Takeaway`, opponent `Puck Recovery`, opponent completed `Play`, opponent `Shot` or `Goal`, or another event that clearly transfers control
- if the sequence contains conflicting or insufficient evidence before the play ends, classify possession outcome as `ambiguous` and exclude it from primary possession-based formulas while retaining it in QA outputs

### 5.5 Tracking Join Requirements
The spatio-temporal join layer must:
- associate each qualifying takeaway sequence with player tracking coordinates
- capture coordinates at approximately T-minus 1.0 seconds relative to the takeaway
- capture coordinates at approximately T-plus 1.5 seconds relative to the recovery or possession outcome
- document how nearest-frame matching is performed when exact timestamps do not exist
- support joins for all 10 skaters involved in the frame if available
- identify the takeaway player and puck-carrier or possession-relevant skater where derivable from source data

The implementation must explicitly define:
- the timestamp field used as the canonical event time
- frame tolerance rules
- what happens when pre-takeaway or post-event tracking frames are missing

### 5.6 Feature Engineering Requirements
The feature layer must create, at minimum:
- pre-takeaway coordinates
- post-recovery or post-possession coordinates
- team in possession before the takeaway
- team in possession after the follow-up event
- takeaway player identity
- opposing puck-carrier identity if available
- game, period, and event identifiers
- elapsed time between takeaway and follow-up event
- flags for missing tracking data
- flags for ambiguous possession outcome
- danger context features such as zone, lane, distance to goal, and downstream attack outcome if derivable from source data
- downstream shot linkage fields, including shot event identifier, shot timestamp offset, shot coordinates, and shot `xG` if available
- spatial bucketing fields for takeaway origin and concession analysis, including a hexbin identifier

If the xT model requires additional features, those must be created in a reproducible feature-preparation step rather than ad hoc inside notebooks.

### 5.7 xT Model Requirements
The modeling layer must provide a reproducible method to calculate expected threat before and after the takeaway sequence.

Minimum requirements:
- define target variable and training label methodology
- define feature set used by the xT model
- define spatial representation method
- provide a repeatable training script or notebook-to-script equivalent
- persist model artifacts or scored lookup outputs for reuse
- provide evaluation metrics appropriate to the modeling choice

The implementation must support scoring for:
- opponent pre-takeaway threat
- opponent post-recovery threat
- takeaway team post-takeaway threat

Open design allowance:
- the xT model may be grid-based, probabilistic, Markov-derived, or a supervised ML approximation, provided the chosen method is documented and consistent with the threat delta formulas below

### 5.8 xG Integration Requirements
The codebase must integrate with the existing xG work in `../hockey_proj` to identify takeaways that lead to dangerous shots.

Minimum requirements:
- inventory the reusable xG assets in `../hockey_proj`
- define whether the takeaway project will call those assets directly, port the logic into this repo, or consume precomputed shot `xG`
- produce a repeatable scoring or enrichment path for downstream shots associated with takeaway sequences before the play ends
- define a configurable threshold for what counts as a high-`xG` shot
- preserve both the raw downstream shot `xG` value and the high-`xG` flag in output datasets

Preferred implementation direction:
- wrap or port reusable Python-based components first, especially [get_shot_embeddings_ind.py](/abs/path/C:/Users/Sean/Documents/Projects/hockey_proj/ingest_scripts/get_shot_embeddings_ind.py:1), rather than rebuilding an unrelated xG workflow
### 5.9 Threat Delta Logic Requirements
The metrics layer must implement the following formulas exactly as configurable business logic:

Scenario A: Takeaway team establishes possession
- `net_value = xT_takeaway_team_post_takeaway + xT_opponent_pre_takeaway`

Scenario B: Opponent retains or regains possession
- `net_value = xT_opponent_pre_takeaway - xT_opponent_post_recovery`

The code must:
- classify each takeaway into one of the supported possession outcomes
- store the selected formula path used for each record
- preserve the component xT values used in the calculation
- preserve downstream shot `xG` and high-`xG` indicators when present
- produce a takeaway-level output table with the final threat delta

### 5.10 Aggregation Requirements
The aggregation layer must produce:
- a player-level table grouped by takeaway player name and stable player identifier if available
- a team-level table grouped by team name and stable team identifier if available
- area-level tables describing where teams generate and concede dangerous takeaway sequences

Minimum player-level output columns:
- player identifier
- player name
- takeaway count
- qualifying takeaway count
- average threat delta
- total threat delta
- median threat delta
- share of takeaways leading to team possession
- share of takeaways with missing follow-up or tracking data
- count of takeaways leading to shots
- count of takeaways leading to high-`xG` shots
- average downstream shot `xG`

Minimum team-level output columns:
- team identifier
- team name
- takeaway count
- qualifying takeaway count
- average threat delta
- total threat delta
- median threat delta
- share of takeaways leading to team possession
- count of takeaways leading to shots
- count of takeaways leading to high-`xG` shots
- average downstream shot `xG`

Minimum area-level output columns:
- team identifier
- team name
- area identifier
- area type
- takeaways generated in area
- takeaways conceded in area
- total `xT` swing generated in area
- total `xT` swing conceded in area
- count of high-`xG` shots generated from takeaways in area
- count of high-`xG` shots conceded from takeaways in area
- average downstream shot `xG` generated in area
- average downstream shot `xG` conceded in area

Optional but recommended:
- per-60 or rate-normalized metrics if ice-time data is reliable from shifts
- confidence or sample-size warnings for low-volume players or teams
- separate hexbin summaries for origin location of the takeaway and location of the downstream shot

### 5.11 Export Requirements
The export layer must:
- materialize final tables from Databricks
- export dashboard-ready files locally in a documented format
- support at least one efficient analytics format such as Parquet
- optionally support CSV for easy inspection
- include versioning or run-date metadata in outputs

Minimum exported datasets:
- takeaway-level events dataset
- player-level aggregate dataset
- team-level aggregate dataset
- area-level aggregate dataset
- lookup or metadata dataset needed by the dashboard

### 5.12 Streamlit App Requirements
The Streamlit app must run locally and provide:
- a player summary view
- a team summary view
- a takeaway event detail view
- an area analysis view
- filters for player, team, game, and possession outcome if data allows
- visual display of pre-takeaway and post-possession spatial context
- summary metrics for dangerous takeaway generation
- summary metrics for takeaways that lead to high-`xG` shots
- spatial views showing where teams create and give up the most dangerous takeaway sequences
- explanatory text for how threat delta is defined
- full-skater frame visualizations for qualifying takeaway sequences when tracking coverage is available

Recommended interface sections:
- overview page
- player explorer
- team explorer
- event explorer
- area explorer
- methodology page

The app must not depend on live Databricks connectivity for normal use.

## 6. Non-Functional Requirements

### Reliability
- Each pipeline stage must be rerunnable without manual notebook state.
- Intermediate outputs must be persisted with deterministic names or run IDs.

### Performance
- The pipeline must support a filtered dataset subset that fits within Databricks Free Edition limits.
- Expensive joins should be partition-aware and avoid unnecessary wide shuffles where possible.

### Maintainability
- Business rules and thresholds must live in config, not hard-coded across multiple files.
- Core transformations should be implemented in Python modules, not only notebooks.

### Testability
- Unit tests are required for formula logic, schema checks, and event classification helpers.
- Data validation checks are required for critical columns and join completeness.

### Reproducibility
- The codebase must document environment setup, dependency installation, and run order.
- Model artifacts and exported datasets must be traceable to source subset and parameter settings.

## 7. Suggested Implementation Units

### Module A: Environment and Config
- Databricks connection setup
- path and threshold configuration
- shared constants for event labels and timing windows

### Module B: Bronze Ingestion
- raw CSV loading
- schema normalization
- filtered subset creation

### Module C: Silver Event Sequence Builder
- takeaway isolation
- follow-up event matching
- possession outcome labeling

### Module D: Silver Tracking Snapshot Builder
- pre-takeaway frame extraction
- post-recovery frame extraction
- frame quality flags

### Module E: Gold Threat Scoring
- xT scoring inputs
- threat delta calculation
- takeaway-level enriched table

### Module F: Gold xG Enrichment
- downstream shot linkage
- xG scoring or enrichment using reusable `hockey_proj` assets
- high-xG shot flagging

### Module G: Gold Aggregation
- player-level and team-level rollups
- area-level rollups for generated and conceded danger
- export-ready summary table

### Module H: Local App
- data loading
- filtering and visualization
- player, team, event, and area pages

## 8. Required Tests

### Unit Tests
- threat delta formula selection and calculation
- event window matching behavior
- timestamp tolerance logic for tracking frame selection
- aggregation correctness for grouped player metrics
- downstream shot linkage behavior
- high-`xG` threshold flagging
- hexbin bucketing logic

### Data Contract Tests
- required columns exist after ingestion
- event timestamps are parseable
- player and team keys required for joins are non-null at expected rates
- downstream shot linkage fields are populated at expected rates when shot events exist
- exported datasets contain required fields

### Smoke Tests
- one-command or one-script run for a small filtered subset
- Streamlit app starts successfully against exported local data

## 9. Required Documentation
The code deliverable should include:
- local setup instructions
- Databricks extension and connect setup notes
- data placement instructions for local and Databricks storage
- pipeline run order
- model methodology summary
- dashboard usage guide
- known limitations and data caveats

## 10. Requirements Package Structure
The final requirements package should be delivered as:
- a short top-level index doc
- a pipeline requirements doc
- a model requirements doc
- a dashboard requirements doc

## 11. Recommended Next Document
After the requirements package is finalized, the next useful artifact should be a technical design doc with:
- exact table schemas
- transformation flow by stage
- xT methodology choice
- file and module naming
- run commands
- test plan mapped to implementation
