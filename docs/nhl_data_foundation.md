# NHL data foundation: Step 2

Implemented October 13, 2026. This stage builds an audited pilot and maps
observed NHL shots into the existing Statsyuk interface. It does not validate
xG calibration, calculate ice control, or train the opportunity model yet.

## Reproduce

From the project root, using the Step 1 environment updated from the lock file:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe scripts\prepare_nhl.py
.\.venv\Scripts\python.exe scripts\check_nhl_pilot.py
```

The first run downloads the pinned upstream source and the 2024–25 Zenodo ZIP
and publisher file manifest. Archive download is approximately 230 MB. Covered
NHL endpoints are not scraped again. Use `--offline` once inputs are cached.
Typical cached execution is approximately one minute on this machine, including
review graphics; this is a measured pilot result, not a full-season estimate.

Default working directory: `data/nhl/pilot-20242025`. `--review-goals` controls
the reviewed cohort size. Use a new `--work-dir` if changing the cohort: an
existing raw cohort is immutable and cannot silently acquire different games.
`--no-review` skips rendering; the final integrity checker expects review images.

## Acquisition and scope

Upstream revision: `804c8ce2f8c9106d8bb8ba891b99b321c9a9357c` from
[the tracking pipeline](https://github.com/eker3777/nhl-tracking-pipeline).

Archive: [Zenodo 21608977](https://zenodo.org/records/21608977), DOI
`10.5281/zenodo.21608977`. The retrieved record declares `mit-license`.
Code notices preserve the upstream license; archive metadata does not itself
establish rights to all underlying NHL material.

`config/nhl_source.json` pins source SHA-256 checksums and published archive
checksums. All season play-by-play is read and verified directly inside the ZIP
to select the pilot. Only selected games' play-by-play, shifts, HTML fallback
reports, and all available goal sprites are extracted. Each extracted member's
length and SHA-256 must match the publisher manifest. Existing raw files must
continue to match; archive path traversal and duplicate members are rejected.

The season scan finds 1,312 games and 7,901 non-shootout goals. Thirty review
goals are selected deterministically, covering empty nets, overtime, tips and
deflections, special teams, backhands, slapshots, wraparounds, rebound/rush
proxies, and games with HTML shift fallbacks. All goals and shots of those 30
games remain in the pilot. This is a stratified development sample, not a
representative estimate of league or team performance.

Rebound and rush labels are broad prior-event/time/location proxies, not verified
annotations. They are used to stress the pipeline rather than define findings.

## Tables

Upstream `processed/` outputs include players, games, faceoffs, all shot
attempts, shifts, compact goal-player distances, and continuous tracking.
`audit/completeness_20242025.parquet` retains the upstream release audit.

The project adds the following under `analysis/`:

| File | Grain / purpose |
| --- | --- |
| `season_goal_inventory.parquet` | Every season goal; pilot status or `outside_pilot` |
| `timeline.parquet` | Every event in pilot games, with reconstructed pre/post scores |
| `shot_attempts.parquet` | Non-shootout attempts, target compatibility, and context audit |
| `rosters.parquet` | Game × player identity, team, position, jersey, and display name |
| `tracking.parquet` | Goal × frame × entity, absolute/oriented coordinates and estimated game clock |
| `goal_audit.parquet` and `.csv` | One status row per pilot goal, including unavailable releases |
| `release_roster_audit.parquet` | Release × player, roster agreement and shift certainty |
| `release_context.parquet` | Strictly earlier recorded context for inferred release |
| `statsyuk_inputs.parquet` and `.csv` | Explicit observed-shot feature mapping |
| `statsyuk_mapping_scores.parquet` | Inference smoke test; unvalidated probabilities |
| `quality_by_team.parquet` | Pilot quality counts/denominators by scoring team |
| `quality_by_situation.parquet` | Pilot quality counts by manpower and empty-net state |
| `summary.json`, `manifest.json` | Scope, counts, audit findings, source and output checksums |

Every goal is retained in the appropriate inventory, including missing tracking
or release detection. `ready` means passing automatic checks, not independent
confirmation of the true release instant. No quality issue is silently erased.

## Context and coordinate rules

Events are ordered by period, elapsed time, official `sortOrder`, and source
position. Event IDs are join keys, not chronological ordering keys: the real
archive mixes small and very large IDs in a game.

Pre-event scores are accumulated before a goal increments its team's score.
They reconcile with reported goal scores after the increment. Shootout results
do not enter this shot population or change the reconstructed regulation/OT
scores. Player IDs join to the game's roster. In particular, a blocked attempt's
event owner can be the blocking team; the shooter's roster determines the
shooting team. Missing shooter identity is flagged rather than guessed.

Raw tracking uses inches from a rink corner. The verified upstream conversion
uses `x = raw_x/12 - 100`, `y = 42.5 - raw_y/12`. Attack coordinates rotate
both axes so the scoring team's attacked net is at +89 feet. Absolute coordinates
remain available; they are used when comparing to play-by-play. The rounded
200 × 85 foot rink mask allows a one-foot tracking tolerance.

Sprite timestamps are wall-clock deciseconds. Game-clock estimates anchor the
inferred goal frame to the integer recorded goal time and apply frame offsets.
They carry one second of clock uncertainty; they are not externally synchronized
ground truth. Rosters use this interval: a player can be certainly on shift,
possibly on shift near a boundary, or outside all compatible shifts. Periods
are joined explicitly. The flat 1,200-second period offset is ordering-only for
these regular-season regulation/OT games; shootouts are excluded.

Pre-release frame context uses strictly earlier PBP timestamps, not future
events in the same integer second. Observed-shot Statsyuk inputs retain the
integer shot-event clock and previous recorded event to preserve source
semantics. A separate flag identifies preceding events whose time overlaps or
follows the estimated release. These mapping smoke-test inputs are not thereby
certified leakage-free predictors; the released-context table supports a later
explicit choice of feature timing.

Scorer, assist, goal-time, and post-goal tracking fields are retrospective
alignment metadata. They must not be used as predictive inputs to F_i. Future
feature preparation must filter to the eligible pre-release window.

## Pilot findings

- 203 goals and 366,715 continuous tracking rows from 30 games.
- 3,455 non-shootout attempts, including goals, saves, blocks, and misses.
- Six shootout attempts explain the difference from the upstream all-attempt
  table of 3,461 rows.
- 22,804 shift intervals; three games recovered through archived HTML reports.
- Automatic goal statuses: 152 ready, 49 review, 2 unavailable.
- Median release puck-to-PBP location difference: approximately 2.00 feet;
  approximately 93.0% of detected releases are within 10 feet. Flipping y gives
  a median difference of approximately 15.06 feet.
- No reported-score reconciliation mismatches were found.
- Of the 203 goals, 178 have preceding-event times clearly before estimated
  release, 19 overlap its one-second uncertainty, 4 are clearly later, and 2
  have no inferred release. Those flags distinguish event-time compatibility
  inputs from context suitable for a later release-time predictor.
- Statsyuk mapping scored 3,417 attempts; 38 produce non-finite legacy movement
  features, generally when consecutive events share an integer clock second.
  Those scores are withheld rather than assigned an invented time delay.

The source Statsyuk population excludes missed shots, while the NHL pilot has
792 misses. These are retained with an explicit outside-source-population label.
Blocks have a separate coordinate-caution label. Calibration and target
interpretation are still Step 3, not conclusions from this smoke test.

## Review and verification

`analysis/review/index.html` links 30 goal panels at approximately -2, -1, and
0 seconds relative to inferred release. Blue represents the scoring team, red
the opponent, black the puck, a gold ring the scorer, and a green cross the
recorded shot location. Four release-frame montages support a compact visual
audit. `manual_review_template.csv` records prospective detailed release checks;
it is not automatically marked approved.

The agent inspected all 30 release snapshots for rink rendering, direction,
position joins, and visible coordinate disagreement. This is visual geometry QA,
not confirmation of exact shot timing from independent video. The two unavailable
releases remain unavailable, and flagged examples remain flagged.

The dedicated checker verifies raw/output checksums, goal/attempt reconciliation,
pre-shot score mapping, coordinate rotation, season/pilot inventory membership,
and all 30 review images. Unit tests cover ordering, score leakage, blocked-team
attribution, shootout exclusions, same-second events, shift boundaries, rounded
geometry, nullable failed releases, deterministic selection, and immutable safe
extraction. Existing Step 1 numerical compatibility tests also remain required.

Next: validate the chosen model on a protected observed-shot population and
resolve the target/context policies before interpreting hypothetical shots.

Measured summary: [pilot results](nhl_pilot_results.json). All 28 tests and the
real-data integrity checker pass for this build.
