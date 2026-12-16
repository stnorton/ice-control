# Statsyuk compatibility model card

## Identity and intended use

Model ID: `statsyuk-24aad466db6c-compat-v1`.

Source: https://github.com/tannermanett/Statsyuk-xGoals-Model

Revision: `24aad466db6cfee6fe73b2d52f78a9a85ef126d0`.

The original fitted XGBoost classifier has 583 boosting rounds and 32 ordered
features. This project exports its fitted trees to UBJSON and uses CPU inference.
There is no retraining, probability adjustment, or corrected preprocessing in
this version. Code attribution and the upstream MIT license are preserved in
`THIRD_PARTY_NOTICES.md`.

Intended use now: reproduce observed-shot scores and supply a verified adapter
for later NHL source mapping. This adapter does not yet define hypothetical
shot contexts or support full-player-position predictors. Its output is the
selected classifier's positive-class probability; broader xG interpretations
depend on target and calibration validation.

## Environment recovery and artifacts

The embedded model configuration identifies XGBoost 3.0.0. Python 3.12 is
consistent with notebook log paths. Historical NumPy, pandas, scikit-learn,
and imbalanced-learn versions are not recorded; broad upstream requirements
cannot identify them exactly. This project's lock file supplies a compatible
environment verified with Python 3.12.1 and XGBoost 3.0.0.

All original downloads are identified by SHA-256 in
`config/statsyuk_source.json`. Preparation verifies the trusted pickle before
loading it. Routine scoring uses the exported UBJSON file and verifies model,
feature-contract, and preprocessing checksums. Importing the scoring package
does not load the original pickle or run training.

## Target and source population

The current pinned bundled CSV has 1,390,619 rows from seasons 2013–14 through
2024–25:

| Event | Raw rows |
| --- | ---: |
| shot-on-goal | 849,277 |
| blocked-shot | 449,255 |
| goal | 92,087 |

No `missed-shot` events appear. The raw target has 92,087 positive `shot_made=1`
labels and 1,298,532 negatives. There are preseason, regular-season, and
playoff game-type codes (1, 2, 3). The inspected notebook does not filter by
game type or remove blocked shots. It filters by season, required core fields,
and coordinate bounds, retaining 1,377,824 rows from this current data file.

Consequently, the rebuild workflow's target is binary goal outcome among this
mixed source population, not conventional unblocked-attempt xG. The exact
artifact training population remains unverified because no saved row/game
manifest accompanies it. Do not silently restrict the source to unblocked
attempts and describe the artifact as trained for that population.

The notebook's recorded raw count is 1,370,775, which is 19,844 fewer than the
currently bundled table. The ten preview rows still reproduce. This indicates
the current bundle does not identify the historical training data exactly.

Rebuilding the notebook on today's pinned bundle would reserve 2022–23,
2023–24, and 2024–25 and train on 2013–14 through 2021–22. That is a verified
consequence of the code and current data, not proof of the artifact's exact
training membership. Shuffled shot-level cross-validation inside that training
set also differs from the protected game/time validation planned for this project.

## Feature contract and preserved behavior

The feature contract JSON enumerates the 32 ordered model features and required
raw inputs. Categories are aligned to the saved schema even for a single shot;
the reference sample verifies parity with the original functions.

Material preserved quirks:

- A negative-x shot is mirrored to positive x with y sign reversed. Prior-event
  coordinates are not mirrored in the same preprocessing function. Movement
  features can therefore describe an implausible displacement.
- Scores are home-minus-away, not shooter-relative. If either score is NaN,
  every comparison fails and the final branch assigns `up2+`. In the current
  retained source data, 274,522 rows have missing home and away scores.
- Only wrist, snap, slap, and backhand receive explicit shot-type indicators.
  Other types receive four zeros. This includes deflections and missing types.
- Numeric missing features are often zero-filled. Clock parsing failures become
  NaN and can subsequently receive zero defaults in the original feature builder.
- `situation_code` is used as a cleaning requirement but is not a predictor in
  the fitted matrix. There is no explicit empty-net or full-roster-position input.
- Period time is divided by 1,200 and clipped, including overtime; it does not
  account separately for different period lengths.
- Geometry allows x in [-99,99] and y in [-42,42], tighter than the playable rink.

Adapter changes are limited to interface protections: required-column validation,
model feature alignment, row/status preservation, invalid-feature rejection,
and visible context flags. Raw outcomes are replaced with an internal placeholder
when the original feature builder requires a label; they never enter inference.
No source-specific cleaning or scientific corrections are silently applied.

No negative or zero prior intervals and no infinite movement speeds were found
in the current geometry-retained source rows. These remain possible for new
inputs and are covered by tests. An infinite feature gets an unavailable score;
zero-over-zero retains the original missing-to-zero behavior and is flagged.

## Verification achieved

`scripts/prepare_statsyuk.py` checks an independent namespace of the six original
notebook feature functions against the adapter and scores both the original
pipeline and exported CPU booster.

- 570 deterministically selected source rows spanning the source file, including
  the notebook's ten preview rows.
- Feature maximum absolute difference: 0.
- Probability maximum absolute difference: 0.
- Maximum difference from the ten six-decimal notebook preview scores:
  approximately 3.72e-7, within rounding precision.

The test suite also covers hand-derived geometry and flow, preserved mirroring,
single-versus-batch scoring, feature-order independence, target independence,
missing/invalid input, duplicate indices/columns, empty batches, and artifact
integrity. Detailed measured evidence is in `models/statsyuk/verification.json`.

The notebook records holdout log loss 0.2087, ROC AUC 0.7994, and Brier score
0.0576. The README reports 0.416, 0.799, and 0.140 respectively. These are source
claims; full holdout metrics have **not** been recomputed as part of Step 1.
Neither source's calibration claims are treated as validated here.

## Decisions for the next steps

Before NHL scoring/hypothetical-shot interpretation, resolve:

1. The mixed blocked-shot target versus the intended shot population.
2. Whether to retain or correct score timing, missing scores, and coordinate/flow
   features; corrected preprocessing requires a new version and validation.
3. How to populate prior-event, shot-type, and player-position features for new
   sources without invented defaults.
4. Calibration on a representative, protected evaluation population and the
   limits of artifact training provenance.

Step 1 is operationally complete: reproducible inference and numerical parity
are established. Exact historical training membership remains undocumented;
this cannot be recovered from the trees or current CSV alone.
