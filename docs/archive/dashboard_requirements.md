# Dashboard Requirements

## 1. Purpose
This document defines the local Streamlit dashboard requirements for exploring dangerous takeaway outputs.

## 2. Dashboard Goal
The dashboard must help users identify:
- which players generate the highest-`xT` takeaways
- which teams generate the highest-`xT` takeaways
- which teams give up the most dangerous takeaway sequences
- where on the ice dangerous takeaways are created and conceded
- which takeaway sequences lead to high-`xG` shots

## 3. Runtime Requirements
- The dashboard must run locally in Streamlit.
- The dashboard must not require live Databricks connectivity for normal use.
- The dashboard must read exported local `Parquet` datasets.

## 4. Required Data Inputs
The app must be able to load:
- takeaway-level events dataset
- player-level aggregate dataset
- team-level aggregate dataset
- area-level aggregate dataset
- optional metadata or lookup tables for labels and model versions

## 5. Required Views

### Overview
- headline project metrics
- explanation of `xT` swing
- explanation of high-`xG` takeaway sequences
- quick summaries of top players and teams

### Player Explorer
- leaderboard of players by total `xT` swing
- leaderboard of players by average `xT` swing
- counts of takeaways, shot-generating takeaways, and high-`xG` shot-generating takeaways
- filters for team, game, and sample size

### Team Explorer
- leaderboard of teams by total `xT` swing generated
- leaderboard of teams by total `xT` swing conceded
- counts of takeaways created and conceded
- counts of high-`xG` takeaway sequences created and conceded

### Event Explorer
- event-level table of qualifying takeaway sequences
- filters for player, team, game, possession outcome, terminal event type, and high-`xG` flag
- detail panel for an individual takeaway sequence

### Area Explorer
- hexbin map of takeaway-origin danger generation
- hexbin map of takeaway-origin danger concession
- hexbin map of downstream shot danger when present
- ability to switch between `xT` swing, downstream shot count, and downstream shot `xG`

### Methodology
- short explanation of sequence construction
- short explanation of `xT` methodology
- short explanation of `xG` enrichment
- known limitations and interpretation cautions

## 6. Visualization Requirements
- Use rink-based visuals for event and area exploration.
- Use hexbin spatial aggregation as the default area view.
- Support full-skater frame visualization for qualifying sequences when tracking data is available.
- Distinguish generated danger from conceded danger clearly in color, labels, and legends.
- Expose both volume and efficiency views where possible.

## 7. Event Detail Requirements
For a selected takeaway sequence, the dashboard should show:
- game and period context
- takeaway player and team
- possession outcome
- terminal event type
- pre-takeaway and post-possession location context
- all available skater positions in the relevant frames
- downstream shot location and `xG` when present
- final `xT` swing value

## 8. Filtering Requirements
At minimum, support filters for:
- player
- team
- game
- period
- possession outcome
- terminal event type
- high-`xG` flag
- minimum takeaway count for leaderboards

## 9. Usability Requirements
- Keep labels and metric definitions visible and understandable.
- Make it easy to move from aggregate summaries to individual events.
- Surface sample-size context to reduce overinterpretation.
- Keep page load practical for local use on exported data.

## 10. Output and Presentation Requirements
- Use player and team IDs internally, but surface readable labels when available.
- Show model version or data-run metadata somewhere in the app.
- Make exported screenshots or tables interpretable without external notes where practical.

## 11. Non-Goals for v1
- live Databricks querying
- shifts-based per-60 views
- advanced authentication or hosted deployment
- real-time updates

## 12. Deliverables
- Streamlit app code
- local run instructions
- clear data-loading contract for exported Parquet files
