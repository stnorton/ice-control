# Takeaway Threat Project Requirements

## Purpose
This document is the top-level index for the project requirements package. It organizes the implementation requirements into separate documents so multiple agents can work in parallel on the pipeline, modeling, and dashboard layers.

## Documents
- [Pipeline Requirements](/abs/path/C:/Users/Sean/Documents/Projects/ice-control/pipeline_requirements.md:1)
- [Model Requirements](/abs/path/C:/Users/Sean/Documents/Projects/ice-control/model_requirements.md:1)
- [Dashboard Requirements](/abs/path/C:/Users/Sean/Documents/Projects/ice-control/dashboard_requirements.md:1)
- [Master Requirements Summary](/abs/path/C:/Users/Sean/Documents/Projects/ice-control/code_requirements.md:1)
- [Project Brief](/abs/path/C:/Users/Sean/Documents/Projects/ice-control/proj_req.md:1)

## Project Objective
Build an end-to-end hockey analytics system that evaluates teams and players based on dangerous takeaways, using `xT` swing as the primary metric and downstream high-`xG` shots as a secondary outcome.

## Confirmed Decisions
- Use the full available Big Data Cup 2026 dataset for v1 unless temporary debug subsets are needed.
- Treat takeaways as possession gains at sequence start.
- Follow each takeaway sequence until the play is dead.
- Use a simple first-pass `xT` methodology before a more advanced Markov-style version.
- Reuse existing `xG` work from `../hockey_proj` where practical.
- Visualize all skaters in qualifying frames when tracking data is available.
- Keep shifts-based rate stats out of v1 and tag them for v2.
- Use `Parquet` as the primary export format.
- Organize the implementation as module-first, with notebooks optional for exploration.
- Use hexbin spatial aggregation.
- Define high-`xG` shots as shots with `xG > 0.2`.

## Recommended Next Step
The next artifact after this requirements package should be a technical design document that turns these requirements into concrete schemas, modules, run order, and test plans.
