"""Honest-denominator team and player aggregation for NHL xGoal Control (Step 9)."""

from .tables import (
    ALL_SITUATIONS_STRATUM,
    POPULATION_LABEL,
    STRATA_ORDER,
    aggregate_players,
    aggregate_teams,
    build_common_complete_cohort,
    build_stratum_coverage,
    classify_goal_stratum,
    cluster_bootstrap_ci,
)

__all__ = [
    "ALL_SITUATIONS_STRATUM",
    "POPULATION_LABEL",
    "STRATA_ORDER",
    "aggregate_players",
    "aggregate_teams",
    "build_common_complete_cohort",
    "build_stratum_coverage",
    "classify_goal_stratum",
    "cluster_bootstrap_ci",
]
