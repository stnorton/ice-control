"""Step 8 player-level additive buildup attribution and targeted counterfactual diagnostics."""

from .buildup import (
    SPATIAL_REGIONS,
    BuildupAttributionResult,
    OpportunityFn,
    aggregate_buildup_attribution,
    compute_buildup_attribution,
    score_buildup_frames,
    trapezoidal_integral_and_mean,
)
from .counterfactuals import (
    ATTACKER_MOVEMENT_CAVEAT,
    DEFENDER_REMOVAL_CAVEAT,
    DEFENDER_REPOSITION_CAVEAT,
    DIAGNOSTIC_TYPE,
    attacker_frozen_movement_diagnostic,
    compute_rank_sensitivity,
    defender_removal_diagnostic,
    defender_repositioning_diagnostic,
)

__all__ = [
    "ATTACKER_MOVEMENT_CAVEAT",
    "BuildupAttributionResult",
    "DEFENDER_REMOVAL_CAVEAT",
    "DEFENDER_REPOSITION_CAVEAT",
    "DIAGNOSTIC_TYPE",
    "OpportunityFn",
    "SPATIAL_REGIONS",
    "aggregate_buildup_attribution",
    "attacker_frozen_movement_diagnostic",
    "compute_buildup_attribution",
    "compute_rank_sensitivity",
    "defender_removal_diagnostic",
    "defender_repositioning_diagnostic",
    "score_buildup_frames",
    "trapezoidal_integral_and_mean",
]
