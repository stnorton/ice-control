"""xG-weighted spatial baseline metrics and buildup evaluation."""

from .baseline import (
    REGIONS,
    SpatialBaselineResult,
    build_grid_xg_weights,
    compute_frame_spatial_baseline,
    evaluate_buildup_spatial_baseline,
)

__all__ = [
    "REGIONS",
    "SpatialBaselineResult",
    "build_grid_xg_weights",
    "compute_frame_spatial_baseline",
    "evaluate_buildup_spatial_baseline",
]
