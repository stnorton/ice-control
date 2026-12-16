"""Self-contained interactive local HTML5/Canvas/JS Goal Explorer (Step 10a)."""

from .builder import (
    DEFAULT_NHL_TEAM_ABBREVS,
    POPULATION_BADGE,
    POPULATION_LABEL,
    build_explorer_payload,
    build_goal_explorer,
    player_last_name_key,
    render_explorer_html,
)

__all__ = [
    "DEFAULT_NHL_TEAM_ABBREVS",
    "POPULATION_BADGE",
    "POPULATION_LABEL",
    "build_explorer_payload",
    "build_goal_explorer",
    "player_last_name_key",
    "render_explorer_html",
]
