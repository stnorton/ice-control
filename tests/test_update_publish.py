"""Tests for scripts/update_season_and_publish.py QA gate and review cohort builder."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_EXPLORER_HTML = REPO_ROOT / "outputs" / "explorer" / "index.html"

_SCRIPT_PATH = REPO_ROOT / "scripts" / "update_season_and_publish.py"
_SPEC = importlib.util.spec_from_file_location("update_season_and_publish", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MOD
_SPEC.loader.exec_module(_MOD)

build_review_cohort = _MOD.build_review_cohort
verify_explorer_html = _MOD.verify_explorer_html

_SAMPLE_ABBREVS = [
    "ANA", "BOS", "BUF", "CAR", "CBJ", "CGY", "CHI", "COL",
    "DAL", "DET", "EDM", "FLA", "LAK", "MIN", "MTL", "NJD",
    "NSH", "NYI", "NYR", "OTT", "PHI", "PIT", "SEA", "SJS",
    "STL", "TBL", "TOR", "UTA", "VAN", "VGK", "WPG", "WSH",
]


def _make_valid_payload() -> dict[str, Any]:
    team_abbrevs = {str(idx + 1): ab for idx, ab in enumerate(_SAMPLE_ABBREVS)}
    strength_team_rows = [[idx + 1, ab, 50.0] for idx, ab in enumerate(_SAMPLE_ABBREVS)]
    agg_team_rows = [[idx + 1, "goals_for", "5v5_goalies"] for idx in range(len(_SAMPLE_ABBREVS))]
    strength_player_rows = [
        [8478402, "Connor McDavid", "C", "F", 11, "EDM"],
        [8479318, "Auston Matthews", "C", "F", 27, "TOR"],
    ]
    agg_player_rows = [
        [8478402, "Connor McDavid", "C", False, 11, "attacking_buildup"],
        [8479318, "Auston Matthews", "C", False, 27, "attacking_buildup"],
    ]
    goals = [
        {
            "goal_key": "2026020001_100",
            "game_id": 2026020001,
            "event_id": 100,
            "scorer_name": "Connor McDavid",
            "shooting_team_abbrev": "EDM",
            "home_team_abbrev": "EDM",
            "away_team_abbrev": "TOR",
            "frames": [
                {
                    "frame_idx": 1,
                    "attackers": [{"player_id": 8478402, "player_name": "Connor McDavid"}],
                    "defenders": [{"player_id": 8477956, "player_name": "Morgan Rielly"}],
                    "goalies": [{"player_id": 8478499, "player_name": "Joseph Woll"}],
                }
            ],
        }
    ]
    return {
        "schema_version": "explorer-v4",
        "seasons": {
            "2026-27": {
                "id": "2026-27",
                "label": "2026-27 (In Progress)",
                "status": "ready",
                "team_abbrevs": team_abbrevs,
                "strength": {
                    "team_table": {
                        "columns": ["team_id", "team_abbrev", "overall_total_pct"],
                        "rows": strength_team_rows,
                    },
                    "player_table": {
                        "columns": [
                            "player_id",
                            "player_name",
                            "position_code",
                            "position_group",
                            "team_id",
                            "team_abbrev",
                        ],
                        "rows": strength_player_rows,
                    },
                },
                "aggregation": {
                    "team_table": {
                        "columns": ["team_id", "role", "stratum"],
                        "rows": agg_team_rows,
                    },
                    "player_table": {
                        "columns": [
                            "player_id",
                            "player_name",
                            "position_code",
                            "is_goalie",
                            "team_id",
                            "role",
                        ],
                        "rows": agg_player_rows,
                    },
                },
                "goals": goals,
            }
        },
    }


def _render_synthetic_html(
    payload: dict[str, Any],
    *,
    include_robots: bool = True,
    body_extra: str = "",
) -> str:
    robots_tag = '<meta name="robots" content="noindex, nofollow">' if include_robots else ""
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n'
        '<meta charset="utf-8">\n'
        f"{robots_tag}\n"
        "<title>Explorer Test</title>\n"
        "</head>\n<body>\n"
        f"<main><h1>NHL Goal Explorer</h1>{body_extra}</main>\n"
        f'<script id="explorer-data" type="application/json">{json.dumps(payload)}</script>\n'
        "<script>const x = 1;</script>\n"
        "</body>\n</html>\n"
    )


def test_verify_explorer_html_passes_valid_synthetic(tmp_path: Path) -> None:
    html_path = tmp_path / "index.html"
    html_path.write_text(_render_synthetic_html(_make_valid_payload()), encoding="utf-8")

    errors = verify_explorer_html(html_path, print_summary=False)
    assert errors == []


def test_verify_explorer_html_passes_real_artifact_if_present() -> None:
    if not REAL_EXPLORER_HTML.exists():
        pytest.skip("outputs/explorer/index.html not present")
    errors = verify_explorer_html(REAL_EXPLORER_HTML, print_summary=False)
    assert errors == []


def test_verify_explorer_html_catches_numeric_team_abbrev(tmp_path: Path) -> None:
    payload = copy.deepcopy(_make_valid_payload())
    payload["seasons"]["2026-27"]["strength"]["team_table"]["rows"][0][1] = "68"

    html_path = tmp_path / "index.html"
    html_path.write_text(_render_synthetic_html(payload), encoding="utf-8")

    errors = verify_explorer_html(html_path, print_summary=False)
    assert any("strength.team_table" in err and "68" in err for err in errors)


def test_verify_explorer_html_catches_fallback_player_in_scorer_and_frame(tmp_path: Path) -> None:
    payload_scorer = copy.deepcopy(_make_valid_payload())
    payload_scorer["seasons"]["2026-27"]["goals"][0]["scorer_name"] = "Player 8478055"
    p1 = tmp_path / "scorer.html"
    p1.write_text(_render_synthetic_html(payload_scorer), encoding="utf-8")
    errors_scorer = verify_explorer_html(p1, print_summary=False)
    assert any("scorer_name" in err and "Player 8478055" in err for err in errors_scorer)

    payload_frame = copy.deepcopy(_make_valid_payload())
    payload_frame["seasons"]["2026-27"]["goals"][0]["frames"][0]["attackers"][0]["player_name"] = (
        "Player 8478055"
    )
    p2 = tmp_path / "frame.html"
    p2.write_text(_render_synthetic_html(payload_frame), encoding="utf-8")
    errors_frame = verify_explorer_html(p2, print_summary=False)
    assert any("attackers" in err and "Player 8478055" in err for err in errors_frame)


def test_verify_explorer_html_catches_blank_and_numeric_player_in_strength_table(
    tmp_path: Path,
) -> None:
    payload = copy.deepcopy(_make_valid_payload())
    payload["seasons"]["2026-27"]["strength"]["player_table"]["rows"][0][1] = "   "
    payload["seasons"]["2026-27"]["strength"]["player_table"]["rows"][1][1] = "8479318"

    html_path = tmp_path / "index.html"
    html_path.write_text(_render_synthetic_html(payload), encoding="utf-8")

    errors = verify_explorer_html(html_path, print_summary=False)
    assert any("strength.player_table" in err and "row 0" in err for err in errors)
    assert any("strength.player_table" in err and "row 1" in err and "8479318" in err for err in errors)


def test_verify_explorer_html_catches_missing_robots_and_math_artifacts(tmp_path: Path) -> None:
    html_path = tmp_path / "index.html"
    html_path.write_text(
        _render_synthetic_html(
            _make_valid_payload(),
            include_robots=False,
            body_extra="<p>Formula C_A(z,t) leaked</p>",
        ),
        encoding="utf-8",
    )

    errors = verify_explorer_html(html_path, print_summary=False)
    assert any("robots" in err.lower() for err in errors)
    assert any("C_A(z,t)" in err for err in errors)


def test_build_review_cohort_copies_rosters_players_and_stratifies(tmp_path: Path) -> None:
    season_dir = tmp_path / "season-20262027"
    review_dir = tmp_path / "review-20262027"
    analysis_dir = season_dir / "analysis"
    processed_dir = season_dir / "processed"
    analysis_dir.mkdir(parents=True)
    processed_dir.mkdir(parents=True)

    goal_rows = []
    tracking_rows = []
    situations = (
        ["even_strength"] * 20
        + ["power_play"] * 8
        + ["short_handed"] * 4
        + ["penalty_shot"] * 2
    )
    for idx, sit in enumerate(situations):
        gid = 2026020001 + idx
        eid = 100 + idx
        # Make one goal ineligible by buildup < 4.5 and one non-ready
        buildup = 2.0 if idx == 0 else 6.0
        status = "review" if idx == 1 else "ready"
        goal_rows.append(
            {
                "season": "20262027",
                "game_id": gid,
                "event_id": eid,
                "situation": sit,
                "quality_status": status,
                "observed_buildup_seconds": buildup,
                "selected_for_review": False,
            }
        )
        tracking_rows.append(
            {
                "game_id": gid,
                "event_id": eid,
                "frame_idx": 1,
                "entity_type": "player",
                "player_id": 8478402,
            }
        )

    pd.DataFrame(goal_rows).to_parquet(analysis_dir / "goal_audit.parquet", index=False)
    pd.DataFrame(tracking_rows).to_parquet(analysis_dir / "tracking.parquet", index=False)
    rosters_df = pd.DataFrame(
        [
            {
                "game_id": 2026020001,
                "player_id": 8478402,
                "team_id": 11,
                "player_name": "Connor McDavid",
            }
        ]
    )
    players_df = pd.DataFrame(
        [
            {
                "playerId": 8478402,
                "firstName": "Connor",
                "lastName": "McDavid",
                "positionCode": "C",
            }
        ]
    )
    rosters_df.to_parquet(analysis_dir / "rosters.parquet", index=False)
    players_df.to_parquet(processed_dir / "players.parquet", index=False)

    summary = build_review_cohort(season_dir, review_dir, max_goals=25)

    rev_ga_path = review_dir / "analysis" / "goal_audit.parquet"
    rev_tr_path = review_dir / "analysis" / "tracking.parquet"
    rev_rosters_path = review_dir / "analysis" / "rosters.parquet"
    rev_players_path = review_dir / "processed" / "players.parquet"

    assert rev_ga_path.exists()
    assert rev_tr_path.exists()
    assert rev_rosters_path.exists()
    assert rev_players_path.exists()

    rev_ga = pd.read_parquet(rev_ga_path)
    rev_tr = pd.read_parquet(rev_tr_path)
    assert len(rev_ga) == 25
    assert summary["selected_goals"] == 25
    assert bool(rev_ga["selected_for_review"].all())
    assert (rev_ga["quality_status"] == "ready").all()
    assert (rev_ga["observed_buildup_seconds"] >= 4.5).all()
    # Stratified across all four buckets
    assert set(summary["selected_by_stratum"].keys()) == {
        "even_strength",
        "power_play",
        "shorthanded",
        "other",
    }
    # Tracking rows correspond exactly to selected goals
    selected_keys = set(zip(rev_ga["game_id"], rev_ga["event_id"], strict=True))
    tracking_keys = set(zip(rev_tr["game_id"], rev_tr["event_id"], strict=True))
    assert tracking_keys == selected_keys

    pd.testing.assert_frame_equal(pd.read_parquet(rev_rosters_path), rosters_df)
    pd.testing.assert_frame_equal(pd.read_parquet(rev_players_path), players_df)
