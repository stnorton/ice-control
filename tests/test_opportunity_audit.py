"""
Comprehensive unit tests for Step 7a opportunity horizon audit and synthetic fixtures.
"""

import json
import os

import pandas as pd

from scripts.audit_opportunity_horizon import (
    audit_horizon_labels,
    audit_intermediate_shots,
    compute_buildup_stats,
    reconcile_data,
)


def test_reconciliation_synthetic():
    ga_mock = pd.DataFrame({
        'quality_status': ['ready']*152 + ['review']*49 + ['unavailable']*2,
        'observed_buildup_seconds': [5.0]*203
    })
    sa_mock = pd.DataFrame({
        'event_type': ['shot-on-goal']*1504 + ['blocked-shot']*956 + ['missed-shot']*792 + ['goal']*203
    })
    recon = reconcile_data(ga_mock, sa_mock)
    assert recon['total_goals'] == 203
    assert recon['quality_status_counts']['ready'] == 152
    assert recon['quality_status_counts']['review'] == 49
    assert recon['quality_status_counts']['unavailable'] == 2
    assert recon['total_shot_attempts'] == 3455

def test_buildup_duration_synthetic_with_nan():
    ga_mock = pd.DataFrame({
        'quality_status': ['ready']*3 + ['review']*2,
        'observed_buildup_seconds': [1.5, None, 6.0, 4.0, 8.5]
    })
    stats = compute_buildup_stats(ga_mock)
    # NaN is ignored, count becomes 4 for all goals, 2 for ready goals with non-null
    assert stats['all_goals_with_release']['count'] == 4
    assert stats['ready_goals']['count'] == 2

def test_intermediate_shots_strict_vs_expanded():
    ready_ga = pd.DataFrame({
        'game_id': [2024020001],
        'event_id': [100],
        'period': [1],
        'release_time_est': [100.0],
        'shooting_team_id': [10]
    })
    tr = pd.DataFrame({
        'game_id': [2024020001, 2024020001],
        'event_id': [100, 100],
        'period': [1, 1],
        'frame_period_seconds_est': [90.0, 100.0],
        'seconds_to_shot': [-10.0, 0.0]
    })
    # Shot 1 at 95.0 (strict interior (90, 100))
    # Shot 2 at 101.5 (outside strict, inside expanded [89, 101]? Wait, 101.5 is outside [89, 101]. Let's make it 100.5, which is inside [89, 101])
    sa = pd.DataFrame({
        'game_id': [2024020001, 2024020001],
        'event_id': [101, 102],
        'period': [1, 1],
        'period_seconds': [95.0, 100.5],
        'event_type': ['shot-on-goal', 'missed-shot'],
        'shooting_team_id': [10, 20]
    })
    
    res = audit_intermediate_shots(ready_ga, tr, sa)
    assert res['ready_goals_analyzed'] == 1
    # Strict window (90, 100): only shot at 95.0
    assert res['strict_window']['goals_with_any_intermediate_shot'] == 1
    assert res['strict_window']['total_intermediate_shots'] == 1
    # Expanded window [89, 101]: shots at 95.0 and 100.5
    assert res['expanded_window']['goals_with_any_intermediate_shot'] == 1
    assert res['expanded_window']['total_intermediate_shots'] == 2
    assert res['expanded_window']['team_breakdown']['same_team'] == 1
    assert res['expanded_window']['team_breakdown']['opponent_team'] == 1

def test_horizon_labels_and_spacing_synthetic():
    ready_ga = pd.DataFrame({
        'game_id': [2024020001],
        'event_id': [100],
        'period': [1],
        'shooting_team_id': [10]
    })
    # Frames at 0.5s grid: seconds_to_shot = -1.0, -1.5, -2.0, -2.3 (non-grid), duplicate -1.0
    tr = pd.DataFrame({
        'game_id': [2024020001]*6,
        'event_id': [100]*6,
        'period': [1]*6,
        'frame_period_seconds_est': [98.0, 98.0, 98.5, 99.0, 97.7, 100.0],
        'seconds_to_shot': [-2.0, -2.0, -1.5, -1.0, -2.3, 0.0] # tau = 2.0, 1.5, 1.0, 2.3
    })
    # Shot attempts:
    # 1) Same team shot in future horizon [t_a, t_a + H]
    # 2) Opponent shot in future horizon
    # 3) Shot at t_a - 0.5 (must NOT count as future shot, but MUST flag clock ambiguity)
    sa = pd.DataFrame({
        'game_id': [2024020001, 2024020001, 2024020001],
        'event_id': [101, 102, 103],
        'period': [1, 1, 1],
        'period_seconds': [99.0, 99.5, 97.5], # 99.0 and 99.5 in future of anchor at 98.0 (H=2.0 -> [98, 100]); 97.5 is before 98.0
        'event_type': ['shot-on-goal', 'missed-shot', 'blocked-shot'],
        'shooting_team_id': [10, 20, 10]
    })
    
    horizons = audit_horizon_labels(ready_ga, tr, sa, horizons=[2.0])
    h2 = horizons['H_2.0']
    assert h2['anchor_spacing_seconds'] == 0.5
    assert h2['total_anchors'] > 0
    assert h2['overlapping_diagnostic_flags']['same_team_shot_in_future_horizon_count'] > 0
    assert h2['overlapping_diagnostic_flags']['opponent_shot_in_future_horizon_count'] > 0
    assert h2['overlapping_diagnostic_flags']['clock_ambiguous_intermediate_shot_count'] > 0

def test_audit_json_and_archive_files():
    json_path = "outputs/opportunity_audit/horizon_audit.json"
    if os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert data['reconciliation']['total_goals'] == 203
        assert data['reconciliation']['total_shot_attempts'] == 3455
        assert data['reconciliation']['quality_status_counts']['ready'] == 152
        assert data['horizon_labels']['H_1.0']['anchor_spacing_seconds'] == 0.5
        
    archived_files = [
        'proj_req.md',
        'requirements_index.md',
        'code_requirements.md',
        'pipeline_requirements.md',
        'model_requirements.md',
        'dashboard_requirements.md'
    ]
    for af in archived_files:
        assert os.path.exists(os.path.join("docs", "archive", af)), f"Archived file {af} missing"
        
    assert os.path.exists("README.md")
    assert os.path.exists("nhl_implementation_roadmap.md")
    assert os.path.exists("docs/parallel_tasking_policy.md")
