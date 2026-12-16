"""
Pilot Horizon & Label Feasibility Audit Script for NHL xGoal Control (Step 7a - Revised).
Audits pilot data (goal_audit, tracking, shot_attempts) and generates horizon_audit.json.
"""

import json
import os

import numpy as np
import pandas as pd

DATA_DIR = "data/nhl/pilot-20242025/analysis"
OUTPUT_DIR = "outputs/opportunity_audit"

def load_data():
    goal_audit_path = os.path.join(DATA_DIR, "goal_audit.parquet")
    tracking_path = os.path.join(DATA_DIR, "tracking.parquet")
    shot_attempts_path = os.path.join(DATA_DIR, "shot_attempts.parquet")
    
    ga = pd.read_parquet(goal_audit_path)
    tr = pd.read_parquet(tracking_path)
    sa = pd.read_parquet(shot_attempts_path)
    return ga, tr, sa

def reconcile_data(ga, sa):
    total_goals = len(ga)
    quality_counts = ga['quality_status'].value_counts().to_dict()
    total_shots = len(sa)
    
    recon = {
        "total_goals": int(total_goals),
        "quality_status_counts": {str(k): int(v) for k, v in quality_counts.items()},
        "total_shot_attempts": int(total_shots)
    }
    return recon

def compute_buildup_stats(ga):
    # Handles NaN values via dropna()
    all_buildup = ga['observed_buildup_seconds'].dropna()
    ready_ga = ga[ga['quality_status'] == 'ready']
    ready_buildup = ready_ga['observed_buildup_seconds'].dropna()
    
    def stats_dict(s):
        if len(s) == 0:
            return {}
        return {
            "count": int(len(s)),
            "min": float(s.min()),
            "p10": float(s.quantile(0.10)),
            "p25": float(s.quantile(0.25)),
            "median": float(s.median()),
            "p75": float(s.quantile(0.75)),
            "max": float(s.max()),
            "ge_2_0_count": int((s >= 2.0).sum()),
            "ge_2_0_frac": float((s >= 2.0).mean()),
            "ge_3_0_count": int((s >= 3.0).sum()),
            "ge_3_0_frac": float((s >= 3.0).mean()),
            "ge_5_0_count": int((s >= 5.0).sum()),
            "ge_5_0_frac": float((s >= 5.0).mean()),
            "ge_8_0_count": int((s >= 8.0).sum()),
            "ge_8_0_frac": float((s >= 8.0).mean()),
        }
        
    return {
        "all_goals_with_release": stats_dict(all_buildup),
        "ready_goals": stats_dict(ready_buildup)
    }

def audit_intermediate_shots(ready_ga, tr, sa):
    # For 152 ready goals, compute both strict window and expanded window stats
    strict_goals_with_intermed = 0
    strict_total_shots = 0
    strict_event_types = {}
    strict_teams = {"same_team": 0, "opponent_team": 0, "unknown": 0}
    
    expanded_goals_with_intermed = 0
    expanded_total_shots = 0
    expanded_event_types = {}
    expanded_teams = {"same_team": 0, "opponent_team": 0, "unknown": 0}
    
    for _, row in ready_ga.iterrows():
        g_id = row['game_id']
        e_id = row['event_id']
        t_release = row['release_time_est']
        shooting_team = row['shooting_team_id']
        
        goal_tr = tr[(tr['game_id'] == g_id) & (tr['event_id'] == e_id)]
        if len(goal_tr) == 0 or pd.isna(t_release):
            continue
        t_start = goal_tr['frame_period_seconds_est'].min()
        
        period = row['period']
        other_sa = sa[(sa['game_id'] == g_id) & (sa['period'] == period) & (sa['event_id'] != e_id)]
        
        # Strict window: (t_start, t_release)
        strict_shots = other_sa[(other_sa['period_seconds'] > t_start) & (other_sa['period_seconds'] < t_release)]
        if len(strict_shots) > 0:
            strict_goals_with_intermed += 1
            strict_total_shots += len(strict_shots)
            for _, shot in strict_shots.iterrows():
                et = shot.get('event_type', 'unknown')
                strict_event_types[et] = strict_event_types.get(et, 0) + 1
                
                shot_team = shot.get('shooting_team_id') if pd.notna(shot.get('shooting_team_id')) else shot.get('event_owner_team_id')
                if pd.notna(shot_team) and pd.notna(shooting_team):
                    if shot_team == shooting_team:
                        strict_teams["same_team"] += 1
                    else:
                        strict_teams["opponent_team"] += 1
                else:
                    strict_teams["unknown"] += 1

        # Expanded window: [t_start - 1.0, t_release + 1.0]
        expanded_shots = other_sa[(other_sa['period_seconds'] >= t_start - 1.0) & (other_sa['period_seconds'] <= t_release + 1.0)]
        if len(expanded_shots) > 0:
            expanded_goals_with_intermed += 1
            expanded_total_shots += len(expanded_shots)
            for _, shot in expanded_shots.iterrows():
                et = shot.get('event_type', 'unknown')
                expanded_event_types[et] = expanded_event_types.get(et, 0) + 1
                
                shot_team = shot.get('shooting_team_id') if pd.notna(shot.get('shooting_team_id')) else shot.get('event_owner_team_id')
                if pd.notna(shot_team) and pd.notna(shooting_team):
                    if shot_team == shooting_team:
                        expanded_teams["same_team"] += 1
                    else:
                        expanded_teams["opponent_team"] += 1
                else:
                    expanded_teams["unknown"] += 1

    n_ready = int(len(ready_ga))
    return {
        "ready_goals_analyzed": n_ready,
        "strict_window": {
            "goals_with_any_intermediate_shot": int(strict_goals_with_intermed),
            "goals_with_any_intermediate_shot_frac": float(strict_goals_with_intermed / n_ready) if n_ready > 0 else 0.0,
            "total_intermediate_shots": int(strict_total_shots),
            "event_type_breakdown": strict_event_types,
            "team_breakdown": strict_teams
        },
        "expanded_window": {
            "goals_with_any_intermediate_shot": int(expanded_goals_with_intermed),
            "goals_with_any_intermediate_shot_frac": float(expanded_goals_with_intermed / n_ready) if n_ready > 0 else 0.0,
            "total_intermediate_shots": int(expanded_total_shots),
            "event_type_breakdown": expanded_event_types,
            "team_breakdown": expanded_teams
        }
    }

def audit_horizon_labels(ready_ga, tr, sa, horizons=None):
    if horizons is None:
        horizons = [1.0, 2.0, 3.0]
    horizon_stats = {}
    
    for H in horizons:
        total_anchors = 0
        eventual_goal_in_horizon_count = 0
        intermediate_in_future_count = 0
        clock_ambiguous_only_count = 0
        clean_no_shot_count = 0
        
        # Diagnostic overlapping flags & breakdowns
        same_team_future_count = 0
        opp_team_future_count = 0
        clock_ambiguous_intermediate_count = 0
        
        clean_no_shot_tau_list = []
        eventual_goal_tau_list = []
        intermediate_tau_list = []
        
        for _, row in ready_ga.iterrows():
            g_id = row['game_id']
            e_id = row['event_id']
            period = row['period']
            shooting_team = row['shooting_team_id']
            
            goal_tr = tr[(tr['game_id'] == g_id) & (tr['event_id'] == e_id)]
            if len(goal_tr) == 0:
                continue
            
            pre_tr = goal_tr[goal_tr['seconds_to_shot'] <= 0].sort_values('frame_period_seconds_est')
            if len(pre_tr) == 0:
                continue
            
            # Enforce 0.5 s anchor spacing: tau > 0, rounded to 0.5s grid, drop duplicates per clip
            pre_tr = pre_tr.copy()
            pre_tr['tau'] = -pre_tr['seconds_to_shot']
            pre_tr['tau_grid'] = np.round(pre_tr['tau'] * 2.0) / 2.0
            
            # Filter tau > 0 and 0.5s grid (round(tau * 10) % 5 == 0)
            valid_anchors = pre_tr[(pre_tr['tau'] > 0) & (np.round(pre_tr['tau'] * 10) % 5 == 0)]
            unique_anchors = valid_anchors.drop_duplicates(subset=['tau_grid'])
            
            other_sa = sa[(sa['game_id'] == g_id) & (sa['period'] == period) & (sa['event_id'] != e_id)]
            
            for _, anchor in unique_anchors.iterrows():
                t_a = anchor['frame_period_seconds_est']
                tau = anchor['tau']
                
                total_anchors += 1
                t_end = t_a + H
                
                # 1. Eventual goal in horizon: 0 < tau <= H
                is_goal_in_hz = (0 < tau <= H)
                
                # 2. Future horizon intermediate shots: strictly inside (t_a, t_end)
                future_shots = other_sa[(other_sa['period_seconds'] > t_a) & (other_sa['period_seconds'] < t_end)]
                has_future_shot = len(future_shots) > 0
                
                # Check team attribution for future shots
                has_same_future = False
                has_opp_future = False
                for _, sh in future_shots.iterrows():
                    st_team = sh.get('shooting_team_id') if pd.notna(sh.get('shooting_team_id')) else sh.get('event_owner_team_id')
                    if pd.notna(st_team) and pd.notna(shooting_team):
                        if st_team == shooting_team:
                            has_same_future = True
                        else:
                            has_opp_future = True
                
                if has_same_future:
                    same_team_future_count += 1
                if has_opp_future:
                    opp_team_future_count += 1
                
                # 3. Clock ambiguous intermediate shot: any intermediate shot within [t_a - 1.0, t_end + 1.0]
                # falling within +-1.0 s of t_a or t_end
                window_shots = other_sa[(other_sa['period_seconds'] >= t_a - 1.0) & (other_sa['period_seconds'] <= t_end + 1.0)]
                is_clock_ambig = False
                for _, sh in window_shots.iterrows():
                    st = sh['period_seconds']
                    if abs(st - t_a) <= 1.0 or abs(st - t_end) <= 1.0:
                        is_clock_ambig = True
                        break
                
                if is_clock_ambig:
                    clock_ambiguous_intermediate_count += 1
                
                # Mutually exclusive primary classification summing to 100% of anchors:
                if is_goal_in_hz:
                    eventual_goal_in_horizon_count += 1
                    eventual_goal_tau_list.append(float(tau))
                elif has_future_shot:
                    intermediate_in_future_count += 1
                    intermediate_tau_list.append(float(tau))
                elif is_clock_ambig:
                    clock_ambiguous_only_count += 1
                    clean_no_shot_tau_list.append(float(tau)) # or grouped with no-shot / boundary
                else:
                    clean_no_shot_count += 1
                    clean_no_shot_tau_list.append(float(tau))
                    
        horizon_stats[f"H_{H}"] = {
            "anchor_spacing_seconds": 0.5,
            "total_anchors": int(total_anchors),
            "mutually_exclusive_breakdown": {
                "eventual_goal_in_horizon_count": int(eventual_goal_in_horizon_count),
                "eventual_goal_in_horizon_frac": float(eventual_goal_in_horizon_count / total_anchors) if total_anchors > 0 else 0.0,
                "intermediate_shot_in_future_horizon_count": int(intermediate_in_future_count),
                "intermediate_shot_in_future_horizon_frac": float(intermediate_in_future_count / total_anchors) if total_anchors > 0 else 0.0,
                "clock_ambiguous_boundary_only_count": int(clock_ambiguous_only_count),
                "clock_ambiguous_boundary_only_frac": float(clock_ambiguous_only_count / total_anchors) if total_anchors > 0 else 0.0,
                "clean_no_shot_count": int(clean_no_shot_count),
                "clean_no_shot_frac": float(clean_no_shot_count / total_anchors) if total_anchors > 0 else 0.0,
            },
            "overlapping_diagnostic_flags": {
                "same_team_shot_in_future_horizon_count": int(same_team_future_count),
                "same_team_shot_in_future_horizon_frac": float(same_team_future_count / total_anchors) if total_anchors > 0 else 0.0,
                "opponent_shot_in_future_horizon_count": int(opp_team_future_count),
                "opponent_shot_in_future_horizon_frac": float(opp_team_future_count / total_anchors) if total_anchors > 0 else 0.0,
                "clock_ambiguous_intermediate_shot_count": int(clock_ambiguous_intermediate_count),
                "clock_ambiguous_intermediate_shot_frac": float(clock_ambiguous_intermediate_count / total_anchors) if total_anchors > 0 else 0.0,
            },
            "median_tau_clean_no_shot": float(np.median(clean_no_shot_tau_list)) if len(clean_no_shot_tau_list) > 0 else 0.0,
            "median_tau_eventual_goal_in_horizon": float(np.median(eventual_goal_tau_list)) if len(eventual_goal_tau_list) > 0 else 0.0,
            "median_tau_intermediate_shot": float(np.median(intermediate_tau_list)) if len(intermediate_tau_list) > 0 else 0.0,
        }
        
    return horizon_stats

def run_audit():
    ga, tr, sa = load_data()
    recon = reconcile_data(ga, sa)
    buildup = compute_buildup_stats(ga)
    ready_ga = ga[ga['quality_status'] == 'ready']
    intermediate = audit_intermediate_shots(ready_ga, tr, sa)
    horizons = audit_horizon_labels(ready_ga, tr, sa, horizons=[1.0, 2.0, 3.0])
    
    audit_output = {
        "reconciliation": recon,
        "buildup_duration": buildup,
        "intermediate_shots": intermediate,
        "horizon_labels": horizons
    }
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, "horizon_audit.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(audit_output, f, indent=2)
    print(f"Audit written successfully to {out_path}")
    return audit_output

if __name__ == "__main__":
    run_audit()
