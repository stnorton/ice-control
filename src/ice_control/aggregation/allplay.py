"""All-play PBP shot scoring and exact 5v5 shift-stint context integration.

Unlike ``ice_control.aggregation.tables`` (which aggregates strictly over observed
goal-buildup clips under ``population_label = "observed_goal_buildups_only"``),
this module builds full-season 5v5 all-play context denominators and rates from
play-by-play shot attempts and shift tables:

- Team table keyed by ``(season, team_id, role in {"goals_for", "goals_against"})``
- Player table keyed by ``(season, player_id, team_id, role in {"attacking_buildup", "defending_buildup"})``
  so traded players' team tenures remain strictly separate.

All tables here carry ``context_population_label = "all_play_5v5_pbp_and_shifts"``.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ice_control.aggregation.tables import _check_columns, _check_unique_keys, classify_goal_stratum
from ice_control.xg import StatsyukScorer

CONTEXT_POPULATION_LABEL = "all_play_5v5_pbp_and_shifts"
STATSYUK_SOURCE_POP_EVENTS: frozenset[str] = frozenset({"shot-on-goal", "blocked-shot", "goal"})
UNBLOCKED_SHOT_EVENTS: frozenset[str] = frozenset({"shot-on-goal", "missed-shot", "goal"})

TEAM_ROLES: tuple[str, str] = ("goals_for", "goals_against")
PLAYER_ROLES: tuple[str, str] = ("attacking_buildup", "defending_buildup")


@dataclass
class ShiftSweepResult:
    """Outputs and QA summary from exact regulation 5v5 shift-stint sweep."""

    team_game_toi: pd.DataFrame
    player_game_toi: pd.DataFrame
    shot_on_ice: pd.DataFrame
    qa: dict[str, Any]


def _calibration_block(df: pd.DataFrame, mask: pd.Series) -> dict[str, Any]:
    """Summarize shot count, goals, xG sum, calibration ratio, and goal mean xG."""
    sub = df.loc[mask]
    n_shots = int(len(sub))
    if n_shots == 0:
        return {
            "n_shots": 0,
            "n_goals": 0,
            "xg_sum": 0.0,
            "calibration_ratio_g_over_xg": float("nan"),
            "goal_obs_xG_mean": float("nan"),
        }

    goals_mask = pd.to_numeric(sub["shot_made"], errors="coerce").fillna(0).to_numpy() == 1
    xg_vals = pd.to_numeric(sub["xg"], errors="coerce").to_numpy(dtype=np.float64)
    n_goals = int(goals_mask.sum())
    xg_sum = float(np.nansum(xg_vals))
    ratio = float(n_goals / xg_sum) if xg_sum > 0.0 else float("nan")
    goal_xgs = xg_vals[goals_mask & np.isfinite(xg_vals)]
    goal_obs_mean = float(np.mean(goal_xgs)) if goal_xgs.size > 0 else float("nan")
    return {
        "n_shots": n_shots,
        "n_goals": n_goals,
        "xg_sum": xg_sum,
        "calibration_ratio_g_over_xg": ratio,
        "goal_obs_xG_mean": goal_obs_mean,
    }


def summarize_xg_calibration(scored_shots: pd.DataFrame) -> dict[str, Any]:
    """Compute Statsyuk calibration metrics for source-pop and unblocked shots."""
    _check_columns(
        scored_shots,
        ["event_type", "shot_made", "xg", "xg_status", "stratum"],
        "scored_shots",
    )
    ev = scored_shots["event_type"].astype(str)
    ok = scored_shots["xg_status"].astype(str) == "ok"
    source_pop_mask = ev.isin(STATSYUK_SOURCE_POP_EVENTS) & ok
    unblocked_mask = ev.isin(UNBLOCKED_SHOT_EVENTS) & ok
    is_5v5 = scored_shots["stratum"].astype(str) == "5v5_goalies"

    return {
        "all_situations": {
            "total_input_shots": int(len(scored_shots)),
            "xg_status_counts": {
                str(k): int(v)
                for k, v in scored_shots["xg_status"].astype(str).value_counts().items()
            },
            "statsyuk_source_pop": _calibration_block(scored_shots, source_pop_mask),
            "unblocked": _calibration_block(scored_shots, unblocked_mask),
        },
        "5v5_goalies": {
            "total_5v5_shots": int(is_5v5.sum()),
            "statsyuk_source_pop": _calibration_block(scored_shots, is_5v5 & source_pop_mask),
            "unblocked": _calibration_block(scored_shots, is_5v5 & unblocked_mask),
        },
    }


def score_all_shot_attempts(
    shots: pd.DataFrame,
    model_dir: str | Path = Path("models/statsyuk"),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Score all PBP shot attempts with Statsyuk and classify game-state strata."""
    _check_unique_keys(shots, ["game_id", "event_id"], "shots")
    _check_columns(
        shots,
        ["event_type", "shot_made", "situation", "empty_net", "period_type"],
        "shots",
    )

    scorer = StatsyukScorer(model_dir)
    scored = scorer.score(shots)
    scored["stratum"] = classify_goal_stratum(scored)

    ev = scored["event_type"].astype(str)
    ok = scored["xg_status"].astype(str) == "ok"
    scored["is_statsyuk_source_pop"] = ev.isin(STATSYUK_SOURCE_POP_EVENTS) & ok
    scored["is_unblocked_shot"] = ev.isin(UNBLOCKED_SHOT_EVENTS)

    calibration = summarize_xg_calibration(scored)
    return scored, calibration


def _resolve_game_teams(shots: pd.DataFrame, shifts: pd.DataFrame) -> dict[int, tuple[int, int]]:
    """Return ``game_id -> (home_team_id, away_team_id)`` mapping."""
    game_teams: dict[int, tuple[int, int]] = {}
    if not shots.empty:
        _check_columns(shots, ["game_id", "home_team_id", "away_team_id"], "shots")
        unique_games = shots[["game_id", "home_team_id", "away_team_id"]].drop_duplicates(
            subset=["game_id"]
        )
        for row in unique_games.itertuples(index=False):
            game_teams[int(row.game_id)] = (int(row.home_team_id), int(row.away_team_id))

    shift_games = set(pd.to_numeric(shifts["game_id"], errors="raise").astype(int).unique())
    missing_games = shift_games - set(game_teams.keys())
    if missing_games:
        sub = shifts.loc[shifts["game_id"].isin(missing_games), ["game_id", "team_id"]]
        for gid, grp in sub.groupby("game_id"):
            teams = sorted(int(t) for t in grp["team_id"].unique())
            if len(teams) != 2:
                raise ValueError(
                    f"Game {gid} absent from shots must have 2 teams in shifts, found {teams}"
                )
            game_teams[int(gid)] = (teams[0], teams[1])
    return game_teams


def _update_refcount(counts: dict[int, int], player_id: int, delta: int) -> None:
    """Increment or decrement active player refcount, removing at zero."""
    new_val = counts.get(player_id, 0) + delta
    if new_val <= 0:
        counts.pop(player_id, None)
    else:
        counts[player_id] = new_val


def _lookup_5v5_stint(
    stint_starts: np.ndarray,
    stint_ends: np.ndarray,
    stint_is_5v5: np.ndarray,
    shot_time: float,
) -> int | None:
    """Find active 5v5 stint index containing ``shot_time`` via half-open [start, end).

    If ``shot_time`` lands at a shift/period boundary where the interval starting at
    ``shot_time`` is closed or non-5v5, fall back to ``shot_time - 0.5``.
    """
    if stint_starts.size == 0:
        return None
    pos = int(np.searchsorted(stint_starts, shot_time, side="right")) - 1
    if 0 <= pos < stint_starts.size and stint_starts[pos] <= shot_time < stint_ends[pos]:
        if stint_is_5v5[pos]:
            return pos

    fallback_time = shot_time - 0.5
    pos_fb = int(np.searchsorted(stint_starts, fallback_time, side="right")) - 1
    if (
        0 <= pos_fb < stint_starts.size
        and stint_starts[pos_fb] <= fallback_time < stint_ends[pos_fb]
        and stint_is_5v5[pos_fb]
    ):
        return pos_fb
    return None


def compute_5v5_stints_and_toi(
    shots: pd.DataFrame,
    shifts: pd.DataFrame,
    rosters: pd.DataFrame,
) -> ShiftSweepResult:
    """Compute exact regulation 5v5 TOI and on-ice shot attribution via sweep-line.

    Regulation 5v5 with both goalies is defined per elementary shift interval
    ``[t_j, t_{j+1})`` in ``period in {1, 2, 3}`` where both teams have exactly
    5 distinct active skaters and 1 distinct active goalie.
    """
    _check_columns(
        shifts,
        ["game_id", "player_id", "team_id", "period", "start_abs_seconds", "end_abs_seconds"],
        "shifts",
    )
    _check_unique_keys(rosters, ["game_id", "player_id"], "rosters")
    _check_columns(rosters, ["game_id", "player_id", "position_code"], "rosters")
    _check_columns(
        shots,
        ["game_id", "event_id", "period", "abs_game_seconds", "shooting_team_id", "home_team_id", "away_team_id"],
        "shots",
    )

    shots_work = shots.copy()
    if "stratum" not in shots_work.columns:
        shots_work["stratum"] = classify_goal_stratum(shots_work)

    reg_5v5_shots = shots_work.loc[
        (shots_work["stratum"].astype(str) == "5v5_goalies")
        & (pd.to_numeric(shots_work["period"], errors="coerce") <= 3)
    ].copy()

    game_teams = _resolve_game_teams(shots_work, shifts)

    reg_shifts = shifts.loc[
        pd.to_numeric(shifts["period"], errors="coerce").isin([1, 2, 3])
        & (
            pd.to_numeric(shifts["end_abs_seconds"], errors="coerce")
            > pd.to_numeric(shifts["start_abs_seconds"], errors="coerce")
        )
    ].copy()

    if reg_shifts.empty:
        empty_team_toi = pd.DataFrame(columns=["game_id", "team_id", "toi_5v5_seconds"])
        empty_player_toi = pd.DataFrame(
            columns=["game_id", "player_id", "team_id", "toi_5v5_seconds"]
        )
        empty_on_ice = pd.DataFrame(
            columns=[
                "game_id",
                "event_id",
                "player_id",
                "team_id",
                "is_goalie",
                "is_shooting_team",
            ]
        )
        n_shots = int(len(reg_5v5_shots))
        return ShiftSweepResult(
            team_game_toi=empty_team_toi,
            player_game_toi=empty_player_toi,
            shot_on_ice=empty_on_ice,
            qa={
                "n_games": 0,
                "n_game_periods": 0,
                "n_5v5_stints": 0,
                "total_5v5_stint_seconds": 0.0,
                "mean_team_5v5_min": 0.0,
                "n_5v5_reg_shots": n_shots,
                "n_5v5_shots_matched": 0,
                "n_5v5_shots_unmatched": n_shots,
                "shot_shift_match_rate": 0.0 if n_shots > 0 else 1.0,
            },
        )

    roster_pos = rosters[["game_id", "player_id", "position_code"]].copy()
    reg_shifts = reg_shifts.merge(
        roster_pos, on=["game_id", "player_id"], how="left", validate="many_to_one"
    )
    if reg_shifts["position_code"].isna().any():
        n_missing = int(reg_shifts["position_code"].isna().sum())
        raise ValueError(f"{n_missing} shift rows missing (game_id, player_id) in rosters")

    reg_shifts["is_goalie"] = reg_shifts["position_code"].astype(str).eq("G")
    reg_shifts = reg_shifts.sort_values(["game_id", "period"], kind="mergesort")

    shots_by_gp: dict[tuple[int, int], list[tuple[int, float, int]]] = defaultdict(list)
    for row in reg_5v5_shots[
        ["game_id", "period", "event_id", "abs_game_seconds", "shooting_team_id"]
    ].itertuples(index=False):
        shots_by_gp[(int(row.game_id), int(row.period))].append(
            (int(row.event_id), float(row.abs_game_seconds), int(row.shooting_team_id))
        )

    gids = reg_shifts["game_id"].to_numpy(dtype=np.int64)
    pers = reg_shifts["period"].to_numpy(dtype=np.int64)
    pids = reg_shifts["player_id"].to_numpy(dtype=np.int64)
    tids = reg_shifts["team_id"].to_numpy(dtype=np.int64)
    is_g = reg_shifts["is_goalie"].to_numpy(dtype=bool)
    starts = reg_shifts["start_abs_seconds"].to_numpy(dtype=np.float64)
    ends = reg_shifts["end_abs_seconds"].to_numpy(dtype=np.float64)

    change = np.empty(len(gids), dtype=bool)
    change[0] = True
    change[1:] = (gids[1:] != gids[:-1]) | (pers[1:] != pers[:-1])
    grp_starts = np.flatnonzero(change)
    grp_ends = np.append(grp_starts[1:], len(gids))

    team_game_toi_acc: dict[tuple[int, int], float] = defaultdict(float)
    player_game_toi_acc: dict[tuple[int, int, int], float] = defaultdict(float)

    on_ice_gids: list[int] = []
    on_ice_eids: list[int] = []
    on_ice_pids: list[int] = []
    on_ice_tids: list[int] = []
    on_ice_is_g: list[bool] = []
    on_ice_is_shoot: list[bool] = []

    n_5v5_stints = 0
    total_5v5_stint_seconds = 0.0
    n_shots_matched = 0
    n_game_periods = int(len(grp_starts))
    games_seen: set[int] = set()

    for s_idx, e_idx in zip(grp_starts, grp_ends):
        gid = int(gids[s_idx])
        per = int(pers[s_idx])
        games_seen.add(gid)
        home_tid, away_tid = game_teams[gid]

        events: dict[float, tuple[list[tuple[int, bool, bool]], list[tuple[int, bool, bool]]]] = {}
        for k in range(s_idx, e_idx):
            tid = int(tids[k])
            if tid == home_tid:
                is_home = True
            elif tid == away_tid:
                is_home = False
            else:
                raise ValueError(
                    f"Shift team_id {tid} in game {gid} does not match home={home_tid} or away={away_tid}"
                )
            tup = (int(pids[k]), is_home, bool(is_g[k]))
            t_start = float(starts[k])
            t_end = float(ends[k])
            if t_start not in events:
                events[t_start] = ([], [])
            events[t_start][0].append(tup)
            if t_end not in events:
                events[t_end] = ([], [])
            events[t_end][1].append(tup)

        times = sorted(events.keys())
        home_skaters: dict[int, int] = {}
        away_skaters: dict[int, int] = {}
        home_goalies: dict[int, int] = {}
        away_goalies: dict[int, int] = {}

        stint_starts_list: list[float] = []
        stint_ends_list: list[float] = []
        stint_5v5_list: list[bool] = []
        stint_rosters: list[
            tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None
        ] = []

        for j in range(len(times) - 1):
            t_cur = times[j]
            t_nxt = times[j + 1]
            adds, rems = events[t_cur]

            for pid, is_home, ig in rems:
                target = (
                    (home_goalies if is_home else away_goalies)
                    if ig
                    else (home_skaters if is_home else away_skaters)
                )
                _update_refcount(target, pid, -1)

            for pid, is_home, ig in adds:
                target = (
                    (home_goalies if is_home else away_goalies)
                    if ig
                    else (home_skaters if is_home else away_skaters)
                )
                _update_refcount(target, pid, 1)

            dt = t_nxt - t_cur
            is_5v5 = (
                len(home_skaters) == 5
                and len(away_skaters) == 5
                and len(home_goalies) == 1
                and len(away_goalies) == 1
            )
            stint_starts_list.append(t_cur)
            stint_ends_list.append(t_nxt)
            stint_5v5_list.append(is_5v5)

            if is_5v5:
                n_5v5_stints += 1
                total_5v5_stint_seconds += dt
                team_game_toi_acc[(gid, home_tid)] += dt
                team_game_toi_acc[(gid, away_tid)] += dt

                hs_tup = tuple(home_skaters.keys())
                as_tup = tuple(away_skaters.keys())
                hg_tup = tuple(home_goalies.keys())
                ag_tup = tuple(away_goalies.keys())

                for pid in hs_tup:
                    player_game_toi_acc[(gid, pid, home_tid)] += dt
                for pid in hg_tup:
                    player_game_toi_acc[(gid, pid, home_tid)] += dt
                for pid in as_tup:
                    player_game_toi_acc[(gid, pid, away_tid)] += dt
                for pid in ag_tup:
                    player_game_toi_acc[(gid, pid, away_tid)] += dt

                stint_rosters.append((hs_tup, hg_tup, as_tup, ag_tup))
            else:
                stint_rosters.append(None)

        gp_shots = shots_by_gp.get((gid, per))
        if gp_shots and stint_starts_list:
            sa = np.asarray(stint_starts_list, dtype=np.float64)
            ea = np.asarray(stint_ends_list, dtype=np.float64)
            f5 = np.asarray(stint_5v5_list, dtype=bool)
            for eid, shot_t, shoot_tid in gp_shots:
                stint_idx = _lookup_5v5_stint(sa, ea, f5, shot_t)
                if stint_idx is None:
                    continue
                roster_state = stint_rosters[stint_idx]
                if roster_state is None:
                    continue
                n_shots_matched += 1
                hs_tup, hg_tup, as_tup, ag_tup = roster_state
                home_shoot = shoot_tid == home_tid
                away_shoot = shoot_tid == away_tid

                for pid in hs_tup:
                    on_ice_gids.append(gid)
                    on_ice_eids.append(eid)
                    on_ice_pids.append(pid)
                    on_ice_tids.append(home_tid)
                    on_ice_is_g.append(False)
                    on_ice_is_shoot.append(home_shoot)
                for pid in hg_tup:
                    on_ice_gids.append(gid)
                    on_ice_eids.append(eid)
                    on_ice_pids.append(pid)
                    on_ice_tids.append(home_tid)
                    on_ice_is_g.append(True)
                    on_ice_is_shoot.append(home_shoot)
                for pid in as_tup:
                    on_ice_gids.append(gid)
                    on_ice_eids.append(eid)
                    on_ice_pids.append(pid)
                    on_ice_tids.append(away_tid)
                    on_ice_is_g.append(False)
                    on_ice_is_shoot.append(away_shoot)
                for pid in ag_tup:
                    on_ice_gids.append(gid)
                    on_ice_eids.append(eid)
                    on_ice_pids.append(pid)
                    on_ice_tids.append(away_tid)
                    on_ice_is_g.append(True)
                    on_ice_is_shoot.append(away_shoot)

    team_game_toi = pd.DataFrame(
        [
            {"game_id": gid, "team_id": tid, "toi_5v5_seconds": sec}
            for (gid, tid), sec in sorted(team_game_toi_acc.items())
        ],
        columns=["game_id", "team_id", "toi_5v5_seconds"],
    )
    player_game_toi = pd.DataFrame(
        [
            {"game_id": gid, "player_id": pid, "team_id": tid, "toi_5v5_seconds": sec}
            for (gid, pid, tid), sec in sorted(player_game_toi_acc.items())
        ],
        columns=["game_id", "player_id", "team_id", "toi_5v5_seconds"],
    )
    shot_on_ice = pd.DataFrame(
        {
            "game_id": np.asarray(on_ice_gids, dtype=np.int64),
            "event_id": np.asarray(on_ice_eids, dtype=np.int64),
            "player_id": np.asarray(on_ice_pids, dtype=np.int64),
            "team_id": np.asarray(on_ice_tids, dtype=np.int64),
            "is_goalie": np.asarray(on_ice_is_g, dtype=bool),
            "is_shooting_team": np.asarray(on_ice_is_shoot, dtype=bool),
        }
    )

    n_5v5_reg_shots = int(len(reg_5v5_shots))
    n_unmatched = n_5v5_reg_shots - n_shots_matched
    match_rate = float(n_shots_matched / n_5v5_reg_shots) if n_5v5_reg_shots > 0 else 1.0
    n_unique_teams = int(team_game_toi["team_id"].nunique()) if not team_game_toi.empty else 0
    mean_team_min = (
        float(team_game_toi.groupby("team_id")["toi_5v5_seconds"].sum().mean() / 60.0)
        if n_unique_teams > 0
        else 0.0
    )

    qa = {
        "n_games": int(len(games_seen)),
        "n_game_periods": n_game_periods,
        "n_5v5_stints": int(n_5v5_stints),
        "total_5v5_stint_seconds": float(total_5v5_stint_seconds),
        "mean_team_5v5_min": mean_team_min,
        "n_5v5_reg_shots": n_5v5_reg_shots,
        "n_5v5_shots_matched": int(n_shots_matched),
        "n_5v5_shots_unmatched": int(n_unmatched),
        "shot_shift_match_rate": match_rate,
    }
    return ShiftSweepResult(
        team_game_toi=team_game_toi,
        player_game_toi=player_game_toi,
        shot_on_ice=shot_on_ice,
        qa=qa,
    )


def _prepare_5v5_shot_flags(scored_shots: pd.DataFrame) -> pd.DataFrame:
    """Validate and extract regulation 5v5 shots with source-pop and xG columns."""
    _check_unique_keys(scored_shots, ["game_id", "event_id"], "scored_shots")
    _check_columns(
        scored_shots,
        [
            "season",
            "game_id",
            "event_id",
            "period",
            "home_team_id",
            "away_team_id",
            "shooting_team_id",
            "event_type",
            "shot_made",
            "xg",
            "xg_status",
        ],
        "scored_shots",
    )
    work = scored_shots.copy()
    if "stratum" not in work.columns:
        work["stratum"] = classify_goal_stratum(work)

    reg_5v5 = work.loc[
        (work["stratum"].astype(str) == "5v5_goalies")
        & (pd.to_numeric(work["period"], errors="coerce") <= 3)
    ].copy()

    shoot_id = reg_5v5["shooting_team_id"]
    home_id = reg_5v5["home_team_id"]
    away_id = reg_5v5["away_team_id"]
    valid_team = shoot_id.notna() & ((shoot_id == home_id) | (shoot_id == away_id))
    if not valid_team.all():
        raise ValueError(
            "scored_shots contains rows where shooting_team_id does not match home or away team"
        )

    ev = reg_5v5["event_type"].astype(str)
    ok = reg_5v5["xg_status"].astype(str) == "ok"
    reg_5v5["_is_goal"] = pd.to_numeric(reg_5v5["shot_made"], errors="coerce").fillna(0).eq(1)
    reg_5v5["_is_source_pop"] = ev.isin(STATSYUK_SOURCE_POP_EVENTS)
    reg_5v5["_is_unblocked"] = ev.isin(UNBLOCKED_SHOT_EVENTS)
    reg_5v5["_is_xg_usable"] = reg_5v5["_is_source_pop"] & ok & np.isfinite(
        pd.to_numeric(reg_5v5["xg"], errors="coerce")
    )
    reg_5v5["_xg_source_pop"] = np.where(
        reg_5v5["_is_xg_usable"],
        pd.to_numeric(reg_5v5["xg"], errors="coerce").astype(np.float64),
        0.0,
    )
    reg_5v5["_xg_goal_obs"] = np.where(
        reg_5v5["_is_goal"] & ok & np.isfinite(pd.to_numeric(reg_5v5["xg"], errors="coerce")),
        pd.to_numeric(reg_5v5["xg"], errors="coerce").astype(np.float64),
        np.nan,
    )
    return reg_5v5


def build_team_allplay_5v5(
    scored_shots: pd.DataFrame,
    team_game_toi: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate 5v5 all-play rates and PBP xG residuals by ``(season, team_id, role)``.

    For ``role == "goals_for"``, ``pbp_goals_vs_xG = GF - xGF``.
    For ``role == "goals_against"``, ``pbp_goals_vs_xG = GSAx = xGA - GA``
    so positive values indicate better performance in both roles.
    """
    _check_columns(team_game_toi, ["game_id", "team_id", "toi_5v5_seconds"], "team_game_toi")
    reg_5v5 = _prepare_5v5_shot_flags(scored_shots)

    if team_game_toi.empty and reg_5v5.empty:
        return pd.DataFrame()

    game_season_map = (
        scored_shots[["game_id", "season"]]
        .drop_duplicates(subset=["game_id"])
        .assign(season=lambda d: d["season"].astype(str))
    )
    toi_work = team_game_toi.merge(game_season_map, on="game_id", how="left", validate="many_to_one")
    if toi_work["season"].isna().any():
        seasons_avail = scored_shots["season"].astype(str).unique().tolist()
        if len(seasons_avail) == 1:
            toi_work["season"] = toi_work["season"].fillna(seasons_avail[0])
        else:
            raise ValueError("team_game_toi contains game_id missing season mapping")

    toi_agg = (
        toi_work.loc[pd.to_numeric(toi_work["toi_5v5_seconds"], errors="coerce") > 0]
        .groupby(["season", "team_id"], as_index=False)
        .agg(
            toi_5v5_seconds=("toi_5v5_seconds", "sum"),
            n_games_5v5=("game_id", "nunique"),
        )
    )
    toi_agg["toi_5v5_min"] = toi_agg["toi_5v5_seconds"].astype(np.float64) / 60.0

    gf = reg_5v5.copy()
    gf["team_id"] = gf["shooting_team_id"].astype(np.int64)
    gf["role"] = "goals_for"

    ga = reg_5v5.copy()
    ga["team_id"] = np.where(
        ga["shooting_team_id"] == ga["home_team_id"],
        ga["away_team_id"],
        ga["home_team_id"],
    ).astype(np.int64)
    ga["role"] = "goals_against"

    long_shots = pd.concat([gf, ga], ignore_index=True)
    long_shots["season"] = long_shots["season"].astype(str)

    shot_agg = (
        long_shots.groupby(["season", "team_id", "role"], as_index=False)
        .agg(
            allplay_goals_5v5=("_is_goal", "sum"),
            allplay_shots_source_pop_5v5=("_is_source_pop", "sum"),
            allplay_unblocked_shots_5v5=("_is_unblocked", "sum"),
            pbp_xG_total_5v5=("_xg_source_pop", "sum"),
            goal_obs_xG_mean=("_xg_goal_obs", "mean"),
        )
    )

    roles_df = pd.DataFrame({"role": list(TEAM_ROLES)})
    base_keys = toi_agg[["season", "team_id", "toi_5v5_min", "n_games_5v5"]].merge(
        roles_df, how="cross"
    )
    # Include any (season, team_id, role) that had shots even if 0 TOI (defensive guard).
    all_keys = (
        pd.concat(
            [base_keys[["season", "team_id", "role"]], shot_agg[["season", "team_id", "role"]]],
            ignore_index=True,
        )
        .drop_duplicates()
        .merge(
            toi_agg[["season", "team_id", "toi_5v5_min", "n_games_5v5"]],
            on=["season", "team_id"],
            how="left",
        )
        .merge(shot_agg, on=["season", "team_id", "role"], how="left")
    )

    for col in ("n_games_5v5", "allplay_goals_5v5", "allplay_shots_source_pop_5v5", "allplay_unblocked_shots_5v5"):
        all_keys[col] = all_keys[col].fillna(0).astype(np.int64)
    all_keys["toi_5v5_min"] = all_keys["toi_5v5_min"].fillna(0.0).astype(np.float64)
    all_keys["pbp_xG_total_5v5"] = all_keys["pbp_xG_total_5v5"].fillna(0.0).astype(np.float64)

    hours = np.where(all_keys["toi_5v5_min"] > 0.0, all_keys["toi_5v5_min"] / 60.0, np.nan)
    all_keys["goals_per_60_5v5"] = all_keys["allplay_goals_5v5"] / hours
    all_keys["shots_per_60_5v5"] = all_keys["allplay_shots_source_pop_5v5"] / hours
    all_keys["pbp_xG_per_60_5v5"] = all_keys["pbp_xG_total_5v5"] / hours

    is_gf = all_keys["role"].eq("goals_for")
    all_keys["pbp_goals_vs_xG"] = np.where(
        is_gf,
        all_keys["allplay_goals_5v5"] - all_keys["pbp_xG_total_5v5"],
        all_keys["pbp_xG_total_5v5"] - all_keys["allplay_goals_5v5"],
    )
    all_keys["context_population_label"] = CONTEXT_POPULATION_LABEL

    col_order = [
        "season",
        "team_id",
        "role",
        "toi_5v5_min",
        "n_games_5v5",
        "allplay_goals_5v5",
        "allplay_shots_source_pop_5v5",
        "allplay_unblocked_shots_5v5",
        "goals_per_60_5v5",
        "shots_per_60_5v5",
        "pbp_xG_total_5v5",
        "pbp_xG_per_60_5v5",
        "pbp_goals_vs_xG",
        "goal_obs_xG_mean",
        "context_population_label",
    ]
    out = (
        all_keys[col_order]
        .sort_values(["season", "role", "team_id"])
        .reset_index(drop=True)
    )
    return out


def build_player_allplay_5v5(
    scored_shots: pd.DataFrame,
    player_game_toi: pd.DataFrame,
    shot_on_ice: pd.DataFrame,
    rosters: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate 5v5 on-ice rates and xG residuals by ``(season, player_id, team_id, role)``.

    Preserves separate team tenures ``(player_id, team_id)`` so traded players'
    stints are never merged.

    For ``role == "attacking_buildup"``, ``on_ice_goals_vs_xG = GF - xGF``.
    For ``role == "defending_buildup"``, ``on_ice_goals_vs_xG = on_ice_GSAx = xGA - GA``.
    """
    _check_columns(
        player_game_toi, ["game_id", "player_id", "team_id", "toi_5v5_seconds"], "player_game_toi"
    )
    _check_columns(
        shot_on_ice,
        ["game_id", "event_id", "player_id", "team_id", "is_goalie", "is_shooting_team"],
        "shot_on_ice",
    )
    _check_unique_keys(rosters, ["game_id", "player_id"], "rosters")
    _check_columns(
        rosters, ["game_id", "player_id", "team_id", "position_code", "player_name"], "rosters"
    )

    reg_5v5 = _prepare_5v5_shot_flags(scored_shots)
    if player_game_toi.empty and shot_on_ice.empty:
        return pd.DataFrame()

    game_season_map = (
        scored_shots[["game_id", "season"]]
        .drop_duplicates(subset=["game_id"])
        .assign(season=lambda d: d["season"].astype(str))
    )

    toi_work = player_game_toi.merge(
        game_season_map, on="game_id", how="left", validate="many_to_one"
    )
    if toi_work["season"].isna().any():
        seasons_avail = scored_shots["season"].astype(str).unique().tolist()
        if len(seasons_avail) == 1:
            toi_work["season"] = toi_work["season"].fillna(seasons_avail[0])
        else:
            raise ValueError("player_game_toi contains game_id missing season mapping")

    toi_agg = (
        toi_work.loc[pd.to_numeric(toi_work["toi_5v5_seconds"], errors="coerce") > 0]
        .groupby(["season", "player_id", "team_id"], as_index=False)
        .agg(
            toi_5v5_seconds=("toi_5v5_seconds", "sum"),
            n_games_5v5=("game_id", "nunique"),
        )
    )
    toi_agg["toi_5v5_min"] = toi_agg["toi_5v5_seconds"].astype(np.float64) / 60.0

    # Authoritative roster metadata per (player_id, team_id) tenure
    roster_meta = (
        rosters[["player_id", "team_id", "player_name", "position_code"]]
        .drop_duplicates(subset=["player_id", "team_id"])
        .assign(is_goalie=lambda d: d["position_code"].astype(str).eq("G"))
    )

    shot_cols = reg_5v5[
        [
            "season",
            "game_id",
            "event_id",
            "_is_goal",
            "_is_source_pop",
            "_xg_source_pop",
            "_xg_goal_obs",
        ]
    ].assign(season=lambda d: d["season"].astype(str))

    on_ice_joined = shot_on_ice.merge(
        shot_cols, on=["game_id", "event_id"], how="inner", validate="many_to_one"
    )
    on_ice_joined["role"] = np.where(
        on_ice_joined["is_shooting_team"].to_numpy(dtype=bool),
        "attacking_buildup",
        "defending_buildup",
    )

    shot_agg = (
        on_ice_joined.groupby(["season", "player_id", "team_id", "role"], as_index=False)
        .agg(
            on_ice_goals_5v5=("_is_goal", "sum"),
            on_ice_shots_5v5=("_is_source_pop", "sum"),
            on_ice_xG_total_5v5=("_xg_source_pop", "sum"),
            on_ice_goal_obs_xG_mean=("_xg_goal_obs", "mean"),
        )
    )

    roles_df = pd.DataFrame({"role": list(PLAYER_ROLES)})
    base_keys = toi_agg[["season", "player_id", "team_id"]].merge(roles_df, how="cross")
    all_keys = (
        pd.concat(
            [
                base_keys,
                shot_agg[["season", "player_id", "team_id", "role"]],
            ],
            ignore_index=True,
        )
        .drop_duplicates()
        .merge(
            toi_agg[["season", "player_id", "team_id", "toi_5v5_min", "n_games_5v5"]],
            on=["season", "player_id", "team_id"],
            how="left",
        )
        .merge(shot_agg, on=["season", "player_id", "team_id", "role"], how="left")
        .merge(roster_meta, on=["player_id", "team_id"], how="left")
    )

    for col in ("n_games_5v5", "on_ice_goals_5v5", "on_ice_shots_5v5"):
        all_keys[col] = all_keys[col].fillna(0).astype(np.int64)
    all_keys["toi_5v5_min"] = all_keys["toi_5v5_min"].fillna(0.0).astype(np.float64)
    all_keys["on_ice_xG_total_5v5"] = (
        all_keys["on_ice_xG_total_5v5"].fillna(0.0).astype(np.float64)
    )
    all_keys["player_name"] = all_keys["player_name"].fillna("").astype(str)
    all_keys["position_code"] = all_keys["position_code"].fillna("").astype(str)
    all_keys["is_goalie"] = (
        all_keys["is_goalie"].astype("boolean").fillna(False).astype(bool)
    )

    hours = np.where(all_keys["toi_5v5_min"] > 0.0, all_keys["toi_5v5_min"] / 60.0, np.nan)
    all_keys["on_ice_goals_per_60"] = all_keys["on_ice_goals_5v5"] / hours
    all_keys["on_ice_shots_per_60"] = all_keys["on_ice_shots_5v5"] / hours
    all_keys["on_ice_xG_per_60"] = all_keys["on_ice_xG_total_5v5"] / hours

    is_atk = all_keys["role"].eq("attacking_buildup")
    all_keys["on_ice_goals_vs_xG"] = np.where(
        is_atk,
        all_keys["on_ice_goals_5v5"] - all_keys["on_ice_xG_total_5v5"],
        all_keys["on_ice_xG_total_5v5"] - all_keys["on_ice_goals_5v5"],
    )
    all_keys["context_population_label"] = CONTEXT_POPULATION_LABEL

    col_order = [
        "season",
        "player_id",
        "team_id",
        "role",
        "player_name",
        "position_code",
        "is_goalie",
        "toi_5v5_min",
        "n_games_5v5",
        "on_ice_goals_5v5",
        "on_ice_shots_5v5",
        "on_ice_goals_per_60",
        "on_ice_shots_per_60",
        "on_ice_xG_total_5v5",
        "on_ice_xG_per_60",
        "on_ice_goals_vs_xG",
        "on_ice_goal_obs_xG_mean",
        "context_population_label",
    ]
    out = (
        all_keys[col_order]
        .sort_values(["season", "role", "toi_5v5_min", "player_id", "team_id"], ascending=[True, True, False, True, True])
        .reset_index(drop=True)
    )
    return out
