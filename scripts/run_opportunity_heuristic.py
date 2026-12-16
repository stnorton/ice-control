"""Evaluate the deterministic geometric access heuristic F_i^heur on NHL pilot goals."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ice_control.control import estimate_velocities  # noqa: E402
from ice_control.opportunity import HeuristicParams, score_frame_opportunity  # noqa: E402
from ice_control.xg.hypothetical import HypotheticalXGScorer  # noqa: E402

DATA_DIR = ROOT / "data" / "nhl" / "pilot-20242025" / "analysis"
OUTPUT_DIR = ROOT / "outputs" / "opportunity_heuristic"

ANCHOR_OFFSETS = (-2.0, -1.0, -0.5, 0.0)
BUILDUP_OFFSETS = tuple(round(-0.5 * k, 1) for k in range(10, -1, -1))


def _make_synthetic_frame(players: list[dict], puck_xy: tuple[float, float]) -> pd.DataFrame:
    rows = []
    for idx, p in enumerate(players):
        rows.append(
            {
                "game_id": 0,
                "event_id": 0,
                "frame_idx": 0,
                "entity_id": idx + 1,
                "player_id": int(p["player_id"]),
                "entity_type": "player",
                "is_scoring_team": bool(p["is_scoring_team"]),
                "is_goalie": bool(p.get("is_goalie", False)),
                "x_att": float(p["x"]),
                "y_att": float(p["y"]),
                "vx": float(p.get("vx", 0.0)),
                "vy": float(p.get("vy", 0.0)),
            }
        )
    rows.append(
        {
            "game_id": 0,
            "event_id": 0,
            "frame_idx": 0,
            "entity_id": 999,
            "player_id": -1,
            "entity_type": "puck",
            "is_scoring_team": pd.NA,
            "is_goalie": pd.NA,
            "x_att": float(puck_xy[0]),
            "y_att": float(puck_xy[1]),
            "vx": 0.0,
            "vy": 0.0,
        }
    )
    return pd.DataFrame(rows)


def run_canonical_scenarios(
    scorer: HypotheticalXGScorer, params: HeuristicParams
) -> dict[str, dict]:
    """Run the 6 canonical synthetic tactical scenarios and return exact outputs."""
    base_pass_players = [
        {"player_id": 1, "is_scoring_team": True, "x": 62.0, "y": 18.0},
        {"player_id": 2, "is_scoring_team": True, "x": 72.0, "y": -12.0},
        {"player_id": 9, "is_scoring_team": False, "is_goalie": True, "x": 87.0, "y": 0.0},
    ]

    scenarios: list[tuple[str, str, pd.DataFrame]] = [
        (
            "puck_carrier",
            "Uncontested carrier in high slot at (70, 0) with defender behind play at (62, 0)",
            _make_synthetic_frame(
                [
                    {"player_id": 1, "is_scoring_team": True, "x": 70.0, "y": 0.0},
                    {"player_id": 20, "is_scoring_team": False, "x": 62.0, "y": 0.0},
                    {"player_id": 9, "is_scoring_team": False, "is_goalie": True, "x": 87.0, "y": 0.0},
                ],
                puck_xy=(70.0, 0.0),
            ),
        ),
        (
            "open_receiver",
            "Carrier at (62, 18), unguarded receiver at (72, -12), defender far at (50, 30)",
            _make_synthetic_frame(
                base_pass_players
                + [{"player_id": 20, "is_scoring_team": False, "x": 50.0, "y": 30.0}],
                puck_xy=(62.0, 18.0),
            ),
        ),
        (
            "marked_receiver",
            "Same geometry as open_receiver, with defender tightly marking receiver at (72, -13.5)",
            _make_synthetic_frame(
                base_pass_players
                + [{"player_id": 20, "is_scoring_team": False, "x": 72.0, "y": -13.5}],
                puck_xy=(62.0, 18.0),
            ),
        ),
        (
            "blocked_passing_lane",
            "Same geometry as open_receiver, with defender standing on pass midpoint at (67, 3)",
            _make_synthetic_frame(
                base_pass_players
                + [{"player_id": 20, "is_scoring_team": False, "x": 67.0, "y": 3.0}],
                puck_xy=(62.0, 18.0),
            ),
        ),
        (
            "loose_puck",
            "Loose puck at (70, 0) with equidistant attacker (70, 8) and defender (70, -8)",
            _make_synthetic_frame(
                [
                    {"player_id": 1, "is_scoring_team": True, "x": 70.0, "y": 8.0},
                    {"player_id": 20, "is_scoring_team": False, "x": 70.0, "y": -8.0},
                    {"player_id": 9, "is_scoring_team": False, "is_goalie": True, "x": 87.0, "y": 0.0},
                ],
                puck_xy=(70.0, 0.0),
            ),
        ),
        (
            "behind_net_player",
            "Carrier at (65, 10) plus ineligible behind-net attacker at (93, 2)",
            _make_synthetic_frame(
                [
                    {"player_id": 1, "is_scoring_team": True, "x": 65.0, "y": 10.0},
                    {"player_id": 2, "is_scoring_team": True, "x": 93.0, "y": 2.0},
                    {"player_id": 20, "is_scoring_team": False, "x": 75.0, "y": -5.0},
                    {"player_id": 9, "is_scoring_team": False, "is_goalie": True, "x": 87.0, "y": 0.0},
                ],
                puck_xy=(65.0, 10.0),
            ),
        ),
    ]

    out: dict[str, dict] = {}
    for name, desc, frame in scenarios:
        res = score_frame_opportunity(frame, scorer, params)
        players_list = []
        for row in res.player_table.itertuples(index=False):
            players_list.append(
                {
                    "player_id": int(row.player_id),
                    "role": str(row.role),
                    "x_att": float(row.x_att),
                    "y_att": float(row.y_att),
                    "q_status": str(row.q_status),
                    "q_i": None if np.isnan(row.q_i) else float(row.q_i),
                    "pass_lane_clearance": float(row.pass_lane_clearance),
                    "shot_lane_clearance": float(row.shot_lane_clearance),
                    "marking_clearance": float(row.marking_clearance),
                    "access_raw": float(row.access_raw),
                    "F_i": float(row.F_i),
                    "P_cond_shooter": float(row.P_cond_shooter),
                    "O_i": float(row.O_i),
                }
            )
        out[name] = {
            "description": desc,
            "possession_state": res.possession_state,
            "carrier_player_id": res.carrier_player_id,
            "F_attack_total": float(res.F_attack_total),
            "F_other_or_no_shot": float(res.F_other_or_no_shot),
            "O_attack": float(res.O_attack),
            "players": players_list,
        }
    return out


def _ranking_metrics(ranks: list[float]) -> dict[str, float | int]:
    arr = np.asarray(ranks, dtype=np.float64)
    return {
        "n_goals": int(len(arr)),
        "top1_rate": float(np.mean(arr <= 1.0)),
        "top2_rate": float(np.mean(arr <= 2.0)),
        "mrr": float(np.mean(1.0 / arr)),
        "mean_rank": float(np.mean(arr)),
    }


def _draw_oz_rink(ax: plt.Axes) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (-100.0, -42.5),
            200.0,
            85.0,
            boxstyle="round,pad=0,rounding_size=28",
            fill=False,
            edgecolor="#1e293b",
            linewidth=1.3,
            zorder=2,
        )
    )
    ax.plot([25.0, 25.0], [-42.5, 42.5], color="#2563eb", linewidth=1.2, alpha=0.55, zorder=1)
    ax.plot([89.0, 89.0], [-36.5, 36.5], color="#dc2626", linewidth=1.0, alpha=0.35, zorder=1)
    ax.plot([89.0, 89.0], [-3.0, 3.0], color="#b91c1c", linewidth=3.0, zorder=3)
    ax.scatter([89.0], [0.0], c="white", edgecolors="#b91c1c", s=30, zorder=4)
    ax.set_xlim(18.0, 102.0)
    ax.set_ylim(-44.5, 44.5)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=7)


def _plot_sample_panels(
    chosen_goals: pd.DataFrame,
    release_frames: pd.DataFrame,
    scorer: HypotheticalXGScorer,
    params: HeuristicParams,
    out_path: Path,
) -> list[dict]:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6), layout="constrained")
    axes_flat = axes.ravel()
    plotted = []

    for idx, goal in enumerate(chosen_goals.itertuples(index=False)):
        ax = axes_flat[idx]
        frame = release_frames.loc[
            (release_frames["game_id"] == goal.game_id)
            & (release_frames["event_id"] == goal.event_id)
        ]
        res = score_frame_opportunity(frame, scorer, params)
        tbl = res.player_table
        _draw_oz_rink(ax)

        players = frame.loc[frame["entity_type"] == "player"]
        puck = frame.loc[frame["entity_type"] == "puck"].iloc[0]
        puck_x, puck_y = float(puck["x_att"]), float(puck["y_att"])

        scorer_ids = set(
            players.loc[players["is_scorer"].fillna(False), "player_id"].astype(int).tolist()
        )

        # Draw passing lanes from puck to eligible receivers (alpha by pass_lane_clearance).
        for row in tbl.itertuples(index=False):
            if row.role == "receiver":
                ax.plot(
                    [puck_x, row.x_att],
                    [puck_y, row.y_att],
                    linestyle="--",
                    color="#0284c7",
                    linewidth=1.2 + 2.0 * row.pass_lane_clearance,
                    alpha=0.25 + 0.65 * row.pass_lane_clearance,
                    zorder=2,
                )
            if row.F_i >= 0.08:
                ax.plot(
                    [row.x_att, 89.0],
                    [row.y_att, 0.0],
                    linestyle=":",
                    color="#0f766e",
                    linewidth=1.0 + 2.5 * row.F_i,
                    alpha=0.35 + 0.55 * row.shot_lane_clearance,
                    zorder=2,
                )

        # Defending skaters & goalie.
        defn = players.loc[~players["is_scoring_team"].astype("boolean").fillna(False)]
        def_sk = defn.loc[~defn["is_goalie"].astype("boolean").fillna(False)]
        def_gk = defn.loc[defn["is_goalie"].astype("boolean").fillna(False)]
        ax.scatter(
            def_sk["x_att"],
            def_sk["y_att"],
            c="#dc2626",
            marker="^",
            s=65,
            edgecolors="white",
            linewidths=0.8,
            zorder=5,
            label="Defending skaters" if idx == 0 else None,
        )
        ax.quiver(
            def_sk["x_att"],
            def_sk["y_att"],
            def_sk["vx"] * 0.35,
            def_sk["vy"] * 0.35,
            angles="xy",
            scale_units="xy",
            scale=1.0,
            color="#dc2626",
            width=0.004,
            zorder=4,
        )
        if not def_gk.empty:
            ax.scatter(
                def_gk["x_att"],
                def_gk["y_att"],
                c="#991b1b",
                marker="s",
                s=55,
                edgecolors="white",
                linewidths=0.8,
                zorder=5,
            )

        # Attacking skaters sized by F_i and annotated with F_i, q_i, O_i.
        for row in tbl.itertuples(index=False):
            is_actual_scorer = int(row.player_id) in scorer_ids
            is_carrier = row.role == "carrier"
            size = 75.0 + 360.0 * float(row.F_i)
            edge = "#facc15" if is_actual_scorer else ("#0f172a" if is_carrier else "white")
            lw = 2.2 if is_actual_scorer else (1.8 if is_carrier else 0.9)
            color = "#94a3b8" if row.role == "ineligible" else "#1d4ed8"
            ax.scatter(
                [row.x_att],
                [row.y_att],
                c=color,
                s=size,
                edgecolors=edge,
                linewidths=lw,
                zorder=6,
            )
            if row.x_att >= 15.0:
                q_str = f"{row.q_i:.2f}" if np.isfinite(row.q_i) else "NA"
                tag = f"{'*' if is_actual_scorer else ''}{'C' if is_carrier else ''}"
                if tag:
                    tag = f"[{tag}] "
                label = f"{tag}F={row.F_i:.2f}\nq={q_str}, O={row.O_i:.3f}"
                ax.annotate(
                    label,
                    (row.x_att, row.y_att),
                    xytext=(4, 4),
                    textcoords="offset points",
                    fontsize=6.5,
                    color="#0f172a",
                    bbox={"boxstyle": "round,pad=0.15", "fc": "white", "alpha": 0.78, "ec": "none"},
                    zorder=8,
                )

        ax.scatter(
            [puck_x],
            [puck_y],
            c="#facc15",
            marker="o",
            s=42,
            edgecolors="#0f172a",
            linewidths=0.9,
            zorder=7,
            label="Puck" if idx == 0 else None,
        )

        ax.set_title(
            f"Goal {goal.game_id}/{goal.event_id} ({goal.shot_type}, {goal.situation})\n"
            f"State={res.possession_state} | F_A={res.F_attack_total:.3f} | "
            f"O_A={res.O_attack:.3f}",
            fontsize=9.5,
        )
        plotted.append(
            {
                "game_id": int(goal.game_id),
                "event_id": int(goal.event_id),
                "possession_state": res.possession_state,
                "F_attack_total": float(res.F_attack_total),
                "O_attack": float(res.O_attack),
            }
        )

    fig.suptitle(
        "Geometric Access Heuristic F_i^heur & Pilot O_A^heur at Shot Release "
        "(Blue: Attacking sized by F_i, * = Actual Scorer, C = Carrier, Red: Defending)",
        fontsize=11,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return plotted


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    t_total0 = time.perf_counter()

    audit = pd.read_parquet(DATA_DIR / "goal_audit.parquet")
    tracking = pd.read_parquet(DATA_DIR / "tracking.parquet")

    ready_goals = audit.loc[audit["quality_status"] == "ready"].copy()
    ready_keys = ready_goals[["game_id", "event_id"]]
    ready_tracking = tracking.merge(ready_keys, on=["game_id", "event_id"], how="inner")

    t_vel0 = time.perf_counter()
    vel_tracking = estimate_velocities(ready_tracking)
    vel_elapsed = time.perf_counter() - t_vel0

    scorer = HypotheticalXGScorer()
    params = HeuristicParams()

    # 1. Canonical synthetic scenarios.
    canonical = run_canonical_scenarios(scorer, params)
    (OUTPUT_DIR / "canonical_scenarios.json").write_text(
        json.dumps(canonical, indent=2), encoding="utf-8"
    )

    # 2. Score all frames on the 0.5 s buildup cadence (seconds_to_shot in [-5.0, 0.0]).
    # Exact dyadic floats match BUILDUP_OFFSETS; round to 3 decimals for robustness.
    rounded_offset = np.round(vel_tracking["seconds_to_shot"].to_numpy(dtype=np.float64), 3)
    buildup_mask = np.isin(rounded_offset, BUILDUP_OFFSETS)
    buildup_frames = vel_tracking.loc[buildup_mask].copy()
    buildup_frames["_offset_key"] = np.round(buildup_frames["seconds_to_shot"], 3)

    t_score0 = time.perf_counter()
    buildup_rows: list[dict] = []
    release_rows: list[dict] = []
    player_release_frames: list[pd.DataFrame] = []

    ranking_records: dict[float, dict[str, list[float]]] = {
        off: {"F_i_heur": [], "O_i_heur": [], "dist_to_puck_only": [], "q_i_only": []}
        for off in ANCHOR_OFFSETS
    }

    for (game_id, event_id, offset_val), frame in buildup_frames.groupby(
        ["game_id", "event_id", "_offset_key"], sort=True
    ):
        res = score_frame_opportunity(frame, scorer, params)
        tbl = res.player_table

        # Post-hoc ground truth lookup ONLY for diagnostic ranking (never passed to heuristic).
        att_players = frame.loc[
            (frame["entity_type"] == "player")
            & (frame["is_scoring_team"].astype("boolean").fillna(False))
            & (~frame["is_goalie"].astype("boolean").fillna(False))
        ]
        truth_map = att_players.set_index("player_id")[["is_scorer", "is_assist1"]]
        scorer_mask = truth_map.loc[tbl["player_id"], "is_scorer"].fillna(False).to_numpy(dtype=bool)
        scorer_idx_arr = np.flatnonzero(scorer_mask)

        f_vals = tbl["F_i"].to_numpy(dtype=np.float64)
        o_vals = tbl["O_i"].to_numpy(dtype=np.float64)
        d_puck_vals = tbl["dist_to_puck_ft"].to_numpy(dtype=np.float64)
        q_vals = tbl["q_i"].to_numpy(dtype=np.float64)
        q_score = np.where(np.isfinite(q_vals), q_vals, -1.0)

        ranks_f = rankdata(-f_vals, method="average")
        ranks_o = rankdata(-o_vals, method="average")
        ranks_d = rankdata(d_puck_vals, method="average")
        ranks_q = rankdata(-q_score, method="average")

        if len(scorer_idx_arr) == 1:
            s_pos = int(scorer_idx_arr[0])
            s_pid = int(tbl["player_id"].iloc[s_pos])
            s_f = float(f_vals[s_pos])
            s_o = float(o_vals[s_pos])
            s_q = float(q_vals[s_pos]) if np.isfinite(q_vals[s_pos]) else np.nan
            s_rank_f = float(ranks_f[s_pos])
            s_rank_o = float(ranks_o[s_pos])
            if float(offset_val) in ranking_records:
                rec = ranking_records[float(offset_val)]
                rec["F_i_heur"].append(s_rank_f)
                rec["O_i_heur"].append(s_rank_o)
                rec["dist_to_puck_only"].append(float(ranks_d[s_pos]))
                rec["q_i_only"].append(float(ranks_q[s_pos]))
        else:
            s_pid = -1
            s_f = np.nan
            s_o = np.nan
            s_q = np.nan
            s_rank_f = np.nan
            s_rank_o = np.nan

        n_att = int(len(tbl))
        n_elig = int((tbl["role"] != "ineligible").sum())
        top_f_pid = int(tbl["player_id"].iloc[int(np.argmax(f_vals))]) if n_att > 0 else -1
        top_o_pid = int(tbl["player_id"].iloc[int(np.argmax(o_vals))]) if n_att > 0 else -1
        frame_idx_val = int(frame["frame_idx"].iloc[0])

        buildup_rows.append(
            {
                "game_id": int(game_id),
                "event_id": int(event_id),
                "frame_idx": frame_idx_val,
                "seconds_to_shot": float(offset_val),
                "possession_state": res.possession_state,
                "carrier_player_id": -1 if res.carrier_player_id is None else int(res.carrier_player_id),
                "F_attack_total": float(res.F_attack_total),
                "F_other_or_no_shot": float(res.F_other_or_no_shot),
                "O_attack": float(res.O_attack),
                "n_attack_skaters": n_att,
                "n_eligible_attack_skaters": n_elig,
                "scorer_F_i": s_f,
                "scorer_O_i": s_o,
                "scorer_rank_F": s_rank_f,
                "scorer_rank_O": s_rank_o,
            }
        )

        if float(offset_val) == 0.0:
            release_rows.append(
                {
                    "game_id": int(game_id),
                    "event_id": int(event_id),
                    "frame_idx": frame_idx_val,
                    "seconds_to_shot": 0.0,
                    "possession_state": res.possession_state,
                    "carrier_player_id": (
                        -1 if res.carrier_player_id is None else int(res.carrier_player_id)
                    ),
                    "F_attack_total": float(res.F_attack_total),
                    "F_other_or_no_shot": float(res.F_other_or_no_shot),
                    "O_attack": float(res.O_attack),
                    "n_attack_skaters": n_att,
                    "n_eligible_attack_skaters": n_elig,
                    "top_F_player_id": top_f_pid,
                    "top_O_player_id": top_o_pid,
                    "scorer_player_id": s_pid,
                    "scorer_F_i": s_f,
                    "scorer_O_i": s_o,
                    "scorer_q_i": s_q,
                    "scorer_rank_F": s_rank_f,
                    "scorer_rank_O": s_rank_o,
                }
            )
            pt = tbl.copy()
            pt.insert(0, "possession_state", res.possession_state)
            pt.insert(0, "seconds_to_shot", 0.0)
            pt.insert(0, "frame_idx", frame_idx_val)
            pt.insert(0, "event_id", int(event_id))
            pt.insert(0, "game_id", int(game_id))
            pt["is_scorer"] = scorer_mask
            pt["is_assist1"] = (
                truth_map.loc[tbl["player_id"], "is_assist1"].fillna(False).to_numpy(dtype=bool)
            )
            player_release_frames.append(pt)

    score_elapsed = time.perf_counter() - t_score0

    buildup_df = pd.DataFrame(buildup_rows)
    release_df = pd.DataFrame(release_rows)
    meta_cols = ["game_id", "event_id", "shot_type", "situation", "selected_for_review", "empty_net"]
    release_df = release_df.merge(ready_goals[meta_cols], on=["game_id", "event_id"], how="left")
    player_release_df = pd.concat(player_release_frames, ignore_index=True)

    buildup_df.to_parquet(OUTPUT_DIR / "buildup_opportunity.parquet", index=False)
    release_df.to_parquet(OUTPUT_DIR / "release_opportunity.parquet", index=False)
    player_release_df.to_parquet(OUTPUT_DIR / "player_release_opportunity.parquet", index=False)

    # 3. Sample annotated release panels for 4 review-selected goals.
    review_ready = ready_goals.loc[ready_goals["selected_for_review"]].sort_values(
        ["game_id", "event_id"]
    )
    if len(review_ready) >= 4:
        idxs = [0, len(review_ready) // 3, (2 * len(review_ready)) // 3, len(review_ready) - 1]
        chosen_goals = review_ready.iloc[idxs]
    else:
        chosen_goals = ready_goals.sort_values(["game_id", "event_id"]).head(4)
    release_frames = buildup_frames.loc[buildup_frames["_offset_key"] == 0.0].copy()
    plotted_goals = _plot_sample_panels(
        chosen_goals,
        release_frames,
        scorer,
        params,
        OUTPUT_DIR / "sample_opportunity_panels.png",
    )

    # 4. Aggregate summary diagnostics.
    shooter_ranking = {}
    for off in ANCHOR_OFFSETS:
        shooter_ranking[f"{off:+.1f}s"] = {
            method: _ranking_metrics(ranks) for method, ranks in ranking_records[off].items()
        }

    buildup_by_offset = {}
    for off, grp in buildup_df.groupby("seconds_to_shot", sort=True):
        buildup_by_offset[f"{off:+.1f}s"] = {
            "n_goals": int(len(grp)),
            "mean_F_attack_total": float(grp["F_attack_total"].mean()),
            "mean_O_attack": float(grp["O_attack"].mean()),
            "median_O_attack": float(grp["O_attack"].median()),
            "possession_counts": {
                str(k): int(v) for k, v in grp["possession_state"].value_counts().items()
            },
        }

    total_elapsed = time.perf_counter() - t_total0
    summary = {
        "n_ready_goals": int(len(ready_goals)),
        "n_release_frames": int(len(release_df)),
        "n_buildup_frames": int(len(buildup_df)),
        "timing_seconds": {
            "velocity_estimation": float(vel_elapsed),
            "opportunity_scoring": float(score_elapsed),
            "ms_per_frame": float(1000.0 * score_elapsed / len(buildup_df)),
            "total_script": float(total_elapsed),
        },
        "release_summary": {
            "possession_state_counts": {
                str(k): int(v) for k, v in release_df["possession_state"].value_counts().items()
            },
            "mean_F_attack_total": float(release_df["F_attack_total"].mean()),
            "mean_F_other_or_no_shot": float(release_df["F_other_or_no_shot"].mean()),
            "mean_O_attack": float(release_df["O_attack"].mean()),
            "median_O_attack": float(release_df["O_attack"].median()),
            "p90_O_attack": float(release_df["O_attack"].quantile(0.90)),
            "max_O_attack": float(release_df["O_attack"].max()),
        },
        "buildup_possession_state_counts": {
            str(k): int(v) for k, v in buildup_df["possession_state"].value_counts().items()
        },
        "buildup_by_offset": buildup_by_offset,
        "retrospective_shooter_ranking_note": (
            "Untrained heuristic sanity check on observed goal buildups only; "
            "never calibrated all-play probability."
        ),
        "retrospective_shooter_ranking": shooter_ranking,
        "plotted_sample_goals": plotted_goals,
    }
    (OUTPUT_DIR / "heuristic_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
