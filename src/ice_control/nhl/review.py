"""Static rink audit graphics and a self-contained local review index."""

import html

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch


def draw_rink(ax):
    ax.add_patch(
        FancyBboxPatch(
            (-100, -42.5),
            200,
            85,
            boxstyle="round,pad=0,rounding_size=28",
            fill=False,
            color="#334155",
        )
    )
    for x, color in [(-25, "#2563eb"), (0, "#ef4444"), (25, "#2563eb")]:
        ax.plot([x, x], [-42.5, 42.5], color=color, alpha=0.3)
    for x in [-89, 89]:
        ax.plot([x, x], [-3, 3], color="#ef4444", linewidth=3)
    ax.set(xlim=(-103, 103), ylim=(-45, 45), aspect="equal")
    ax.tick_params(labelsize=7)


def frame_plot(ax, clip, audit, seconds=0):
    draw_rink(ax)
    times = clip[["frame_idx", "seconds_to_shot"]].drop_duplicates().dropna()
    if times.empty:
        ax.text(0, 0, "Release unavailable", ha="center")
        return
    target = times.loc[times.seconds_to_shot.le(seconds + 1e-5)]
    if target.empty:
        ax.text(0, 0, "Frame unavailable", ha="center")
        return
    frame_id = target.sort_values("frame_idx").iloc[-1].frame_idx
    frame = clip.loc[clip.frame_idx.eq(frame_id)]
    players = frame.loc[frame.entity_type.eq("player")]
    for team, color in [
        (audit.shooting_team_id, "#2563eb"),
        (
            audit.away_team_id
            if audit.shooting_team_id == audit.home_team_id
            else audit.home_team_id,
            "#ef4444",
        ),
    ]:
        skaters = players.loc[players.team_id.eq(team)]
        ax.scatter(skaters.x_att, skaters.y_att, c=color, s=50, edgecolor="white", zorder=3)
        for player in skaters.itertuples():
            ax.annotate(
                str(int(player.sweater_number))
                if player.sweater_number is not None and not np.isnan(float(player.sweater_number))
                else "?",
                (player.x_att, player.y_att),
                xytext=(3, 4),
                textcoords="offset points",
                fontsize=7,
                color=color,
            )
    scorer = players.loc[players.player_id.eq(audit.shooting_player_id)]
    ax.scatter(scorer.x_att, scorer.y_att, s=120, facecolors="none", edgecolors="#f59e0b", zorder=4)
    puck = frame.loc[frame.entity_type.eq("puck")]
    ax.scatter(puck.x_att, puck.y_att, c="black", s=20, zorder=5)
    path = clip.loc[clip.entity_type.eq("puck") & clip.seconds_to_shot.between(-5, seconds)]
    ax.plot(path.x_att, path.y_att, color="#64748b", alpha=0.5, linewidth=1)
    if audit.flip is not None and not np.isnan(float(audit.flip)):
        ax.scatter(
            [audit.x_coord * audit.flip],
            [audit.y_coord * audit.flip],
            marker="x",
            color="#059669",
            s=60,
            zorder=4,
        )
    ax.set_title(
        f"{float(frame.seconds_to_shot.iloc[0]):+.1f}s relative to inferred release", fontsize=9
    )


def create_review(audit, tracking, output):
    output.mkdir(parents=True, exist_ok=True)
    selected = audit.loc[audit.selected_for_review].sort_values(["game_id", "event_id"])
    groups = {k: v for k, v in tracking.groupby(["game_id", "event_id"])}
    gallery = []
    for goal in selected.itertuples(index=False):
        clip = groups.get((goal.game_id, goal.event_id))
        if clip is None:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(16, 4), layout="constrained")
        for ax, time in zip(axes, [-2, -1, 0], strict=True):
            frame_plot(ax, clip, goal, time)
        fig.suptitle(
            f"Game {goal.game_id} · event {goal.event_id} · {goal.shot_type} · "
            f"{goal.situation} · {goal.quality_status}\n"
            "Blue: scoring team | Red: opponent | Gold ring: scorer | "
            "Black: puck | Green x: recorded shot location",
            fontsize=10,
        )
        name = f"goal_{goal.game_id}_{goal.event_id}.png"
        fig.savefig(output / name, dpi=120)
        plt.close(fig)
        gallery.append(
            f"<article><h3>{goal.game_id}/{goal.event_id}: "
            f'{html.escape(str(goal.quality_flags))}</h3><img src="{name}" '
            f'alt="Goal tracking audit"></article>'
        )
    rows = list(selected.itertuples(index=False))
    for offset in range(0, len(rows), 8):
        fig, axes = plt.subplots(4, 2, figsize=(14, 14), layout="constrained")
        for ax, goal in zip(axes.flat, rows[offset : offset + 8]):
            clip = groups.get((goal.game_id, goal.event_id))
            if clip is not None:
                frame_plot(ax, clip, goal)
            ax.set_title(
                f"{goal.game_id}/{goal.event_id} · {goal.shot_type}\n"
                f"{goal.situation} · {goal.quality_status}",
                fontsize=9,
            )
        for ax in list(axes.flat)[len(rows[offset : offset + 8]) :]:
            ax.set_visible(False)
        fig.savefig(output / f"montage_{offset // 8 + 1:02}.png", dpi=120)
        plt.close(fig)
    columns = ["game_id", "event_id", "shot_type", "situation", "quality_status", "quality_flags"]
    document = (
        '<!doctype html><html><meta charset="utf-8"><title>NHL pilot review</title>'
        "<style>body{font:16px system-ui;margin:32px;color:#172033}"
        "img{width:100%;max-width:1600px}td,th{padding:8px;border:1px solid #ddd}"
        "article{margin-top:32px}</style><h1>NHL goal tracking: pilot review</h1>"
        "<p>Retrospective shot alignment, with ±1 second game-clock uncertainty. "
        "Flags identify cases requiring interpretation. Graphics alone do not "
        "verify the true instant of a tip or release.</p>"
        + selected[columns].to_html(index=False, escape=True)
        + "".join(gallery)
        + "</html>"
    )
    (output / "index.html").write_text(document, encoding="utf-8")
    review = selected[columns].copy()
    review["manual_review_status"] = "pending"
    review["reviewer_notes"] = ""
    review.to_csv(output / "manual_review_template.csv", index=False)
