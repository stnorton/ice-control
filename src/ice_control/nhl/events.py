"""Chronological, pre-event context independent of retrospective tracking labels."""

import math

import pandas as pd

SHOT_TYPES = {"goal", "shot-on-goal", "missed-shot", "blocked-shot"}
FORWARDS = {"C", "L", "R", "LW", "RW"}


def elapsed_seconds(clock):
    if not isinstance(clock, str):
        return None
    try:
        minutes, seconds = map(int, clock.split(":"))
        if minutes < 0 or not 0 <= seconds < 60:
            return None
        return minutes * 60 + seconds
    except ValueError:
        return None


def ordered_plays(pbp):
    """Sort by period, elapsed time and official sortOrder, never event ID."""
    indexed = list(enumerate(pbp.get("plays", [])))

    def key(item):
        i, p = item
        period = (p.get("periodDescriptor") or {}).get("number")
        time = elapsed_seconds(p.get("timeInPeriod"))
        return (
            period if period is not None else 99,
            time if time is not None else math.inf,
            p.get("sortOrder", i),
            i,
        )

    return [p for _, p in sorted(indexed, key=key)]


def decode_situation(code, shooting_team, home_team):
    code = str(code or "")
    if len(code) != 4 or not code.isdigit() or shooting_team is None:
        return {"situation": "unknown", "empty_net": None}
    ag, away, home, hg = map(int, code)
    own, opposing = (home, away) if shooting_team == home_team else (away, home)
    opposing_goalie = ag if shooting_team == home_team else hg
    situation = (
        "even_strength" if own == opposing else "power_play" if own > opposing else "short_handed"
    )
    return {"situation": situation, "empty_net": opposing_goalie == 0}


def event_tables(pbp):
    """One timeline row per event and Statsyuk input per non-shootout attempt.

    Score is reconstructed before incrementing goals. Roster ID supplies the
    shooting team, including blocked shots whose event owner may be the blocker.
    Missing source context remains null and gets a mapping-quality flag.
    """
    game = int(pbp["id"])
    home, away = pbp["homeTeam"]["id"], pbp["awayTeam"]["id"]
    roster = {r["playerId"]: r for r in pbp.get("rosterSpots", [])}
    timeline, shots = [], []
    hscore = ascore = 0
    prev = None
    for sequence, play in enumerate(ordered_plays(pbp)):
        desc = play.get("periodDescriptor") or {}
        d = play.get("details") or {}
        event = play.get("typeDescKey")
        period, clock = desc.get("number"), play.get("timeInPeriod")
        time = elapsed_seconds(clock)
        shootout = desc.get("periodType") == "SO"
        owner = d.get("eventOwnerTeamId")
        row = {
            "season": str(pbp["season"]),
            "game_id": game,
            "event_id": play.get("eventId"),
            "sequence": sequence,
            "event_type": event,
            "period": period,
            "period_type": desc.get("periodType"),
            "time_in_period": clock,
            "period_seconds": time,
            "abs_game_seconds": None
            if time is None or period is None
            else (period - 1) * 1200 + time,
            "x_coord": d.get("xCoord"),
            "y_coord": d.get("yCoord"),
            "event_owner_team_id": owner,
            "home_team_id": home,
            "away_team_id": away,
            "home_score_pre": hscore,
            "away_score_pre": ascore,
            "home_defending_side": play.get("homeTeamDefendingSide"),
            "situation_code": play.get("situationCode"),
        }
        goal = event == "goal" and not shootout
        expected_home = hscore + int(goal and owner == home)
        expected_away = ascore + int(goal and owner == away)
        score_mismatch = any(
            d.get(k) is not None and d[k] != expected
            for k, expected in [("homeScore", expected_home), ("awayScore", expected_away)]
        )
        row["score_details_mismatch"] = score_mismatch
        row["home_score_post"] = expected_home
        row["away_score_post"] = expected_away
        if event in SHOT_TYPES and not shootout:
            pid = d.get("scoringPlayerId") if goal else d.get("shootingPlayerId")
            player = roster.get(pid, {})
            team = player.get("teamId")
            flags = []
            if team is None:
                flags.append("shooter_missing_from_roster")
                if event != "blocked-shot":
                    team = owner
            if event == "blocked-shot" and owner == team:
                flags.append("blocked_owner_equals_shooter_team")
            if score_mismatch:
                flags.append("reported_score_disagrees")
            prev_d = (prev or {}).get("details") or {}
            prev_desc = (prev or {}).get("periodDescriptor") or {}
            previous_time = elapsed_seconds((prev or {}).get("timeInPeriod"))
            same_period = previous_time is not None and prev_desc.get("number") == period
            delta = time - previous_time if same_period and time is not None else None
            flip = None
            side = play.get("homeTeamDefendingSide")
            if side in {"left", "right"} and team is not None:
                flip = (1 if side == "left" else -1) * (1 if team == home else -1)
            own_state = decode_situation(play.get("situationCode"), team, home)
            prev_kind = (prev or {}).get("typeDescKey")
            shot = {
                **row,
                "game_date": pbp.get("gameDate"),
                "game_type": pbp.get("gameType"),
                "shooting_player_id": pid,
                "shooting_team_id": team,
                "scoring_player_id": d.get("scoringPlayerId"),
                "player_position": player.get("positionCode"),
                "goalie_in_net_id": d.get("goalieInNetId"),
                "shot_type": d.get("shotType"),
                "shot_made": int(goal),
                "flip": flip,
                "x_att": None if flip is None or d.get("xCoord") is None else flip * d["xCoord"],
                "y_att": None if flip is None or d.get("yCoord") is None else flip * d["yCoord"],
                "previous_event_id": (prev or {}).get("eventId"),
                "previous_event_type": prev_kind,
                "rebound_proxy": bool(
                    delta is not None
                    and 0 <= delta <= 3
                    and prev_kind in {"shot-on-goal", "missed-shot", "blocked-shot"}
                ),
                "rush_proxy": bool(
                    delta is not None
                    and 0 <= delta <= 5
                    and flip is not None
                    and prev_d.get("xCoord") is not None
                    and flip * prev_d["xCoord"] < 25
                    and d.get("xCoord") is not None
                    and flip * d["xCoord"] >= 25
                ),
                **own_state,
                "mapping_flags": ";".join(flags),
                "xCoord": d.get("xCoord"),
                "yCoord": d.get("yCoord"),
                "period_number": period,
                "is_forward": int(player.get("positionCode") in FORWARDS) if player else None,
                "time_in_period": clock,
                "prev_event_period": prev_desc.get("number"),
                "prev_event_time": (prev or {}).get("timeInPeriod"),
                "prev_event_x": prev_d.get("xCoord"),
                "prev_event_y": prev_d.get("yCoord"),
                "homeScore": hscore,
                "awayScore": ascore,
                "shotType": d.get("shotType"),
            }
            shots.append(shot)
        timeline.append(row)
        if goal:
            if owner == home:
                hscore += 1
            elif owner == away:
                ascore += 1
            else:
                raise ValueError(f"Goal {game}/{play.get('eventId')} has unknown scoring team")
        prev = play
    return pd.DataFrame(timeline), pd.DataFrame(shots)


def goal_tags(goal):
    tags = [goal["situation"]]
    if goal["period"] == 4:
        tags.append("overtime")
    if goal["empty_net"]:
        tags.append("empty_net")
    if goal["shot_type"] in {"tip-in", "deflected"}:
        tags.append("tip_or_deflection")
    if goal["shot_type"] in {"backhand", "slap", "wrap-around"}:
        tags.append(str(goal["shot_type"]))
    for name in ["rebound_proxy", "rush_proxy"]:
        if goal[name]:
            tags.append(name)
    return tags
