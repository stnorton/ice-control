#!/usr/bin/env python3
"""Local runner for eker3777/nhl-tracking-pipeline with in-progress season safety.

Uses the cloned upstream pipeline in ``tools/nhl-tracking-pipeline/src`` and
stores raw/processed/audit outputs under ``data/nhl-tracking-pipeline`` by
default.

Why this wrapper exists:
    Upstream ``scrape_raw.py`` walks game numbers until consecutive HTTP 404s.
    For an *in-progress* NHL season (e.g. 2026-27), future scheduled games
    return HTTP 200 with ``gameState == "FUT"`` and zero plays. Saving those
    would cache empty PBP/shift files and waste time scanning hundreds of
    unplayed games. This wrapper checks ``gameState`` before writing to disk
    and only archives completed games (``OFF`` / ``FINAL``), stopping cleanly
    after ``--stop-after-unplayed`` consecutive unplayed or 404 games.

Examples:
    # Quick 3-game smoke check for the current season:
    python scripts/sync_nhl_tracking.py --max-games 3

    # Full incremental sync of all completed games in the current season:
    python scripts/sync_nhl_tracking.py

    # Rebuild processed + continuous tracking tables offline from raw/:
    python scripts/sync_nhl_tracking.py --steps build stints tracking
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PIPELINE_SRC = REPO_ROOT / "tools" / "nhl-tracking-pipeline" / "src"
DEFAULT_ARCHIVE_ROOT = REPO_ROOT / "data" / "nhl-tracking-pipeline"
FINAL_GAME_STATES = frozenset({"OFF", "FINAL"})


def default_current_season(today: dt.date | None = None) -> str:
    """Return the active NHL season string (e.g. '20262027' in Dec 2026)."""
    d = today or dt.date.today()
    start_year = d.year if d.month >= 9 else d.year - 1
    return f"{start_year}{start_year + 1}"


def _import_pipeline_modules():
    if not PIPELINE_SRC.exists():
        raise FileNotFoundError(
            f"Missing cloned pipeline at {PIPELINE_SRC}. "
            "Clone https://github.com/eker3777/nhl-tracking-pipeline.git "
            "into tools/nhl-tracking-pipeline."
        )
    src_str = str(PIPELINE_SRC)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)

    import build_processed
    import edge_scrape
    import pipeline_common as pc
    import shifts_html
    import stints

    return pc, shifts_html, edge_scrape, build_processed, stints


def scrape_completed_game(
    pc,
    lay,
    season: str,
    game: int,
    *,
    delay: float,
    force: bool,
    log_path: Path,
):
    """Fetch PBP, shifts, and goal sprites for a game only if it is completed.

    Returns ``(counts, outcome)`` where ``outcome`` is one of:
      - ``"final"``: completed game archived (or already cached)
      - ``"unplayed"``: HTTP 200 but gameState not in OFF/FINAL (not written)
      - ``"404"``: game id does not exist
      - ``"error"``: transient/parse error
    """
    counts = {
        "pbp": 0,
        "shifts": 0,
        "sprites": 0,
        "sprite_403": 0,
        "cached": 0,
        "errors": 0,
    }

    def logrow(**kw):
        pc.append_jsonl(
            log_path,
            {"season": season, "game": game, "ts": time.time(), **kw},
        )

    pbp_path = lay.pbp(season, game)
    pbp = None
    if pc.exists_nonempty(pbp_path) and not force:
        try:
            cached = json.loads(pbp_path.read_bytes())
        except ValueError:
            cached = None
        if isinstance(cached, dict) and cached.get("gameState") in FINAL_GAME_STATES:
            pbp = cached
            counts["cached"] += 1

    if pbp is None:
        res = pc.get(pc.PBP_URL.format(game=game), delay=delay)
        logrow(
            kind="pbp",
            status=res.status,
            attempts=res.attempts,
            bytes=(len(res.content) if res.content else 0),
            error=res.error,
        )
        if not res.ok:
            if res.status == 404:
                return counts, "404"
            counts["errors"] += 1
            return counts, "error"
        if not isinstance(res.json, dict):
            counts["errors"] += 1
            logrow(kind="pbp", status="unparseable")
            return counts, "error"

        game_state = res.json.get("gameState")
        if game_state not in FINAL_GAME_STATES:
            logrow(kind="pbp_skip", game_state=game_state)
            return counts, "unplayed"

        pc.write_raw(pbp_path, res.content)
        counts["pbp"] += 1
        pbp = res.json

    # Shift charts
    shifts_path = lay.shifts(season, game)
    if pc.exists_nonempty(shifts_path) and not force:
        counts["cached"] += 1
    else:
        res = pc.get(pc.SHIFTS_URL.format(game=game), delay=delay)
        logrow(
            kind="shifts",
            status=res.status,
            attempts=res.attempts,
            bytes=(len(res.content) if res.content else 0),
            error=res.error,
        )
        if res.ok:
            pc.write_raw(shifts_path, res.content)
            counts["shifts"] += 1
        else:
            counts["errors"] += 1

    # Goal sprites
    for goal in pc.enumerate_goals(pbp):
        eid = goal["event_id"]
        if eid is None:
            continue
        sp_path = lay.sprite(season, game, eid)
        if pc.exists_nonempty(sp_path) and not force:
            counts["cached"] += 1
            continue
        res = pc.get(
            pc.SPRITE_URL.format(season=season, game=game, event=eid),
            delay=delay,
        )
        logrow(
            kind="sprite",
            event=eid,
            status=res.status,
            attempts=res.attempts,
            bytes=(len(res.content) if res.content else 0),
            error=res.error,
        )
        if res.ok:
            pc.write_raw(sp_path, res.content)
            counts["sprites"] += 1
        elif res.status == 403:
            counts["sprite_403"] += 1
        else:
            counts["errors"] += 1

    return counts, "final"


def scrape_season_completed(
    pc,
    lay,
    season: str,
    *,
    game_type: int,
    delay: float,
    force: bool,
    stop_after_unplayed: int,
    max_games: int,
    start_game: int = 1,
):
    """Walk season game numbers upward, archiving only completed games."""
    log_path = lay.fetch_log(season)
    print(f"\n=== SCRAPE season {season} (type {game_type}, completed-only) ===", flush=True)
    print(f"    logging to {log_path}", flush=True)

    totals = {
        "games": 0,
        "pbp_new": 0,
        "goals_sprites": 0,
        "sprite_403": 0,
        "shifts": 0,
        "cached_files": 0,
        "unplayed_skipped": 0,
        "missing_404": 0,
        "errors": 0,
    }
    consecutive_stop = 0
    t0 = time.time()

    for number in range(start_game, start_game + max_games):
        gid = pc.game_id(season, game_type, number)
        counts, outcome = scrape_completed_game(
            pc,
            lay,
            season,
            gid,
            delay=delay,
            force=force,
            log_path=log_path,
        )

        if outcome in ("404", "unplayed"):
            consecutive_stop += 1
            if outcome == "404":
                totals["missing_404"] += 1
            else:
                totals["unplayed_skipped"] += 1
            if consecutive_stop >= stop_after_unplayed:
                print(
                    f"    stop: {consecutive_stop} consecutive unplayed/404 games "
                    f"at game #{number} ({gid}); current season frontier reached.",
                    flush=True,
                )
                break
            continue

        consecutive_stop = 0
        if outcome == "final":
            totals["games"] += 1
        totals["pbp_new"] += counts["pbp"]
        totals["goals_sprites"] += counts["sprites"]
        totals["sprite_403"] += counts["sprite_403"]
        totals["shifts"] += counts["shifts"]
        totals["cached_files"] += counts["cached"]
        totals["errors"] += counts["errors"]

        if number % 25 == 0 or max_games <= 10 or counts["errors"]:
            elapsed = (time.time() - t0) / 60.0
            print(
                f"    game #{number} {gid}: "
                f"+{counts['sprites']} sprites ({counts['cached']} cached) | "
                f"total: {totals['games']} games, "
                f"{totals['goals_sprites']} new sprites, "
                f"{totals['errors']} errors, {elapsed:.1f} min",
                flush=True,
            )

    dt_min = (time.time() - t0) / 60.0
    print(
        f"    DONE {season}: {totals['games']} completed games, "
        f"{totals['goals_sprites']} new sprites, "
        f"{totals['sprite_403']} sprite-403, "
        f"{totals['shifts']} new shifts, "
        f"{totals['unplayed_skipped']} unplayed skipped, "
        f"{totals['errors']} errors, {dt_min:.1f} min",
        flush=True,
    )
    return totals


def main() -> None:
    default_season = default_current_season()
    ap = argparse.ArgumentParser(
        description="Sync current-season NHL goal tracking using eker3777/nhl-tracking-pipeline."
    )
    ap.add_argument(
        "--seasons",
        nargs="+",
        default=[default_season],
        help=f"Season(s) to sync (default: {default_season})",
    )
    ap.add_argument(
        "--root",
        default=str(DEFAULT_ARCHIVE_ROOT),
        help=f"Archive root holding raw/, processed/, audit/ (default: {DEFAULT_ARCHIVE_ROOT})",
    )
    ap.add_argument(
        "--steps",
        nargs="+",
        choices=["all", "scrape", "shifts-html", "edge", "build", "stints", "tracking"],
        default=["all"],
        help=(
            "Steps to run (default: all = scrape + shifts-html + build + stints + tracking; "
            "add --with-edge to include Edge season aggregates)."
        ),
    )
    ap.add_argument(
        "--with-edge",
        action="store_true",
        help="Also fetch NHL Edge season aggregates during --steps all.",
    )
    ap.add_argument("--game-type", type=int, default=2, help="2 = regular season")
    ap.add_argument("--delay", type=float, default=0.7, help="Seconds between HTTP requests")
    ap.add_argument("--force", action="store_true", help="Re-fetch cached raw files")
    ap.add_argument(
        "--stop-after-unplayed",
        type=int,
        default=20,
        help="Stop after N consecutive unplayed (FUT/PRE/LIVE) or 404 games",
    )
    ap.add_argument("--start-game", type=int, default=1, help="First game number to check")
    ap.add_argument(
        "--max-games",
        type=int,
        default=1500,
        help="Max game numbers to check per season (use e.g. 3 for a quick smoke check)",
    )
    args = ap.parse_args()

    pc, shifts_html, edge_scrape, build_processed, stints = _import_pipeline_modules()

    steps = set(args.steps)
    if "all" in steps:
        steps = {"scrape", "shifts-html", "build", "stints", "tracking"}
        if args.with_edge:
            steps.add("edge")

    lay = pc.Layout(args.root)
    t0 = time.time()
    print(
        f"NHL tracking sync | seasons={args.seasons} | steps={sorted(steps)} | "
        f"root={lay.root.resolve()}",
        flush=True,
    )

    if "scrape" in steps:
        for season in args.seasons:
            scrape_season_completed(
                pc,
                lay,
                season,
                game_type=args.game_type,
                delay=args.delay,
                force=args.force,
                stop_after_unplayed=args.stop_after_unplayed,
                max_games=args.max_games,
                start_game=args.start_game,
            )

    if "shifts-html" in steps:
        for season in args.seasons:
            shifts_html.fetch_missing(lay, season, args.delay, args.force)

    if "edge" in steps:
        for season in args.seasons:
            edge_scrape.scrape_edge_season(
                lay, season, args.game_type, args.delay, args.force
            )

    if steps & {"build", "tracking"}:
        for season in args.seasons:
            pc.require_raw(lay, season, sprites=("tracking" in steps))

    position_map = None
    if "build" in steps:
        position_map = build_processed.build_players(lay)
        for season in args.seasons:
            build_processed.build_season(lay, season, position_map)

    if "stints" in steps:
        for season in args.seasons:
            stints.build_stints(lay, season)

    if "tracking" in steps:
        if position_map is None:
            position_map = build_processed.build_players(lay)
        for season in args.seasons:
            print(f"\n=== TRACKING season {season} ===", flush=True)
            build_processed.build_tracking(lay, season, position_map)

    print(
        f"\nALL DONE in {(time.time() - t0) / 60:.2f} min. "
        f"Outputs under {lay.root.resolve()}",
        flush=True,
    )


if __name__ == "__main__":
    main()
