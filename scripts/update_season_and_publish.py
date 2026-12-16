#!/usr/bin/env python3
"""Single-command incremental update, QA verification, and GitHub Pages publish pipeline."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
FINAL_GAME_STATES = frozenset({"OFF", "FINAL"})
MAX_EXPLORER_HTML_BYTES = 25 * 1024 * 1024
EXPECTED_SCHEMA_VERSION = "explorer-v4"
EXPECTED_TEAM_COUNT = 32
RAW_MATH_ARTIFACTS = ("C_A(z,t)", "_{i", "^IPW", "_0^T")
STRATA_ORDER = ("even_strength", "power_play", "shorthanded", "other")

ROBOTS_META_RE = re.compile(
    r'<meta\s+name=["\']robots["\']\s+content=["\']noindex,\s*nofollow["\']\s*/?>',
    re.IGNORECASE,
)
EXPLORER_DATA_RE = re.compile(
    r'<script\b[^>]*\bid=["\']explorer-data["\'][^>]*>(.*?)</script>',
    re.DOTALL | re.IGNORECASE,
)
SCRIPT_BLOCK_RE = re.compile(r"<script\b[^>]*>.*?</script>", re.DOTALL | re.IGNORECASE)
NUMERIC_ONLY_RE = re.compile(r"^\d+$")
FALLBACK_PLAYER_RE = re.compile(r"^Player\s+\S+$", re.IGNORECASE)
INVALID_TEXT_VALUES = frozenset({"", "none", "unknown", "nan", "null"})


def default_current_season(today: dt.date | None = None) -> str:
    """Return the active NHL season string (e.g. '20262027' in Dec 2026)."""
    d = today or dt.date.today()
    start_year = d.year if d.month >= 9 else d.year - 1
    return f"{start_year}{start_year + 1}"


def format_season_label(season: str) -> str:
    """Format an 8-digit NHL season id as YYYY-YY (e.g. '20262027' -> '2026-27')."""
    s = season.strip()
    if len(s) == 8 and s.isdigit():
        return f"{s[:4]}-{s[6:8]}"
    return s


def _resolve_repo_path(path: Path) -> Path:
    return path if path.is_absolute() else (REPO_ROOT / path)


def count_completed_games(pbp_dir: Path) -> int:
    """Count completed (OFF/FINAL) game JSON files in raw/pbp/<season>."""
    if not pbp_dir.exists():
        return 0
    completed = 0
    for json_path in pbp_dir.glob("*.json"):
        try:
            payload = json.loads(json_path.read_bytes())
        except (OSError, ValueError):
            continue
        if isinstance(payload, dict) and payload.get("gameState") in FINAL_GAME_STATES:
            completed += 1
    return completed


def _situation_stratum(val: Any) -> str:
    s = str(val or "").strip().lower()
    if s == "even_strength":
        return "even_strength"
    if s == "power_play":
        return "power_play"
    if s in ("short_handed", "shorthanded"):
        return "shorthanded"
    return "other"


def _allocate_strata_quotas(counts: dict[str, int], max_goals: int) -> dict[str, int]:
    """Deterministically allocate up to max_goals across non-empty strata."""
    non_empty = [s for s in STRATA_ORDER if counts.get(s, 0) > 0]
    if not non_empty or max_goals <= 0:
        return {s: 0 for s in STRATA_ORDER}

    total_avail = sum(counts[s] for s in non_empty)
    target = min(max_goals, total_avail)
    quotas = {s: 0 for s in STRATA_ORDER}

    if target <= len(non_empty):
        for s in non_empty[:target]:
            quotas[s] = 1
        return quotas

    for s in non_empty:
        quotas[s] = 1

    remaining = target - len(non_empty)
    surplus = {s: counts[s] - 1 for s in non_empty}
    total_surplus = sum(surplus.values())
    if remaining <= 0 or total_surplus <= 0:
        return quotas

    exact = {s: remaining * surplus[s] / total_surplus for s in non_empty}
    remainders: list[tuple[float, int, str]] = []
    assigned = 0
    for idx, s in enumerate(non_empty):
        add = min(surplus[s], int(exact[s]))
        quotas[s] += add
        assigned += add
        remainders.append((exact[s] - int(exact[s]), -idx, s))

    leftover = remaining - assigned
    if leftover > 0:
        remainders.sort(reverse=True)
        for _, _, s in remainders:
            if leftover == 0:
                break
            if quotas[s] < counts[s]:
                quotas[s] += 1
                leftover -= 1

    return quotas


def _even_indices(n_rows: int, k: int) -> list[int]:
    if k <= 0 or n_rows <= 0:
        return []
    if k >= n_rows:
        return list(range(n_rows))
    if k == 1:
        return [0]
    return [int(round(i * (n_rows - 1) / (k - 1))) for i in range(k)]


def build_review_cohort(
    season_dir: Path,
    review_dir: Path,
    max_goals: int = 25,
) -> dict[str, Any]:
    """Build a deterministic stratified review cohort with roster/player metadata intact."""
    season_analysis = season_dir / "analysis"
    goal_audit_src = season_analysis / "goal_audit.parquet"
    tracking_src = season_analysis / "tracking.parquet"
    rosters_src = season_analysis / "rosters.parquet"
    players_src = season_dir / "processed" / "players.parquet"

    for req_path in (goal_audit_src, tracking_src, rosters_src, players_src):
        if not req_path.exists():
            raise FileNotFoundError(f"Missing required season file for review cohort: {req_path}")

    ga = pd.read_parquet(goal_audit_src)
    if "quality_status" not in ga.columns or "observed_buildup_seconds" not in ga.columns:
        raise ValueError("goal_audit.parquet must contain quality_status and observed_buildup_seconds")

    buildup = pd.to_numeric(ga["observed_buildup_seconds"], errors="coerce").fillna(-1.0)
    eligible = ga.loc[(ga["quality_status"].astype(str) == "ready") & (buildup >= 4.5)].copy()
    eligible = eligible.sort_values(["game_id", "event_id"], kind="mergesort").reset_index(drop=True)

    if "situation" in eligible.columns:
        eligible["_stratum"] = eligible["situation"].map(_situation_stratum)
    else:
        eligible["_stratum"] = "other"

    stratum_counts = {s: int((eligible["_stratum"] == s).sum()) for s in STRATA_ORDER}
    quotas = _allocate_strata_quotas(stratum_counts, max_goals)

    selected_parts: list[pd.DataFrame] = []
    for s in STRATA_ORDER:
        k = quotas[s]
        if k <= 0:
            continue
        sub = eligible.loc[eligible["_stratum"] == s].reset_index(drop=True)
        idx = _even_indices(len(sub), k)
        selected_parts.append(sub.iloc[idx])

    if selected_parts:
        selected_ga = (
            pd.concat(selected_parts, ignore_index=True)
            .drop(columns=["_stratum"])
            .sort_values(["game_id", "event_id"], kind="mergesort")
            .reset_index(drop=True)
        )
    else:
        selected_ga = eligible.iloc[0:0].drop(columns=["_stratum"]).copy()

    selected_ga["selected_for_review"] = True

    review_analysis = review_dir / "analysis"
    review_processed = review_dir / "processed"
    review_analysis.mkdir(parents=True, exist_ok=True)
    review_processed.mkdir(parents=True, exist_ok=True)

    selected_ga.to_parquet(review_analysis / "goal_audit.parquet", index=False)

    # Filter tracking.parquet via pyarrow game_id pushdown so large seasons stay fast.
    if selected_ga.empty:
        schema = pq.read_schema(tracking_src)
        empty_tbl = pa.Table.from_pylist([], schema=schema)
        pq.write_table(empty_tbl, review_analysis / "tracking.parquet")
        tracking_rows = 0
    else:
        selected_gids = sorted({int(g) for g in selected_ga["game_id"].tolist()})
        selected_keys = {
            (int(r.game_id), int(r.event_id))
            for r in selected_ga[["game_id", "event_id"]].itertuples(index=False)
        }
        tr_table = pq.read_table(
            tracking_src,
            filters=[("game_id", "in", selected_gids)],
        )
        tr_df = tr_table.to_pandas()
        key_mask = [
            (int(g), int(e)) in selected_keys
            for g, e in zip(tr_df["game_id"], tr_df["event_id"], strict=True)
        ]
        selected_tr = tr_df.loc[key_mask].reset_index(drop=True)
        selected_tr.to_parquet(review_analysis / "tracking.parquet", index=False)
        tracking_rows = int(len(selected_tr))

    shutil.copy2(rosters_src, review_analysis / "rosters.parquet")
    shutil.copy2(players_src, review_processed / "players.parquet")

    return {
        "eligible_goals": int(len(eligible)),
        "selected_goals": int(len(selected_ga)),
        "selected_by_stratum": {s: quotas[s] for s in STRATA_ORDER if quotas[s] > 0},
        "tracking_rows": tracking_rows,
    }


def _is_bad_team_abbrev(value: Any) -> bool:
    if value is None:
        return True
    s = str(value).strip()
    if s.lower() in INVALID_TEXT_VALUES:
        return True
    if NUMERIC_ONLY_RE.fullmatch(s) is not None:
        return True
    return False


def _is_bad_player_name(value: Any) -> bool:
    if value is None:
        return True
    s = str(value).strip()
    if s.lower() in INVALID_TEXT_VALUES:
        return True
    if NUMERIC_ONLY_RE.fullmatch(s) is not None:
        return True
    if FALLBACK_PLAYER_RE.fullmatch(s) is not None:
        return True
    return False


def _iter_table_records(
    table_obj: Any,
    table_label: str,
) -> tuple[list[str], list[dict[str, Any]], str | None]:
    if not isinstance(table_obj, dict):
        return [], [], f"{table_label}: missing or non-dict table"
    cols = table_obj.get("columns")
    rows = table_obj.get("rows")
    if not isinstance(cols, list) or not isinstance(rows, list):
        return [], [], f"{table_label}: missing columns or rows list"
    records: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        if isinstance(row, dict):
            records.append(row)
        elif isinstance(row, (list, tuple)):
            if len(row) != len(cols):
                return cols, [], f"{table_label}: row {idx} length {len(row)} != {len(cols)}"
            records.append(dict(zip(cols, row, strict=True)))
        else:
            return cols, [], f"{table_label}: invalid row type at index {idx}"
    return [str(c) for c in cols], records, None


def _print_qa_summary_table(rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    print("\n=== Explorer QA Summary ===")
    header = (
        f"{'Season':<10} {'Teams':>6} {'Players':>8} {'Goals':>6} "
        f"{'BadTeams':>9} {'BadPlayers':>11} {'HTML Size':>11}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['season']:<10} {r['teams']:>6} {r['players']:>8} {r['goals']:>6} "
            f"{r['unresolved_teams']:>9} {r['unresolved_players']:>11} {r['html_size']:>11}"
        )


def verify_explorer_html(html_path: Path, *, print_summary: bool = True) -> list[str]:
    """Validate explorer HTML integrity and strict team/player name resolution."""
    errors: list[str] = []
    if not html_path.exists():
        return [f"Explorer HTML not found: {html_path}"]

    size_bytes = html_path.stat().st_size
    size_label = f"{size_bytes / (1024 * 1024):.2f} MiB"
    if size_bytes >= MAX_EXPLORER_HTML_BYTES:
        errors.append(
            f"HTML size {size_bytes} bytes ({size_label}) exceeds 25 MiB limit ({MAX_EXPLORER_HTML_BYTES})"
        )

    html_text = html_path.read_text(encoding="utf-8")

    if ROBOTS_META_RE.search(html_text) is None:
        errors.append('Missing <meta name="robots" content="noindex, nofollow"> tag')

    visible_html = SCRIPT_BLOCK_RE.sub("", html_text)
    for artifact in RAW_MATH_ARTIFACTS:
        if artifact in visible_html:
            errors.append(f"Raw math artifact {artifact!r} found in visible HTML")

    match = EXPLORER_DATA_RE.search(html_text)
    if match is None:
        errors.append("Missing <script id=\"explorer-data\" type=\"application/json\"> block")
        return errors

    try:
        payload = json.loads(match.group(1))
    except ValueError as exc:
        errors.append(f"Invalid explorer-data JSON: {exc}")
        return errors

    if not isinstance(payload, dict):
        errors.append("explorer-data JSON root must be an object")
        return errors

    schema_version = payload.get("schema_version")
    if schema_version != EXPECTED_SCHEMA_VERSION:
        errors.append(
            f"Expected schema_version {EXPECTED_SCHEMA_VERSION!r}, got {schema_version!r}"
        )

    seasons = payload.get("seasons")
    if not isinstance(seasons, dict) or not seasons:
        errors.append("explorer-data JSON has no seasons dictionary")
        return errors

    ready_seasons = [
        (sid, spec)
        for sid, spec in seasons.items()
        if isinstance(spec, dict) and spec.get("status") == "ready"
    ]
    if not ready_seasons:
        errors.append("explorer-data JSON contains zero ready seasons")
        return errors

    summary_rows: list[dict[str, Any]] = []
    for sid, season in ready_seasons:
        unresolved_teams = 0
        unresolved_players = 0

        team_abbrevs = season.get("team_abbrevs")
        valid_team_abbrevs: dict[str, str] = {}
        if not isinstance(team_abbrevs, dict) or not team_abbrevs:
            errors.append(f"[{sid}] team_abbrevs missing or empty")
            unresolved_teams += 1
        else:
            for tid, abbrev in team_abbrevs.items():
                if _is_bad_team_abbrev(abbrev):
                    errors.append(f"[{sid}] team_abbrevs[{tid!r}] has invalid abbrev {abbrev!r}")
                    unresolved_teams += 1
                else:
                    valid_team_abbrevs[str(tid)] = str(abbrev).strip()

        def _check_team_table(tbl_name: str, tbl_obj: Any, *, require_32: bool) -> int:
            nonlocal unresolved_teams
            cols, recs, tbl_err = _iter_table_records(tbl_obj, f"[{sid}] {tbl_name}")
            if tbl_err is not None:
                errors.append(tbl_err)
                unresolved_teams += 1
                return 0
            if require_32 and len(recs) != EXPECTED_TEAM_COUNT:
                errors.append(
                    f"[{sid}] {tbl_name} expected {EXPECTED_TEAM_COUNT} rows, found {len(recs)}"
                )
            has_abbrev = "team_abbrev" in cols
            has_id = "team_id" in cols
            if recs and not has_abbrev and not has_id:
                errors.append(f"[{sid}] {tbl_name} has neither team_abbrev nor team_id column")
                unresolved_teams += 1
                return len(recs)
            for idx, rec in enumerate(recs):
                if has_abbrev and _is_bad_team_abbrev(rec.get("team_abbrev")):
                    errors.append(
                        f"[{sid}] {tbl_name} row {idx} invalid team_abbrev {rec.get('team_abbrev')!r}"
                    )
                    unresolved_teams += 1
                if has_id:
                    tid_val = rec.get("team_id")
                    resolved = None if tid_val is None else valid_team_abbrevs.get(str(tid_val))
                    if resolved is None:
                        errors.append(
                            f"[{sid}] {tbl_name} row {idx} unresolved team_id {tid_val!r} in team_abbrevs"
                        )
                        unresolved_teams += 1
            return len(recs)

        def _check_player_table(tbl_name: str, tbl_obj: Any) -> int:
            nonlocal unresolved_teams, unresolved_players
            cols, recs, tbl_err = _iter_table_records(tbl_obj, f"[{sid}] {tbl_name}")
            if tbl_err is not None:
                errors.append(tbl_err)
                unresolved_players += 1
                return 0
            if "player_name" not in cols:
                errors.append(f"[{sid}] {tbl_name} missing player_name column")
                unresolved_players += 1
                return len(recs)
            has_abbrev = "team_abbrev" in cols
            has_id = "team_id" in cols
            if recs and not has_abbrev and not has_id:
                errors.append(f"[{sid}] {tbl_name} has neither team_abbrev nor team_id column")
                unresolved_teams += 1
            for idx, rec in enumerate(recs):
                pname = rec.get("player_name")
                if _is_bad_player_name(pname):
                    errors.append(
                        f"[{sid}] {tbl_name} row {idx} invalid player_name {pname!r}"
                    )
                    unresolved_players += 1
                if has_abbrev and _is_bad_team_abbrev(rec.get("team_abbrev")):
                    errors.append(
                        f"[{sid}] {tbl_name} row {idx} invalid team_abbrev {rec.get('team_abbrev')!r}"
                    )
                    unresolved_teams += 1
                elif has_id:
                    tid_val = rec.get("team_id")
                    resolved = None if tid_val is None else valid_team_abbrevs.get(str(tid_val))
                    if resolved is None:
                        errors.append(
                            f"[{sid}] {tbl_name} row {idx} unresolved team_id {tid_val!r} in team_abbrevs"
                        )
                        unresolved_teams += 1
            return len(recs)

        strength = season.get("strength") if isinstance(season.get("strength"), dict) else {}
        aggregation = (
            season.get("aggregation") if isinstance(season.get("aggregation"), dict) else {}
        )

        n_teams = _check_team_table(
            "strength.team_table", strength.get("team_table"), require_32=True
        )
        _check_team_table(
            "aggregation.team_table", aggregation.get("team_table"), require_32=False
        )
        n_players = _check_player_table(
            "strength.player_table", strength.get("player_table")
        )
        _check_player_table(
            "aggregation.player_table", aggregation.get("player_table")
        )

        goals = season.get("goals")
        if not isinstance(goals, list) or not goals:
            errors.append(f"[{sid}] goals list is missing or empty")
            n_goals = 0
        else:
            n_goals = len(goals)
            for g_idx, goal in enumerate(goals):
                if not isinstance(goal, dict):
                    errors.append(f"[{sid}] goals[{g_idx}] is not an object")
                    continue
                for key in ("shooting_team_abbrev", "home_team_abbrev", "away_team_abbrev"):
                    val = goal.get(key)
                    if _is_bad_team_abbrev(val):
                        errors.append(
                            f"[{sid}] goals[{g_idx}] invalid {key} {val!r}"
                        )
                        unresolved_teams += 1
                scorer_name = goal.get("scorer_name")
                if _is_bad_player_name(scorer_name):
                    errors.append(
                        f"[{sid}] goals[{g_idx}] invalid scorer_name {scorer_name!r}"
                    )
                    unresolved_players += 1
                frames = goal.get("frames", [])
                if not isinstance(frames, list):
                    errors.append(f"[{sid}] goals[{g_idx}].frames is not a list")
                    continue
                for f_idx, frame in enumerate(frames):
                    if not isinstance(frame, dict):
                        continue
                    for role in ("attackers", "defenders", "goalies"):
                        players = frame.get(role, [])
                        if not isinstance(players, list):
                            continue
                        for p_idx, player in enumerate(players):
                            if not isinstance(player, dict):
                                continue
                            pname = player.get("player_name")
                            if _is_bad_player_name(pname):
                                errors.append(
                                    f"[{sid}] goals[{g_idx}].frames[{f_idx}].{role}[{p_idx}] "
                                    f"invalid player_name {pname!r}"
                                )
                                unresolved_players += 1

        summary_rows.append(
            {
                "season": sid,
                "teams": n_teams,
                "players": n_players,
                "goals": n_goals,
                "unresolved_teams": unresolved_teams,
                "unresolved_players": unresolved_players,
                "html_size": size_label,
            }
        )

    if print_summary:
        _print_qa_summary_table(summary_rows)

    return errors


def _run_stage_cmd(stage_label: str, cmd: list[str]) -> float:
    print(f"\n=== [{stage_label}] {' '.join(cmd)} ===", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=REPO_ROOT, check=False)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Stage '{stage_label}' failed with exit code {proc.returncode}: {' '.join(cmd)}"
        )
    print(f"--- [{stage_label}] completed in {elapsed:.2f}s ---", flush=True)
    return elapsed


def _stage_and_publish_docs(
    explorer_html: Path,
    season_label: str,
    completed_games: int,
    *,
    no_push: bool,
) -> None:
    docs_dir = REPO_ROOT / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    docs_index = docs_dir / "index.html"
    docs_robots = docs_dir / "robots.txt"
    docs_nojekyll = docs_dir / ".nojekyll"

    t0 = time.perf_counter()
    shutil.copy2(explorer_html, docs_index)
    if not docs_robots.exists() or docs_robots.read_text(encoding="utf-8").strip() == "":
        docs_robots.write_text("User-agent: *\nDisallow: /\n", encoding="utf-8")
    if not docs_nojekyll.exists():
        docs_nojekyll.write_text("", encoding="utf-8")
    print(
        f"\n=== [Stage 7: Copy to docs/] staged {docs_index} in {time.perf_counter() - t0:.2f}s ===",
        flush=True,
    )

    if no_push:
        print("Skipping git commit and git push (--no-push).", flush=True)
        return

    tracked_files = ["docs/index.html", "docs/robots.txt", "docs/.nojekyll"]
    diff_proc = subprocess.run(
        ["git", "diff", "--quiet", "--", *tracked_files],
        cwd=REPO_ROOT,
        check=False,
    )
    untracked_proc = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard", "--", *tracked_files],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    has_changes = diff_proc.returncode != 0 or bool(untracked_proc.stdout.strip())
    if not has_changes:
        print("No changes in docs/index.html, docs/robots.txt, or docs/.nojekyll; skipping commit/push.", flush=True)
        return

    today_str = dt.date.today().isoformat()
    commit_msg = f"Refresh {season_label} dashboard ({completed_games} games, {today_str})"
    _run_stage_cmd("Git Add", ["git", "add", *tracked_files])
    _run_stage_cmd("Git Commit", ["git", "commit", "-m", commit_msg])
    _run_stage_cmd("Git Push", ["git", "push", "origin", "main"])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_season = default_current_season()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--season",
        default=default_season,
        help=f"NHL season id (default: {default_season})",
    )
    parser.add_argument(
        "--season-label",
        default=None,
        help="Season label in YYYY-YY format (default: derived from --season)",
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path("data/nhl-tracking-pipeline"),
        help="Local nhl-tracking-pipeline root (default: data/nhl-tracking-pipeline)",
    )
    parser.add_argument(
        "--season-specs-json",
        type=Path,
        default=Path("config/explorer_seasons.json"),
        help="Path to explorer season specs JSON (default: config/explorer_seasons.json)",
    )
    parser.add_argument(
        "--skip-scrape",
        action="store_true",
        help="Skip network scrape + shifts-html; still run offline rebuild/verify/publish",
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Rebuild analytics and explorer even if no new games were scraped",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only run strict QA + name-resolution checks on outputs/explorer/index.html",
    )
    parser.add_argument(
        "--no-push",
        action="store_true",
        help="Run full update + QA + copy to docs/index.html, but skip git commit and push",
    )
    parser.add_argument(
        "--max-games",
        type=int,
        default=None,
        help="Optional max games limit forwarded to sync_nhl_tracking.py",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.7,
        help="HTTP delay in seconds forwarded to sync_nhl_tracking.py (default: 0.7)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    explorer_html = REPO_ROOT / "outputs" / "explorer" / "index.html"

    if args.verify_only:
        t0 = time.perf_counter()
        errors = verify_explorer_html(explorer_html, print_summary=True)
        elapsed = time.perf_counter() - t0
        if errors:
            print(f"\nQA VERIFICATION FAILED ({len(errors)} error(s)) in {elapsed:.2f}s:", file=sys.stderr)
            for err in errors:
                print(f"  - {err}", file=sys.stderr)
            return 1
        print(f"\nQA VERIFICATION PASSED (0 errors) in {elapsed:.2f}s.")
        return 0

    season = str(args.season).strip()
    season_label = args.season_label or format_season_label(season)
    source_root = _resolve_repo_path(args.source_root)
    season_specs_json = _resolve_repo_path(args.season_specs_json)
    pbp_dir = source_root / "raw" / "pbp" / season

    season_dir = REPO_ROOT / "data" / "nhl" / f"season-{season}"
    review_dir = REPO_ROOT / "data" / "nhl" / f"review-{season}"
    agg_dir = REPO_ROOT / "outputs" / f"aggregation_{season}"
    allplay_dir = REPO_ROOT / "outputs" / f"allplay_context_{season}"
    oof_dir = REPO_ROOT / "outputs" / f"opportunity_oof_{season}"
    weighting_dir = REPO_ROOT / "outputs" / f"collider_weighting_{season}"
    strength_dir = REPO_ROOT / "outputs" / f"strength_{season}"

    py = sys.executable
    t_pipeline = time.perf_counter()

    # Stage 1: Incremental Sync
    before_games = count_completed_games(pbp_dir)
    if not args.skip_scrape:
        sync_cmd = [
            py,
            "scripts/sync_nhl_tracking.py",
            "--seasons",
            season,
            "--root",
            str(source_root),
            "--steps",
            "scrape",
            "shifts-html",
            "--delay",
            str(args.delay),
        ]
        if args.max_games is not None:
            sync_cmd.extend(["--max-games", str(args.max_games)])
        _run_stage_cmd("Stage 1: Incremental Sync", sync_cmd)

    after_games = count_completed_games(pbp_dir)
    new_games = after_games - before_games
    print(
        f"Completed games in {pbp_dir}: before={before_games}, after={after_games}, new={new_games}",
        flush=True,
    )

    if not args.skip_scrape and new_games == 0 and not args.force_rebuild and explorer_html.exists():
        print(f"Already up to date ({after_games} games).", flush=True)
        return 0

    # Stage 2: Offline Tracking Build & Upstream Validation
    _run_stage_cmd(
        "Stage 2a: Offline Tracking Build",
        [
            py,
            "scripts/sync_nhl_tracking.py",
            "--seasons",
            season,
            "--root",
            str(source_root),
            "--steps",
            "build",
            "stints",
            "tracking",
        ],
    )
    _run_stage_cmd(
        "Stage 2b: Upstream Tracking Validation",
        [
            py,
            "tools/nhl-tracking-pipeline/src/tracking_validation.py",
            "--root",
            str(source_root),
            "--seasons",
            season,
        ],
    )

    # Stage 3: Local Ingest
    _run_stage_cmd(
        "Stage 3: Local Ingest",
        [
            py,
            "scripts/ingest_local_season.py",
            "--source-root",
            str(source_root),
            "--season",
            season,
            "--work-dir",
            str(season_dir),
        ],
    )

    # Stage 4: Refresh 25-Goal Playback Review Cohort
    t_rev = time.perf_counter()
    print("\n=== [Stage 4: Refresh Review Cohort] ===", flush=True)
    rev_summary = build_review_cohort(season_dir, review_dir, max_goals=25)
    print(
        f"--- [Stage 4: Refresh Review Cohort] {json.dumps(rev_summary)} "
        f"in {time.perf_counter() - t_rev:.2f}s ---",
        flush=True,
    )

    # Stage 5: Full Season Analytics Pipeline
    _run_stage_cmd(
        "Stage 5a: Aggregation",
        [
            py,
            "scripts/run_aggregation.py",
            "--cohort-dir",
            str(season_dir),
            "--out-dir",
            str(agg_dir),
        ],
    )
    _run_stage_cmd(
        "Stage 5b: All-Play Context",
        [
            py,
            "scripts/build_allplay_context.py",
            "--cohort-dir",
            str(season_dir),
            "--out-dir",
            str(allplay_dir),
        ],
    )
    _run_stage_cmd(
        "Stage 5c: OOF ML Opportunity",
        [
            py,
            "scripts/score_season_ml_opportunity.py",
            "--cohort-dir",
            str(season_dir),
            "--pilot-dir",
            str(review_dir),
            "--out-dir",
            str(oof_dir),
        ],
    )
    _run_stage_cmd(
        "Stage 5d: Collider Weighting",
        [
            py,
            "scripts/investigate_collider_weighting.py",
            "--analysis-dir",
            str(season_dir / "analysis"),
            "--aggregation-dir",
            str(agg_dir),
            "--out-dir",
            str(weighting_dir),
        ],
    )
    _run_stage_cmd(
        "Stage 5e: Strength Ratings",
        [
            py,
            "scripts/build_strength_ratings.py",
            "--aggregation-dir",
            str(agg_dir),
            "--allplay-dir",
            str(allplay_dir),
            "--opportunity-dir",
            str(oof_dir),
            "--weighting-dir",
            str(weighting_dir),
            "--out-dir",
            str(strength_dir),
        ],
    )
    _run_stage_cmd(
        "Stage 5f: Build Goal Explorer",
        [
            py,
            "scripts/build_goal_explorer.py",
            "--season-specs-json",
            str(season_specs_json),
        ],
    )

    # Stage 6: Strict Pre-Publish QA & Name-Resolution Gate
    t_qa = time.perf_counter()
    print("\n=== [Stage 6: Pre-Publish QA Gate] ===", flush=True)
    qa_errors = verify_explorer_html(explorer_html, print_summary=True)
    if qa_errors:
        print(
            f"\nQA GATE FAILED ({len(qa_errors)} error(s)); aborting before touching docs/ or Git:",
            file=sys.stderr,
        )
        for err in qa_errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print(f"--- [Stage 6: Pre-Publish QA Gate] passed in {time.perf_counter() - t_qa:.2f}s ---", flush=True)

    # Stage 7: Stage & Push to GitHub Pages
    _stage_and_publish_docs(
        explorer_html,
        season_label,
        after_games,
        no_push=args.no_push,
    )

    print(
        f"\nPipeline completed successfully in {time.perf_counter() - t_pipeline:.2f}s.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
