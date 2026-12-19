from __future__ import annotations

import argparse
import asyncio
import gc
import json
import random
import sys
from argparse import Namespace
from collections.abc import Sequence
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from pokemon_battler.data.team_pool import ShuffledTeamPool, resolve_team_pool
from pokemon_battler.models.sequence_policy import has_sequence_policy
from pokemon_battler.models.team_preview import has_team_preview_head
from pokemon_battler.showdown.external_opponents import ExternalOpponentProcess
from pokemon_battler.showdown.live_eval import (
    DEFAULT_TEAM,
    PLAYER_USERNAME,
    _run_battles,
    _wilson_interval,
    load_policy_runtime,
    summarize_decision_trace,
)
from pokemon_battler.showdown.live_policy import DecisionTraceWriter
from pokemon_battler.showdown.poke_env_compat import install_safe_poke_env_shutdown
from pokemon_battler.showdown.showdown_server import LocalShowdownServer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare candidate and champion on the same held-out Foul Play suite."
    )
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--champion", type=Path, required=True)
    parser.add_argument("--team-file", type=Path, default=DEFAULT_TEAM)
    parser.add_argument("--player-team-file", type=Path, action="append", default=[])
    parser.add_argument("--player-team-dir", type=Path)
    parser.add_argument("--player-team-manifest", type=Path)
    parser.add_argument("--max-player-teams", type=int)
    parser.add_argument("--enemy-team-file", type=Path, action="append", default=[])
    parser.add_argument("--enemy-team-dir", type=Path)
    parser.add_argument("--enemy-team-manifest", type=Path)
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--showdown-dir", type=Path, default=Path("data/pokemon-showdown"))
    parser.add_argument("--opponents-dir", type=Path, default=Path("data/opponents"))
    parser.add_argument("--server-port", type=int, default=8000)
    parser.add_argument("--foul-play-search-time-ms", type=int, default=250)
    parser.add_argument("--foul-play-parallelism", type=int, default=1)
    parser.add_argument("--foul-play-search-threads", type=int, default=1)
    parser.add_argument("--concurrent-games", type=int, default=4)
    parser.add_argument("--promotion-margin", type=float, default=0.0)
    parser.add_argument("--minimum-delta-interval-lower", type=float, default=-0.05)
    parser.add_argument("--candidate-action-value-weight", type=float)
    parser.add_argument("--champion-action-value-weight", type=float)
    parser.add_argument("--candidate-structured-blend-weight", type=float)
    parser.add_argument("--champion-structured-blend-weight", type=float)
    parser.add_argument("--candidate-structured-only", action="store_true")
    parser.add_argument("--champion-structured-only", action="store_true")
    parser.add_argument(
        "--team-preview-policy",
        choices=("learned", "first", "random"),
        default="learned",
    )
    parser.add_argument(
        "--candidate-preview", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--champion-preview", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--no-bootstrap-server", action="store_true")
    parser.add_argument("--no-bootstrap-opponents", action="store_true")
    return parser


def _read_team_manifest(manifest_path: Path | None) -> list[Path]:
    if manifest_path is None:
        return []
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Team manifest does not exist: {manifest_path}")
    paths: list[Path] = []
    for raw_line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        candidate = Path(line)
        if not candidate.is_absolute() and not candidate.exists():
            relative = manifest_path.parent / candidate
            if relative.exists():
                candidate = relative
        paths.append(candidate)
    return paths


def _resolve_player_teams(args: argparse.Namespace) -> list[Path]:
    explicit_files = [Path(path) for path in (getattr(args, "player_team_file", None) or [])]
    manifest_files = _read_team_manifest(getattr(args, "player_team_manifest", None))
    player_dir = getattr(args, "player_team_dir", None)
    max_player_teams = getattr(args, "max_player_teams", None)
    if max_player_teams is not None and max_player_teams <= 0:
        raise ValueError("--max-player-teams must be positive")
    if explicit_files or manifest_files or player_dir is not None:
        teams = resolve_team_pool(
            [*explicit_files, *manifest_files],
            player_dir,
            minimum_teams=1,
        )
        if max_player_teams is not None:
            teams = teams[:max_player_teams]
        return teams
    return [Path(args.team_file)]


def _resolve_enemy_teams(args: argparse.Namespace) -> list[Path]:
    enemy_files = [
        *[Path(path) for path in (getattr(args, "enemy_team_file", None) or [])],
        *_read_team_manifest(getattr(args, "enemy_team_manifest", None)),
    ]
    return resolve_team_pool(enemy_files, getattr(args, "enemy_team_dir", None), minimum_teams=3)


def _schedule(team_files: list[Path], games: int, seed: int) -> list[Path]:
    pool = ShuffledTeamPool(team_files, seed=seed)
    schedule = []
    for _ in range(games):
        pool.yield_team()
        schedule.append(Path(pool.selections[-1]["team_file"]))
    return schedule


def _player_team_chunks(
    player_teams: Sequence[Path],
    enemy_schedule: Sequence[Path],
) -> list[tuple[Path, list[Path]]]:
    if not player_teams:
        raise ValueError("At least one player team is required")
    total_games = len(enemy_schedule)
    if total_games <= 0:
        raise ValueError("Enemy schedule cannot be empty")
    base, remainder = divmod(total_games, len(player_teams))
    chunks: list[tuple[Path, list[Path]]] = []
    offset = 0
    for index, player_team in enumerate(player_teams):
        count = base + (1 if index < remainder else 0)
        if count <= 0:
            continue
        chunks.append((Path(player_team), list(enemy_schedule[offset : offset + count])))
        offset += count
    return chunks


def _checkpoint_preview_enabled(checkpoint: Path, requested: bool) -> bool:
    """Use learned preview only when the requested checkpoint actually provides it."""
    return bool(
        requested
        and (has_team_preview_head(checkpoint) or has_sequence_policy(checkpoint))
    )


def _resolve_preview_settings(
    checkpoint: Path,
    *,
    requested_policy: str,
    allow_learned_preview: bool,
    structured_only: bool,
) -> tuple[bool, str]:
    if requested_policy not in {"learned", "first", "random"}:
        raise ValueError("team_preview_policy must be 'learned', 'first', or 'random'")
    if requested_policy == "random":
        return False, "random"
    if requested_policy == "first":
        return False, "first"
    if structured_only:
        return False, "first"
    enabled = _checkpoint_preview_enabled(checkpoint, allow_learned_preview)
    return enabled, ("learned" if enabled else "first")


def _release_policy_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _difference_interval(
    candidate: list[int], champion: list[int], *, seed: int, samples: int = 10000
) -> list[float]:
    if len(candidate) != len(champion) or not candidate:
        return [0.0, 0.0]
    rng = random.Random(seed)
    differences = []
    for _ in range(samples):
        indices = [rng.randrange(len(candidate)) for _ in candidate]
        differences.append(
            sum(candidate[index] - champion[index] for index in indices) / len(indices)
        )
    differences.sort()
    return [differences[int(samples * 0.025)], differences[int(samples * 0.975)]]


def _should_promote(
    delta: float,
    interval: Sequence[float],
    *,
    promotion_margin: float,
    minimum_interval_lower: float,
) -> bool:
    return delta > promotion_margin and interval[0] > minimum_interval_lower


def _arguments(
    checkpoint: Path,
    team_file: Path,
    games: int,
    port: int,
    *,
    action_value_weight: float | None = None,
    structured_blend_weight: float | None = None,
    structured_only: bool = False,
    load_preview_head: bool = True,
    team_preview_policy: str = "learned",
) -> Namespace:
    return Namespace(
        checkpoint=checkpoint,
        model=None,
        team_file=team_file,
        opponent_team_file=team_file,
        opponent="foul-play",
        games=games,
        battle_format="gen9ou",
        server_port=port,
        max_length=None,
        prompt_format=None,
        dtype=None,
        load_in_4bit=None,
        local_files_only=None,
        attn_implementation=None,
        action_value_weight=action_value_weight,
        structured_blend_weight=structured_blend_weight,
        structured_only=structured_only,
        load_preview_head=load_preview_head,
        team_preview_policy=team_preview_policy,
        fail_fast=True,
    )


def _merge_chunk_summaries(
    chunk_summaries: Sequence[dict[str, Any]],
    *,
    player_teams: Sequence[Path],
    trace_path: Path | None = None,
) -> dict[str, Any]:
    if not chunk_summaries:
        raise ValueError("Cannot merge an empty list of chunk summaries")
    first = dict(chunk_summaries[0])
    opponent_offsets: dict[str, int] = {}
    merged_battles: list[dict[str, Any]] = []
    for chunk in chunk_summaries:
        chunk_counts: dict[str, int] = {}
        for row in chunk.get("battles", []):
            opponent_key = str(row["opponent"]).lower()
            updated = dict(row)
            updated["opponent_game_index"] = opponent_offsets.get(opponent_key, 0) + int(
                row["opponent_game_index"]
            )
            merged_battles.append(updated)
            chunk_counts[opponent_key] = chunk_counts.get(opponent_key, 0) + 1
        for opponent_key, count in chunk_counts.items():
            opponent_offsets[opponent_key] = opponent_offsets.get(opponent_key, 0) + count

    requested_games = sum(int(chunk.get("requested_games", 0)) for chunk in chunk_summaries)
    finished_games = sum(int(chunk.get("finished_games", 0)) for chunk in chunk_summaries)
    wins = sum(int(chunk.get("wins", 0)) for chunk in chunk_summaries)
    losses = sum(int(chunk.get("losses", 0)) for chunk in chunk_summaries)
    ties = sum(int(chunk.get("ties", 0)) for chunk in chunk_summaries)
    decisions = sum(int(chunk.get("decisions", 0)) for chunk in chunk_summaries)
    fallbacks = sum(int(chunk.get("fallbacks", 0)) for chunk in chunk_summaries)

    decision_metrics = (
        summarize_decision_trace(trace_path) if trace_path is not None else None
    )
    latency_summary = first.get("inference_latency_seconds")
    if decision_metrics is not None and (
        decision_metrics["inference_latency_seconds"]["mean"] is not None
    ):
        latency_summary = decision_metrics["inference_latency_seconds"]
    elif len(chunk_summaries) > 1:
        weighted_mean_sum = 0.0
        weighted_count = 0
        max_latency: float | None = None
        for chunk in chunk_summaries:
            chunk_decisions = int(chunk.get("decisions", 0)) - int(chunk.get("fallbacks", 0))
            chunk_latency = chunk.get("inference_latency_seconds") or {}
            chunk_mean = chunk_latency.get("mean")
            chunk_max = chunk_latency.get("max")
            if isinstance(chunk_mean, (int, float)) and chunk_decisions > 0:
                weighted_mean_sum += float(chunk_mean) * chunk_decisions
                weighted_count += chunk_decisions
            if isinstance(chunk_max, (int, float)):
                max_latency = (
                    float(chunk_max)
                    if max_latency is None
                    else max(max_latency, float(chunk_max))
                )
        latency_summary = {
            "mean": weighted_mean_sum / weighted_count if weighted_count else None,
            "median": None,
            "p95": None,
            "max": max_latency,
        }

    merged = {
        **first,
        "team_file": str(player_teams[0]),
        "player_teams": [str(path) for path in player_teams],
        "requested_games": requested_games,
        "finished_games": finished_games,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "win_rate": wins / finished_games if finished_games else None,
        "win_rate_wilson_95": _wilson_interval(wins, finished_games),
        "decisions": decisions,
        "fallbacks": fallbacks,
        "fallback_rate": fallbacks / decisions if decisions else 0.0,
        "inference_latency_seconds": latency_summary,
        "concurrent_games": max(
            int(chunk.get("concurrent_games", 1)) for chunk in chunk_summaries
        ),
        "battles": merged_battles,
    }
    if decision_metrics is not None:
        merged["decision_metrics"] = decision_metrics
    return merged


def _run_policy(
    args: argparse.Namespace,
    checkpoint: Path,
    schedule: list[Path],
    output_dir: Path,
    *,
    player_teams: Sequence[Path] | None = None,
    action_value_weight: float | None = None,
    structured_blend_weight: float | None = None,
    structured_only: bool = False,
    load_preview_head: bool = True,
    team_preview_policy: str = "learned",
) -> dict[str, Any]:
    output_dir.mkdir(parents=True)
    resolved_player_teams = (
        [Path(path) for path in player_teams]
        if player_teams is not None
        else [Path(args.team_file)]
    )
    chunks = _player_team_chunks(resolved_player_teams, schedule)
    runtime_args = _arguments(
        checkpoint,
        chunks[0][0],
        len(schedule),
        args.server_port,
        action_value_weight=action_value_weight,
        structured_blend_weight=structured_blend_weight,
        structured_only=structured_only,
        load_preview_head=load_preview_head,
        team_preview_policy=team_preview_policy,
    )
    runtime = load_policy_runtime(runtime_args)
    trace_path = output_dir / "decisions.jsonl"
    trace_writer = DecisionTraceWriter(trace_path)
    chunk_summaries: list[dict[str, Any]] = []
    for chunk_index, (player_team, chunk_schedule) in enumerate(chunks):
        workers = min(args.concurrent_games, len(chunk_schedule))
        worker_schedules = [chunk_schedule[worker::workers] for worker in range(workers)]
        worker_root = output_dir if len(chunks) == 1 else output_dir / f"team-{chunk_index:02d}"
        worker_root.mkdir(parents=True, exist_ok=True)
        managers = []
        for worker, worker_schedule in enumerate(worker_schedules):
            worker_output = worker_root / f"worker-{worker:02d}"
            worker_output.mkdir()
            manager = ExternalOpponentProcess(
                "foul-play",
                opponents_dir=args.opponents_dir,
                output_dir=worker_output,
                team_file=worker_schedule[0],
                battle_format="gen9ou",
                games=len(worker_schedule),
                server_port=args.server_port,
                bootstrap=not args.no_bootstrap_opponents,
                challenger=PLAYER_USERNAME,
                foul_play_search_time_ms=args.foul_play_search_time_ms,
                foul_play_parallelism=args.foul_play_parallelism,
                foul_play_search_threads=args.foul_play_search_threads,
                foul_play_team_files=worker_schedule,
                capture_teacher_trace=False,
                username=f"PBFoulEvalW{worker:02d}",
            )
            manager.prepare()
            managers.append(manager)
        with ExitStack() as stack:
            for manager in managers:
                stack.enter_context(manager)
            chunk_summary = asyncio.run(
                _run_battles(
                    _arguments(
                        checkpoint,
                        player_team,
                        len(chunk_schedule),
                        args.server_port,
                        action_value_weight=action_value_weight,
                        structured_blend_weight=structured_blend_weight,
                        structured_only=structured_only,
                        load_preview_head=load_preview_head,
                        team_preview_policy=team_preview_policy,
                    ),
                    output_dir,
                    external_opponent=managers,
                    runtime=runtime,
                    trace_writer=trace_writer,
                )
            )
        chunk_summaries.append(chunk_summary)
        if len(chunks) > 1:
            print(
                f"[policy-suite] {output_dir.name} team {chunk_index + 1}/{len(chunks)} "
                f"({player_team.name}): {chunk_summary['wins']}/{chunk_summary['finished_games']} wins, "
                f"fallbacks={chunk_summary['fallbacks']}",
                file=sys.stderr,
                flush=True,
            )
    return _merge_chunk_summaries(
        chunk_summaries,
        player_teams=[team for team, _ in chunks],
        trace_path=trace_path,
    )


def _indexed_results(summary: dict[str, Any]) -> dict[tuple[Any, ...], int]:
    battles = summary["battles"]
    player_teams = {
        str(row["scheduled_player_team_file"])
        for row in battles
        if row.get("scheduled_player_team_file") is not None
    }
    include_player_team = len(player_teams) > 1
    indexed: dict[tuple[Any, ...], int] = {}
    for row in battles:
        if include_player_team:
            key: tuple[Any, ...] = (
                str(row["opponent"]).lower(),
                int(row["opponent_game_index"]),
                str(row["scheduled_player_team_file"]),
                str(row["scheduled_enemy_team_file"]),
            )
        else:
            key = (
                str(row["opponent"]).lower(),
                int(row["opponent_game_index"]),
                str(row["scheduled_enemy_team_file"]),
            )
        if key in indexed:
            raise RuntimeError(f"Duplicate battle alignment key detected: {key!r}")
        indexed[key] = int(bool(row["won"]))
    return indexed


def _per_player_team_breakdown(
    candidate_index: dict[tuple[Any, ...], int],
    champion_index: dict[tuple[Any, ...], int],
    *,
    player_teams: Sequence[Path],
) -> list[dict[str, Any]]:
    keys = sorted(candidate_index)
    if not keys:
        return []
    grouped: dict[str, list[tuple[int, int]]] = {}
    multi_team_keys = len(keys[0]) == 4
    fallback_team = str(player_teams[0]) if player_teams else "default"
    for key in keys:
        team_label = str(key[2]) if multi_team_keys else fallback_team
        grouped.setdefault(team_label, []).append(
            (candidate_index[key], champion_index[key])
        )
    ordered_teams: list[str] = []
    for path in player_teams:
        label = str(path)
        if label in grouped and label not in ordered_teams:
            ordered_teams.append(label)
    for label in sorted(grouped):
        if label not in ordered_teams:
            ordered_teams.append(label)

    rows: list[dict[str, Any]] = []
    for team_label in ordered_teams:
        pairs = grouped[team_label]
        games = len(pairs)
        candidate_wins = sum(left for left, _ in pairs)
        champion_wins = sum(right for _, right in pairs)
        candidate_rate = candidate_wins / games if games else 0.0
        champion_rate = champion_wins / games if games else 0.0
        rows.append(
            {
                "player_team_file": team_label,
                "player_team_name": Path(team_label).name,
                "games": games,
                "candidate_wins": candidate_wins,
                "champion_wins": champion_wins,
                "candidate_win_rate": candidate_rate,
                "champion_win_rate": champion_rate,
                "win_rate_delta": candidate_rate - champion_rate,
                "candidate_only_wins": sum(
                    left == 1 and right == 0 for left, right in pairs
                ),
                "champion_only_wins": sum(
                    left == 0 and right == 1 for left, right in pairs
                ),
            }
        )
    return rows


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    if args.games <= 0 or args.concurrent_games <= 0:
        raise ValueError("--games and --concurrent-games must be positive")
    enemy_teams = _resolve_enemy_teams(args)
    player_teams = _resolve_player_teams(args)
    schedule = _schedule(enemy_teams, args.games, args.seed)
    chunks = _player_team_chunks(player_teams, schedule)
    active_player_teams = [team for team, _ in chunks]
    args.output_dir.mkdir(parents=True)
    candidate_action_value_weight = getattr(args, "candidate_action_value_weight", None)
    champion_action_value_weight = getattr(args, "champion_action_value_weight", None)
    candidate_structured_blend_weight = getattr(
        args, "candidate_structured_blend_weight", None
    )
    champion_structured_blend_weight = getattr(
        args, "champion_structured_blend_weight", None
    )
    candidate_structured_only = bool(getattr(args, "candidate_structured_only", False))
    champion_structured_only = bool(getattr(args, "champion_structured_only", False))
    requested_preview_policy = str(getattr(args, "team_preview_policy", "learned"))
    candidate_preview, candidate_preview_policy = _resolve_preview_settings(
        args.candidate,
        requested_policy=requested_preview_policy,
        allow_learned_preview=getattr(args, "candidate_preview", True),
        structured_only=candidate_structured_only,
    )
    champion_preview, champion_preview_policy = _resolve_preview_settings(
        args.champion,
        requested_policy=requested_preview_policy,
        allow_learned_preview=getattr(args, "champion_preview", True),
        structured_only=champion_structured_only,
    )
    with LocalShowdownServer(
        args.showdown_dir,
        port=args.server_port,
        bootstrap=not args.no_bootstrap_server,
        log_path=args.output_dir / "showdown.log",
    ):
        candidate = _run_policy(
            args,
            args.candidate,
            schedule,
            args.output_dir / "candidate",
            player_teams=active_player_teams,
            action_value_weight=candidate_action_value_weight,
            structured_blend_weight=candidate_structured_blend_weight,
            structured_only=candidate_structured_only,
            load_preview_head=candidate_preview,
            team_preview_policy=candidate_preview_policy,
        )
        _release_policy_memory()
        champion = _run_policy(
            args,
            args.champion,
            schedule,
            args.output_dir / "champion",
            player_teams=active_player_teams,
            action_value_weight=champion_action_value_weight,
            structured_blend_weight=champion_structured_blend_weight,
            structured_only=champion_structured_only,
            load_preview_head=champion_preview,
            team_preview_policy=champion_preview_policy,
        )
        _release_policy_memory()
    candidate_index = _indexed_results(candidate)
    champion_index = _indexed_results(champion)
    if candidate_index.keys() != champion_index.keys():
        raise RuntimeError("Candidate and champion held-out schedules did not align")
    keys = sorted(candidate_index)
    candidate_results = [candidate_index[key] for key in keys]
    champion_results = [champion_index[key] for key in keys]
    candidate_rate = sum(candidate_results) / max(len(candidate_results), 1)
    champion_rate = sum(champion_results) / max(len(champion_results), 1)
    delta = candidate_rate - champion_rate
    interval = _difference_interval(candidate_results, champion_results, seed=args.seed)
    minimum_interval_lower = float(
        getattr(args, "minimum_delta_interval_lower", -0.05)
    )
    promoted = _should_promote(
        delta,
        interval,
        promotion_margin=args.promotion_margin,
        minimum_interval_lower=minimum_interval_lower,
    )
    per_player_team = _per_player_team_breakdown(
        candidate_index,
        champion_index,
        player_teams=active_player_teams,
    )
    report = {
        "schema": "heldout-foul-play-promotion-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "player_teams": [str(path) for path in active_player_teams],
        "enemy_teams": [str(path) for path in enemy_teams],
        "schedule": [str(path) for path in schedule],
        "paired_games": len(keys),
        "candidate_win_rate": candidate_rate,
        "champion_win_rate": champion_rate,
        "candidate_only_wins": sum(
            left == 1 and right == 0
            for left, right in zip(candidate_results, champion_results, strict=True)
        ),
        "champion_only_wins": sum(
            left == 0 and right == 1
            for left, right in zip(candidate_results, champion_results, strict=True)
        ),
        "candidate": candidate,
        "champion": champion,
        "per_player_team": per_player_team,
        "win_rate_delta": delta,
        "paired_bootstrap_delta_95": interval,
        "promotion_margin": args.promotion_margin,
        "minimum_delta_interval_lower": minimum_interval_lower,
        "concurrent_games": min(args.concurrent_games, args.games),
        "candidate_inference": {
            "action_value_weight": candidate_action_value_weight,
            "structured_blend_weight": candidate_structured_blend_weight,
            "structured_only": candidate_structured_only,
            "preview": candidate_preview,
            "team_preview_policy": candidate_preview_policy,
        },
        "champion_inference": {
            "action_value_weight": champion_action_value_weight,
            "structured_blend_weight": champion_structured_blend_weight,
            "structured_only": champion_structured_only,
            "preview": champion_preview,
            "team_preview_policy": champion_preview_policy,
        },
        "promoted": promoted,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main(argv: Sequence[str] | None = None) -> None:
    install_safe_poke_env_shutdown()
    run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
