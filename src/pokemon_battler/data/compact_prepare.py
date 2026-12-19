from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import time
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from pokemon_battler.data.compact_cache import (
    COMPACT_CACHE_SCHEMA,
    COMPACT_SHARD_SUFFIX,
    compact_schema_fingerprint,
    concatenate_compact_chunks,
    pack_trajectory_rows,
    write_compact_shard,
)
from pokemon_battler.data.parallel_trajectory_prepare import (
    ACTION_CONTRACT,
    EncodedTrajectorySource,
    WorkerSettings,
    _decode_trajectory,
    _path_signature,
    _serializable_split,
    iter_encoded_trajectory_sources,
)
from pokemon_battler.data.prepare import (
    ReplayMetadata,
    SplitConfig,
    _format_matches,
    choose_split,
    parse_replay_metadata,
)
from pokemon_battler.data.trajectory_prepare import (
    DEFAULT_REWARD_GAMMA,
    TRAJECTORY_SCHEMA_VERSION,
    _trajectory_is_selected,
    trajectory_rows,
)


@dataclass(frozen=True)
class CompactPreparedResult:
    sequence: int
    split: str | None
    battle_id: str | None
    chunk: dict[str, np.ndarray] | None
    rows: int
    counters: dict[str, int]


def _prepare_compact_one(
    sequence: int,
    source: EncodedTrajectorySource,
    settings: WorkerSettings,
) -> CompactPreparedResult:
    counters: Counter[str] = Counter(trajectories_seen=1)
    try:
        trajectory = _decode_trajectory(source)
    except (UnicodeDecodeError, json.JSONDecodeError, RuntimeError, TypeError, ValueError):
        counters["decode_errors"] += 1
        return CompactPreparedResult(sequence, None, None, None, 0, dict(counters))
    metadata: ReplayMetadata = parse_replay_metadata(source.name)
    if settings.require_outcome and metadata.outcome not in {"WIN", "LOSS"}:
        counters["missing_outcome_filtered"] += 1
        return CompactPreparedResult(sequence, None, metadata.battle_id, None, 0, dict(counters))
    if settings.min_rating is not None and metadata.rating < settings.min_rating:
        counters["rating_filtered"] += 1
        return CompactPreparedResult(sequence, None, metadata.battle_id, None, 0, dict(counters))
    if settings.outcome == "wins" and metadata.outcome != "WIN":
        counters["outcome_filtered"] += 1
        return CompactPreparedResult(sequence, None, metadata.battle_id, None, 0, dict(counters))
    if settings.outcome == "losses" and metadata.outcome != "LOSS":
        counters["outcome_filtered"] += 1
        return CompactPreparedResult(sequence, None, metadata.battle_id, None, 0, dict(counters))
    if not _format_matches(trajectory, settings.battle_format):
        counters["format_filtered"] += 1
        return CompactPreparedResult(sequence, None, metadata.battle_id, None, 0, dict(counters))
    if not _trajectory_is_selected(
        metadata.battle_id,
        seed=settings.split_config.seed,
        sample_rate=settings.trajectory_sample_rate,
        sample_offset=settings.trajectory_sample_offset,
    ):
        counters["trajectories_sampled_out"] += 1
        return CompactPreparedResult(sequence, None, metadata.battle_id, None, 0, dict(counters))
    try:
        split = choose_split(metadata.battle_id, metadata.battle_date, settings.split_config)
    except ValueError:
        counters["missing_split_date"] += 1
        return CompactPreparedResult(sequence, None, metadata.battle_id, None, 0, dict(counters))
    rows = trajectory_rows(
        source.name,
        trajectory,
        metadata,
        split,
        counters,
        reward_gamma=settings.reward_gamma,
    )
    if not rows:
        return CompactPreparedResult(sequence, split, metadata.battle_id, None, 0, dict(counters))
    chunk = pack_trajectory_rows(
        rows,
        raw_states=trajectory.get("states"),
        verify_invariance=True,
    )
    counters["trajectories_written"] += 1
    return CompactPreparedResult(
        sequence=sequence,
        split=split,
        battle_id=metadata.battle_id,
        chunk=chunk,
        rows=len(rows),
        counters=dict(counters),
    )


def _configuration(
    inputs: Sequence[Path],
    settings: WorkerSettings,
    shard_trajectories: int,
    compression_level: int,
    maximum_unmapped_fraction: float | None,
) -> dict[str, Any]:
    return {
        "inputs": [_path_signature(path) for path in inputs],
        "split_config": _serializable_split(settings.split_config),
        "battle_format": settings.battle_format,
        "min_rating": settings.min_rating,
        "outcome": settings.outcome,
        "trajectory_sample_rate": settings.trajectory_sample_rate,
        "trajectory_sample_offset": settings.trajectory_sample_offset,
        "reward_gamma": settings.reward_gamma,
        "require_outcome": settings.require_outcome,
        "shard_trajectories": shard_trajectories,
        "compression_level": compression_level,
        "maximum_unmapped_fraction": maximum_unmapped_fraction,
        "action_contract": ACTION_CONTRACT,
        "schema_fingerprint": compact_schema_fingerprint(),
    }


def _configuration_sha256(configuration: dict[str, Any]) -> str:
    encoded = json.dumps(configuration, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _commit_compact_shard(
    output_dir: Path,
    shard_index: int,
    results: Sequence[CompactPreparedResult],
    *,
    reward_gamma: float,
    compression_level: int,
) -> dict[str, Any]:
    split_chunks: dict[str, list[dict[str, np.ndarray]]] = {
        name: [] for name in ("train", "validation", "test")
    }
    counters: Counter[str] = Counter()
    battle_counts: Counter[str] = Counter()
    row_counts: Counter[str] = Counter()
    for result in results:
        counters.update(result.counters)
        if result.split is not None and result.chunk is not None and result.rows:
            split_chunks[result.split].append(result.chunk)
            row_counts[result.split] += result.rows
            battle_counts[result.split] += 1

    files: dict[str, str] = {}
    storage_per_split: dict[str, dict[str, Any]] = {}
    compressed_bytes = 0
    uncompressed_compact_bytes = 0
    interaction_v1_equivalent_bytes = 0

    for split, chunks in split_chunks.items():
        if not chunks:
            continue
        combined = concatenate_compact_chunks(chunks)
        split_dir = output_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        destination = split_dir / f"part-{shard_index:06d}{COMPACT_SHARD_SUFFIX}"
        shard_report = write_compact_shard(
            destination,
            combined,
            reward_gamma=reward_gamma,
            compression_level=compression_level,
            metadata={"split": split, "shard": shard_index},
        )
        split_compressed = int(shard_report["compressed_bytes"])
        split_raw = int(shard_report["raw_bytes"])
        split_v1 = int(shard_report["interaction_v1_equivalent_bytes"])
        split_rows = int(shard_report["rows"])
        split_trajectories = int(shard_report["trajectories"])

        compressed_bytes += split_compressed
        uncompressed_compact_bytes += split_raw
        interaction_v1_equivalent_bytes += split_v1
        files[split] = str(destination.relative_to(output_dir))
        storage_per_split[split] = {
            "rows": split_rows,
            "trajectories": split_trajectories,
            "compressed_bytes": split_compressed,
            "uncompressed_compact_bytes": split_raw,
            "interaction_v1_equivalent_bytes": split_v1,
        }

    return {
        "shard": shard_index,
        "source_start": results[0].sequence,
        "source_end": results[-1].sequence + 1,
        "source_items": len(results),
        "output_bytes": compressed_bytes,
        "compressed_bytes": compressed_bytes,
        "uncompressed_compact_bytes": uncompressed_compact_bytes,
        "interaction_v1_equivalent_bytes": interaction_v1_equivalent_bytes,
        "files": files,
        "rows": dict(row_counts),
        "trajectories": dict(battle_counts),
        "storage_per_split": storage_per_split,
        "counters": dict(counters),
    }


def _aggregate_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    counters: Counter[str] = Counter()
    rows: Counter[str] = Counter()
    trajectories: Counter[str] = Counter()
    split_compressed: Counter[str] = Counter()
    split_uncompressed: Counter[str] = Counter()
    split_v1: Counter[str] = Counter()
    compressed_bytes = 0
    uncompressed_compact_bytes = 0
    interaction_v1_equivalent_bytes = 0

    for shard in manifest["shards"]:
        counters.update(shard["counters"])
        rows.update(shard["rows"])
        trajectories.update(shard["trajectories"])
        compressed_bytes += int(shard.get("compressed_bytes", 0))
        uncompressed_compact_bytes += int(shard.get("uncompressed_compact_bytes", 0))
        interaction_v1_equivalent_bytes += int(shard.get("interaction_v1_equivalent_bytes", 0))
        for split, stats in (shard.get("storage_per_split") or {}).items():
            split_compressed[split] += int(stats.get("compressed_bytes", 0))
            split_uncompressed[split] += int(stats.get("uncompressed_compact_bytes", 0))
            split_v1[split] += int(stats.get("interaction_v1_equivalent_bytes", 0))

    total_rows = sum(rows.values())
    total_trajectories = sum(trajectories.values())
    checked_actions = counters["transitions_written"] + counters["actions_not_recoverably_legal"]

    storage_per_split: dict[str, dict[str, Any]] = {}
    for split in ("train", "validation", "test"):
        split_rows = int(rows.get(split, 0))
        s_comp = int(split_compressed.get(split, 0))
        s_raw = int(split_uncompressed.get(split, 0))
        s_v1 = int(split_v1.get(split, 0))
        storage_per_split[split] = {
            "rows": split_rows,
            "trajectories": int(trajectories.get(split, 0)),
            "compressed_bytes": s_comp,
            "uncompressed_compact_bytes": s_raw,
            "interaction_v1_equivalent_bytes": s_v1,
            "bytes_per_row": (s_comp / split_rows) if split_rows else 0.0,
            "compression_vs_interaction_v1": (s_v1 / s_comp) if s_comp else 0.0,
        }

    manifest["summary"] = {
        "source_items": sum(int(shard["source_items"]) for shard in manifest["shards"]),
        "total_rows": total_rows,
        "total_trajectories": total_trajectories,
        "output_bytes": compressed_bytes,
        "output_gib": round(compressed_bytes / 1024**3, 4),
        "compressed_bytes": compressed_bytes,
        "uncompressed_compact_bytes": uncompressed_compact_bytes,
        "interaction_v1_equivalent_bytes": interaction_v1_equivalent_bytes,
        "bytes_per_row": (compressed_bytes / total_rows) if total_rows else 0.0,
        "uncompressed_bytes_per_row": (
            (uncompressed_compact_bytes / total_rows) if total_rows else 0.0
        ),
        "compression_vs_interaction_v1": (
            (interaction_v1_equivalent_bytes / compressed_bytes) if compressed_bytes else 0.0
        ),
        "lz4_compression_ratio": (
            (uncompressed_compact_bytes / compressed_bytes) if compressed_bytes else 0.0
        ),
        "transitions_per_split": dict(rows),
        "trajectories_per_split": dict(trajectories),
        "storage_per_split": storage_per_split,
        "counters": dict(counters),
        "action_parity": {
            "checked_actions": checked_actions,
            "unmapped_actions": counters["actions_not_recoverably_legal"],
            "unmapped_fraction": (
                counters["actions_not_recoverably_legal"] / max(checked_actions, 1)
            ),
            "contract": ACTION_CONTRACT,
        },
    }
    return manifest


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(
        json.dumps(_aggregate_manifest(manifest), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(partial, path)


def prepare_compact_dataset(
    inputs: Sequence[Path],
    output_dir: Path,
    *,
    split_config: SplitConfig,
    battle_format: str | None = "gen9ou",
    min_rating: int | None = None,
    outcome: str = "both",
    trajectory_sample_rate: float = 1.0,
    trajectory_sample_offset: float = 0.0,
    reward_gamma: float = DEFAULT_REWARD_GAMMA,
    workers: int = 4,
    shard_trajectories: int = 1_000,
    compression_level: int = 3,
    progress_every: int = 2_000,
    resume: bool = True,
    require_outcome: bool = False,
    maximum_unmapped_fraction: float | None = 0.001,
    maximum_output_bytes: int | None = None,
) -> dict[str, Any]:
    """Stream raw replays directly into compact LZ4 binary shards with zero JSONL output."""
    if workers <= 0 or shard_trajectories <= 0:
        raise ValueError("workers and shard_trajectories must be positive")
    if not 0 < trajectory_sample_rate <= 1:
        raise ValueError("trajectory_sample_rate must be in (0, 1]")
    if trajectory_sample_offset < 0 or trajectory_sample_offset + trajectory_sample_rate > 1:
        raise ValueError(
            "trajectory_sample_offset must be non-negative and offset + rate at most one"
        )
    if not 0 < reward_gamma <= 1:
        raise ValueError("reward_gamma must be in (0, 1]")
    if outcome not in {"both", "wins", "losses"}:
        raise ValueError("outcome must be both, wins, or losses")
    if maximum_unmapped_fraction is not None and not 0 <= maximum_unmapped_fraction <= 1:
        raise ValueError("maximum_unmapped_fraction must be between zero and one")
    if maximum_output_bytes is not None and maximum_output_bytes <= 0:
        raise ValueError("maximum_output_bytes must be positive")

    settings = WorkerSettings(
        split_config=split_config,
        battle_format=battle_format,
        min_rating=min_rating,
        outcome=outcome,
        trajectory_sample_rate=trajectory_sample_rate,
        trajectory_sample_offset=trajectory_sample_offset,
        reward_gamma=reward_gamma,
        require_outcome=require_outcome,
    )
    configuration = _configuration(
        inputs,
        settings,
        shard_trajectories,
        compression_level,
        maximum_unmapped_fraction,
    )
    configuration_hash = _configuration_sha256(configuration)
    schema_fingerprint = compact_schema_fingerprint()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    if manifest_path.is_file():
        if not resume:
            raise FileExistsError(manifest_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema") != COMPACT_CACHE_SCHEMA:
            raise ValueError(
                f"Existing manifest schema {manifest.get('schema')!r} != {COMPACT_CACHE_SCHEMA!r}"
            )
        if manifest.get("schema_fingerprint") != schema_fingerprint:
            raise ValueError("Existing compact shards were built with a different schema version")
        if manifest.get("configuration_sha256") != configuration_hash:
            raise ValueError(
                "Existing compact shards were built with different inputs or settings"
            )
        if manifest.get("status") == "complete":
            return manifest
        manifest["maximum_output_bytes"] = maximum_output_bytes
        manifest["workers"] = workers
    else:
        if any(output_dir.iterdir()):
            raise FileExistsError(
                f"Output directory is non-empty but has no resumable manifest: {output_dir}"
            )
        manifest = {
            "schema": COMPACT_CACHE_SCHEMA,
            "schema_version": TRAJECTORY_SCHEMA_VERSION,
            "schema_fingerprint": schema_fingerprint,
            "configuration": configuration,
            "configuration_sha256": configuration_hash,
            "status": "running",
            "workers": workers,
            "maximum_output_bytes": maximum_output_bytes,
            "shards": [],
        }
        _write_manifest(manifest_path, manifest)

    completed_sources = sum(int(shard["source_items"]) for shard in manifest["shards"])
    next_shard = len(manifest["shards"])
    started = time.monotonic()
    ready: dict[int, CompactPreparedResult] = {}
    pending: dict[Future[CompactPreparedResult], int] = {}
    shard_results: list[CompactPreparedResult] = []
    next_sequence = completed_sources

    def enforce_output_limit() -> None:
        if maximum_output_bytes is None:
            return
        compressed = sum(int(shard.get("compressed_bytes", 0)) for shard in manifest["shards"])
        if compressed > maximum_output_bytes:
            raise RuntimeError(
                "Compact dataset exceeded its storage limit: "
                f"{compressed / 1024**3:.3f} GiB written, maximum is "
                f"{maximum_output_bytes / 1024**3:.3f} GiB. Reduce "
                "--trajectory-sample-rate or increase --maximum-output-gib."
            )

    def accept_ready() -> None:
        nonlocal next_sequence, next_shard, shard_results
        while next_sequence in ready:
            shard_results.append(ready.pop(next_sequence))
            next_sequence += 1
            if len(shard_results) == shard_trajectories:
                shard = _commit_compact_shard(
                    output_dir,
                    next_shard,
                    shard_results,
                    reward_gamma=reward_gamma,
                    compression_level=compression_level,
                )
                manifest["shards"].append(shard)
                manifest["status"] = "running"
                manifest["elapsed_seconds"] = round(time.monotonic() - started, 1)
                _write_manifest(manifest_path, manifest)
                enforce_output_limit()
                next_shard += 1
                shard_results = []
                print(
                    json.dumps(
                        {
                            "phase": "compact-prepare",
                            "source_items": next_sequence,
                            "shards": next_shard,
                            "workers": workers,
                            "rows": manifest["summary"]["transitions_per_split"],
                            "compressed_bytes": manifest["summary"]["compressed_bytes"],
                            "bytes_per_row": round(manifest["summary"]["bytes_per_row"], 1),
                            "compression_vs_interaction_v1": round(
                                manifest["summary"]["compression_vs_interaction_v1"], 2
                            ),
                            "elapsed_seconds": round(time.monotonic() - started, 1),
                        }
                    ),
                    flush=True,
                )

    def collect_completed(*, block: bool) -> None:
        if not pending:
            return
        if block:
            completed_futures, _ = wait(pending, return_when=FIRST_COMPLETED)
        else:
            completed_futures = {future for future in pending if future.done()}
        for completed in completed_futures:
            pending.pop(completed)
            result = completed.result()
            ready[result.sequence] = result
        accept_ready()

    try:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
        ) as executor:
            for sequence, source in enumerate(
                iter_encoded_trajectory_sources(inputs, settings=settings)
            ):
                if sequence < completed_sources:
                    continue
                if source.filtered_counters is not None:
                    ready[sequence] = CompactPreparedResult(
                        sequence=sequence,
                        split=None,
                        battle_id=source.filtered_battle_id,
                        chunk=None,
                        rows=0,
                        counters=source.filtered_counters,
                    )
                    accept_ready()
                    if len(ready) >= workers * 2:
                        collect_completed(block=True)
                    continue
                future = executor.submit(_prepare_compact_one, sequence, source, settings)
                pending[future] = sequence
                if len(pending) < workers * 2:
                    collect_completed(block=False)
                    continue
                collect_completed(block=True)
                if progress_every and next_sequence % progress_every == 0:
                    print(
                        json.dumps(
                            {
                                "phase": "compact-prepare-progress",
                                "source_items": next_sequence,
                                "in_flight": len(pending),
                            }
                        ),
                        flush=True,
                    )
            for completed in list(pending):
                pending.pop(completed)
                result = completed.result()
                ready[result.sequence] = result
            accept_ready()
        if ready:
            raise AssertionError("Compact preparation did not drain results in order")
        if shard_results:
            shard = _commit_compact_shard(
                output_dir,
                next_shard,
                shard_results,
                reward_gamma=reward_gamma,
                compression_level=compression_level,
            )
            manifest["shards"].append(shard)
            shard_results = []
            _write_manifest(manifest_path, manifest)
            enforce_output_limit()
        _aggregate_manifest(manifest)
        unmapped_fraction = float(manifest["summary"]["action_parity"]["unmapped_fraction"])
        if maximum_unmapped_fraction is not None and unmapped_fraction > maximum_unmapped_fraction:
            raise ValueError(
                "Metamon action parity failed: "
                f"{unmapped_fraction:.4%} of checked actions were unmapped; "
                f"maximum is {maximum_unmapped_fraction:.4%}"
            )
        manifest["status"] = "complete"
        manifest["workers"] = workers
        manifest["elapsed_seconds"] = round(time.monotonic() - started, 1)
        manifest.pop("error", None)
        _write_manifest(manifest_path, manifest)
        print(json.dumps(manifest["summary"], indent=2, sort_keys=True))
        return manifest
    except BaseException as exc:
        manifest["status"] = "interrupted"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        manifest["elapsed_seconds"] = round(time.monotonic() - started, 1)
        _write_manifest(manifest_path, manifest)
        raise


def _iso_date(value: str) -> date:
    return date.fromisoformat(value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Stream raw Metamon trajectories directly into LZ4-compressed "
            "compact-trajectory-v1 binary shards without intermediate JSONL files."
        )
    )
    parser.add_argument("--input", dest="inputs", action="append", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--format", dest="battle_format", default="gen9ou")
    parser.add_argument("--min-rating", type=int)
    parser.add_argument("--outcome", choices=("both", "wins", "losses"), default="both")
    parser.add_argument("--trajectory-sample-rate", type=float, default=1.0)
    parser.add_argument("--trajectory-sample-offset", type=float, default=0.0)
    parser.add_argument("--reward-gamma", type=float, default=DEFAULT_REWARD_GAMMA)
    parser.add_argument("--split-mode", choices=("hash", "chronological"), default="hash")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-fraction", type=float, default=0.9)
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--validation-start", type=_iso_date)
    parser.add_argument("--test-start", type=_iso_date)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--shard-trajectories", type=int, default=1_000)
    parser.add_argument("--compression-level", type=int, default=3)
    parser.add_argument("--progress-every", type=int, default=2_000)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--require-outcome", action="store_true")
    parser.add_argument("--maximum-unmapped-fraction", type=float, default=0.001)
    parser.add_argument("--maximum-output-gib", type=float)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    prepare_compact_dataset(
        args.inputs,
        args.output_dir,
        split_config=SplitConfig(
            mode=args.split_mode,
            seed=args.seed,
            train_fraction=args.train_fraction,
            validation_fraction=args.validation_fraction,
            validation_start=args.validation_start,
            test_start=args.test_start,
        ),
        battle_format=args.battle_format,
        min_rating=args.min_rating,
        outcome=args.outcome,
        trajectory_sample_rate=args.trajectory_sample_rate,
        trajectory_sample_offset=args.trajectory_sample_offset,
        reward_gamma=args.reward_gamma,
        workers=args.workers,
        shard_trajectories=args.shard_trajectories,
        compression_level=args.compression_level,
        progress_every=args.progress_every,
        resume=args.resume,
        require_outcome=args.require_outcome,
        maximum_unmapped_fraction=args.maximum_unmapped_fraction,
        maximum_output_bytes=(
            None
            if args.maximum_output_gib is None
            else int(args.maximum_output_gib * 1024**3)
        ),
    )


if __name__ == "__main__":
    main()
