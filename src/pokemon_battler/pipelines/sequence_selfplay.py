from __future__ import annotations

import argparse
import asyncio
import copy
import json
import os
import random
import statistics
import time
from collections import Counter
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from poke_env import (
    AccountConfiguration,
    LocalhostServerConfiguration,
    ServerConfiguration,
)
from poke_env.battle.abstract_battle import AbstractBattle
from poke_env.player.battle_order import BattleOrder
from poke_env.teambuilder.teambuilder import Teambuilder

from pokemon_battler.core.actions import action_label, sorted_moves
from pokemon_battler.core.mechanics_v2 import _move_identity, _species_identity
from pokemon_battler.core.observations import canonicalize_observation
from pokemon_battler.data.compact_cache import (
    COMPACT_CACHE_SCHEMA,
    COMPACT_SHARD_SUFFIX,
    OPPONENT_FINAL_ID_COUNT,
    OPPONENT_FINAL_SLOTS,
    _to_uint16,
    compact_schema_fingerprint,
    concatenate_compact_chunks,
    pack_trajectory_rows,
    write_compact_shard,
)
from pokemon_battler.data.prepare import _merge_revealed_pokemon, _pokemon_key
from pokemon_battler.data.trajectory_prepare import (
    DEFAULT_REWARD_GAMMA,
    PREVIOUS_ACTION_SENTINEL,
    TRAJECTORY_SCHEMA_VERSION,
    transition_event,
)
from pokemon_battler.models.interaction_features import _public_pokemon, identity
from pokemon_battler.showdown.external_opponents import ExternalOpponentProcess
from pokemon_battler.showdown.live_eval import (
    DEFAULT_TEAM,
    DeterministicSimpleHeuristicsPlayer,
    _wilson_interval,
)
from pokemon_battler.showdown.live_policy import (
    InteractionPlayer,
    InteractionPolicyRuntime,
)
from pokemon_battler.showdown.live_state import (
    _normalized_id,
    _pokemon_to_state,
    battle_to_metamon_state,
)
from pokemon_battler.showdown.poke_env_compat import (
    close_poke_env_clients,
    install_safe_poke_env_shutdown,
)
from pokemon_battler.showdown.showdown_server import LocalShowdownServer
from pokemon_battler.training.trajectory_rewards import (
    shaped_reward_from_event,
    terminal_reward,
)

SELFPLAY_REPORT_SCHEMA = "sequence-selfplay-v1"
PFSP_POOL_SCHEMA = "sequence-pfsp-pool-v1"

_IGNORED_TEAM_SUFFIXES = frozenset(
    {".json", ".jsonl", ".md", ".py", ".yaml", ".yml", ".log", ".lz4", ".ptc"}
)


def pfsp_weight(
    win_rate: float,
    *,
    mode: str = "hard",
    floor: float = 0.02,
) -> float:
    """Compute Prioritized Fictitious Self-Play sampling weight for an opponent win rate."""
    if mode == "uniform":
        return 1.0
    if mode != "hard":
        raise ValueError(f"Unsupported pfsp mode {mode!r}; expected 'hard' or 'uniform'")
    clamped = max(0.0, min(1.0, float(win_rate)))
    return max((1.0 - clamped) ** 2, float(floor))


@dataclass
class OpponentEntry:
    opponent_id: str
    kind: str  # "checkpoint" | "heuristic" | "foul-play"
    checkpoint: Path | None = None
    is_self: bool = False
    wins: int = 0
    losses: int = 0
    ties: int = 0

    @property
    def games(self) -> int:
        return self.wins + self.losses + self.ties

    def smoothed_win_rate(
        self,
        *,
        prior_wins: float = 1.0,
        prior_games: float = 2.0,
    ) -> float:
        return (self.wins + 0.5 * self.ties + prior_wins) / (self.games + prior_games)

    def raw_win_rate(self) -> float | None:
        if self.games <= 0:
            return None
        return (self.wins + 0.5 * self.ties) / self.games

    def weight(self, *, mode: str = "hard", floor: float = 0.02) -> float:
        return pfsp_weight(self.smoothed_win_rate(), mode=mode, floor=floor)

    def to_dict(self, *, mode: str = "hard", floor: float = 0.02) -> dict[str, Any]:
        return {
            "opponent_id": self.opponent_id,
            "kind": self.kind,
            "checkpoint": str(self.checkpoint) if self.checkpoint is not None else None,
            "is_self": self.is_self,
            "games": self.games,
            "wins": self.wins,
            "losses": self.losses,
            "ties": self.ties,
            "win_rate": self.raw_win_rate(),
            "smoothed_win_rate": self.smoothed_win_rate(),
            "pfsp_weight": self.weight(mode=mode, floor=floor),
        }


class PFSPOpponentPool:
    """Prioritized Fictitious Self-Play opponent pool weighted by ``f(p) = (1 - p)^2``."""

    def __init__(
        self,
        entries: Sequence[OpponentEntry],
        *,
        mode: str = "hard",
        floor: float = 0.02,
    ) -> None:
        if not entries:
            raise ValueError("PFSPOpponentPool requires at least one opponent entry")
        if mode not in {"hard", "uniform"}:
            raise ValueError(f"Unsupported pfsp mode: {mode!r}")
        if floor < 0:
            raise ValueError("pfsp floor must be non-negative")
        self.entries: list[OpponentEntry] = list(entries)
        self.mode = mode
        self.floor = float(floor)
        self._by_id: dict[str, OpponentEntry] = {
            entry.opponent_id: entry for entry in self.entries
        }

    def weights(self) -> list[float]:
        return [
            entry.weight(mode=self.mode, floor=self.floor) for entry in self.entries
        ]

    def sample(self, rng: random.Random) -> OpponentEntry:
        return rng.choices(self.entries, weights=self.weights(), k=1)[0]

    def record_results(
        self,
        opponent_id: str,
        *,
        wins: int,
        losses: int,
        ties: int,
    ) -> None:
        entry = self._by_id[opponent_id]
        entry.wins += int(wins)
        entry.losses += int(losses)
        entry.ties += int(ties)

    def load_prior_stats(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"PFSP stats file does not exist: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        by_checkpoint: dict[str, dict[str, Any]] = {}
        by_id: dict[str, dict[str, Any]] = {}
        for row in payload.get("entries") or []:
            if row.get("opponent_id"):
                by_id[str(row["opponent_id"])] = row
            if row.get("checkpoint"):
                by_checkpoint[str(Path(row["checkpoint"]).resolve())] = row
        for entry in self.entries:
            matched = None
            if entry.checkpoint is not None:
                matched = by_checkpoint.get(str(entry.checkpoint.resolve()))
            if matched is None:
                matched = by_id.get(entry.opponent_id)
            if matched is not None:
                entry.wins += int(matched.get("wins", 0) or 0)
                entry.losses += int(matched.get("losses", 0) or 0)
                entry.ties += int(matched.get("ties", 0) or 0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": PFSP_POOL_SCHEMA,
            "mode": self.mode,
            "floor": self.floor,
            "entries": [
                entry.to_dict(mode=self.mode, floor=self.floor)
                for entry in self.entries
            ],
        }


class RuntimePool:
    """Load each distinct checkpoint path at most once so self-play mirrors share VRAM."""

    def __init__(
        self,
        *,
        actor_checkpoint: Path,
        actor_runtime: InteractionPolicyRuntime,
        dtype: str | None = None,
        opponent_structured_only: bool = False,
    ) -> None:
        self._runtimes: dict[Path, InteractionPolicyRuntime] = {
            actor_checkpoint.resolve(): actor_runtime
        }
        self._dtype = dtype
        self._opponent_structured_only = bool(opponent_structured_only)

    def get(self, checkpoint: Path) -> InteractionPolicyRuntime:
        resolved = checkpoint.resolve()
        cached = self._runtimes.get(resolved)
        if cached is not None:
            return cached
        runtime = InteractionPolicyRuntime(
            resolved,
            dtype=self._dtype,
            structured_only=self._opponent_structured_only,
        )
        self._runtimes[resolved] = runtime
        return runtime

    @property
    def loaded_count(self) -> int:
        return len(self._runtimes)


def read_team_manifest(manifest_path: Path) -> list[Path]:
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


def resolve_selfplay_teams(
    *,
    team_files: Sequence[Path] = (),
    team_manifests: Sequence[Path] = (),
    team_dirs: Sequence[Path] = (),
    max_teams: int | None = None,
    seed: int = 42,
    fallback_default: Path | None = DEFAULT_TEAM,
) -> list[Path]:
    """Collect distinct team file paths from explicit files, manifests, and nested dirs."""
    if max_teams is not None and max_teams <= 0:
        raise ValueError("max_teams must be positive")
    raw_paths: list[Path] = [Path(path) for path in team_files]
    for manifest in team_manifests:
        raw_paths.extend(read_team_manifest(Path(manifest)))
    for directory in team_dirs:
        root = Path(directory)
        if not root.is_dir():
            raise FileNotFoundError(f"Team directory does not exist: {root}")
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            rel_parts = path.relative_to(root).parts
            if any(part.startswith(".") for part in rel_parts):
                continue
            if path.suffix.lower() in _IGNORED_TEAM_SUFFIXES:
                continue
            raw_paths.append(path)
    if not raw_paths:
        if fallback_default is None:
            raise ValueError("No team files, manifests, or directories were provided")
        raw_paths = [Path(fallback_default)]

    unique: list[Path] = []
    seen: set[Path] = set()
    for path in raw_paths:
        resolved = path.resolve()
        if resolved in seen:
            continue
        if not resolved.is_file():
            raise FileNotFoundError(f"Team file does not exist: {path}")
        seen.add(resolved)
        unique.append(resolved)

    if not unique:
        raise ValueError("No readable team files were found")
    if max_teams is not None and len(unique) > max_teams:
        rng = random.Random(seed)
        indices = sorted(rng.sample(range(len(unique)), k=max_teams))
        unique = [unique[index] for index in indices]
    return unique


class LazyShuffledTeamPool(Teambuilder):
    """Memory-light shuffled Showdown teambuilder supporting 1..100,000+ team files."""

    def __init__(self, team_files: Sequence[Path], *, seed: int = 42) -> None:
        if not team_files:
            raise ValueError("LazyShuffledTeamPool requires at least one team file")
        self.team_files = [Path(path).resolve() for path in team_files]
        self._random = random.Random(seed)
        self._remaining: list[int] = []
        self._last_index: int | None = None
        self._packed_cache: dict[int, str] = {}
        self._invalid_indices: set[int] = set()
        self.selections: list[dict[str, Any]] = []

    def _refill(self) -> None:
        valid = [
            index
            for index in range(len(self.team_files))
            if index not in self._invalid_indices
        ]
        if not valid:
            raise ValueError("No valid Showdown team files remain in the team pool")
        self._remaining = valid
        self._random.shuffle(self._remaining)
        if (
            self._last_index is not None
            and len(self._remaining) > 1
            and self._remaining[-1] == self._last_index
        ):
            self._remaining[-1], self._remaining[-2] = (
                self._remaining[-2],
                self._remaining[-1],
            )

    def _pack_index(self, index: int) -> str | None:
        cached = self._packed_cache.get(index)
        if cached is not None:
            return cached
        try:
            raw = self.team_files[index].read_text(encoding="utf-8").strip()
            if not raw:
                raise ValueError("Empty team file")
            parsed = self.parse_showdown_team(raw)
            if not parsed:
                raise ValueError("Parsed team has zero Pokémon")
            packed = self.join_team(parsed)
        except (OSError, UnicodeDecodeError, TypeError, ValueError):
            self._invalid_indices.add(index)
            return None
        self._packed_cache[index] = packed
        return packed

    def yield_team(self) -> str:
        attempts = 0
        max_attempts = max(len(self.team_files) * 2, 4)
        while attempts < max_attempts:
            if not self._remaining:
                self._refill()
            index = self._remaining.pop()
            packed = self._pack_index(index)
            attempts += 1
            if packed is None:
                continue
            self._last_index = index
            self.selections.append(
                {
                    "selection_index": len(self.selections),
                    "team_index": index,
                    "team_file": str(self.team_files[index]),
                }
            )
            return packed
        raise ValueError("Could not parse any valid team from the configured team pool")


def _match_roster_key(
    pokemon: dict[str, Any],
    opponent_roster: dict[str, dict[str, Any]],
) -> str:
    """Resolve a Pokémon dict to an existing opponent_roster slot key when possible."""
    key = _pokemon_key(pokemon)
    if key and key in opponent_roster:
        return key
    candidate_names = {
        _normalized_id(pokemon.get("base_species")),
        _normalized_id(pokemon.get("name")),
    } - {""}
    for existing_key, existing in opponent_roster.items():
        existing_names = {
            existing_key,
            _normalized_id(existing.get("base_species")),
            _normalized_id(existing.get("name")),
        } - {""}
        if candidate_names & existing_names:
            return existing_key
    return key


def build_selfplay_opponent_final_ids(
    rows: Sequence[dict[str, Any]],
    *,
    final_opponent_pokemon: Sequence[dict[str, Any]] | None = None,
    opponent_true_pokemon: Sequence[dict[str, Any]] | None = None,
) -> np.ndarray:
    """Build exact ``[6, 8]`` uint16 opponent_final_ids preserving decision-row slot alignment.

    Never mutates ``rows`` so unrevealed information never leaks into turn inputs.
    When ``opponent_true_pokemon`` is provided (e.g. from the opponent player's own
    ``LiveBattleTracker`` / initial ``battle.team`` in local self-play), every
    opponent Pokémon gets its exact ground-truth item, ability, Tera type, and all
    4 moves for auxiliary hidden-set belief training.
    """
    if not rows:
        raise ValueError("Cannot extract opponent_final_ids from an empty trajectory")

    opponent_roster: dict[str, dict[str, Any]] = {}
    opponent_order: list[str] = []
    last_roster = sorted(
        rows[-1].get("opponent_roster") or [],
        key=lambda item: int(item.get("slot", OPPONENT_FINAL_SLOTS)),
    )
    for pokemon in last_roster:
        key = _pokemon_key(pokemon)
        if not key or key in opponent_roster:
            continue
        opponent_roster[key] = copy.deepcopy(pokemon)
        opponent_order.append(key)

    def fold(pokemon: dict[str, Any], *, mark_revealed: bool) -> None:
        key = _match_roster_key(pokemon, opponent_roster)
        if not key:
            return
        if key not in opponent_roster:
            opponent_roster[key] = {}
            opponent_order.append(key)
        merged = _merge_revealed_pokemon(opponent_roster[key], pokemon)
        merged["present"] = True
        merged["side"] = "opponent"
        merged["revealed"] = bool(
            opponent_roster[key].get("revealed", False) or mark_revealed
        )
        opponent_roster[key] = merged

    for pokemon in final_opponent_pokemon or ():
        if isinstance(pokemon, dict):
            fold(pokemon, mark_revealed=True)

    for pokemon in opponent_true_pokemon or ():
        if isinstance(pokemon, dict):
            fold(pokemon, mark_revealed=True)

    result = np.zeros((OPPONENT_FINAL_SLOTS, OPPONENT_FINAL_ID_COUNT), dtype=np.uint16)
    for slot, key in enumerate(opponent_order[:OPPONENT_FINAL_SLOTS]):
        raw_pokemon = dict(opponent_roster[key])
        raw_pokemon["side"] = "opponent"
        pokemon = _public_pokemon(raw_pokemon)
        moves = [str(move.get("name") or "") for move in sorted_moves(pokemon)][:4]
        moves.extend([""] * (4 - len(moves)))
        values = [
            _species_identity(pokemon),
            identity("item", pokemon.get("item") or "unknownitem"),
            identity("ability", pokemon.get("ability") or "unknownability"),
            identity("type", pokemon.get("tera_type") or "notype"),
            *(_move_identity(move) for move in moves),
        ]
        result[slot] = _to_uint16(values, "opponent_final_ids")
    return result


def finalize_selfplay_rows(
    decisions: Sequence[dict[str, Any]],
    *,
    battle_id: str,
    won: bool,
    lost: bool,
    final_state: dict[str, Any] | None = None,
    rating: int = 1800,
    reward_gamma: float = DEFAULT_REWARD_GAMMA,
) -> list[dict[str, Any]]:
    """Convert recorded live decisions into schema-4 trajectory rows with shaped + terminal rewards."""
    if not decisions:
        return []
    deduped: list[dict[str, Any]] = []
    for entry in decisions:
        obs = entry["observation"]
        turn_index = int(obs.get("turn_index", len(deduped)))
        if deduped and int(deduped[-1]["observation"].get("turn_index", -1)) == turn_index:
            deduped[-1] = entry
        else:
            deduped.append(entry)

    outcome = "WIN" if won else "LOSS" if lost else "TIE"
    total = len(deduped)
    prepared: list[dict[str, Any]] = []
    for position, entry in enumerate(deduped):
        canonical = canonicalize_observation(entry["observation"])
        action_id = int(entry["action_id"])
        legal = [int(value) for value in canonical["legal_action_ids"]]
        if action_id not in legal:
            raise ValueError(
                f"Recorded self-play action A{action_id} is not in legal_action_ids {legal} "
                f"for {battle_id} turn {position}"
            )
        has_next = position + 1 < total
        if has_next:
            next_state = deduped[position + 1]["observation"]["state"]
            step_reward = shaped_reward_from_event(
                transition_event(canonical["state"], next_state)
            )
        else:
            tail_shaped = (
                shaped_reward_from_event(
                    transition_event(canonical["state"], final_state)
                )
                if isinstance(final_state, dict)
                else 0.0
            )
            step_reward = tail_shaped + terminal_reward(outcome)

        previous_action_id = (
            PREVIOUS_ACTION_SENTINEL
            if position == 0
            else int(prepared[position - 1]["action_id"])
        )
        previous_reward = (
            0.0 if position == 0 else float(prepared[position - 1]["reward"])
        )
        row = {
            **canonical,
            "schema_version": TRAJECTORY_SCHEMA_VERSION,
            "battle_id": battle_id,
            "turn_index": position,
            "battle_decision_count": total,
            "outcome": outcome,
            "rating": int(rating),
            "action_id": action_id,
            "target": action_label(action_id),
            "reward": float(step_reward),
            "reward_gamma": float(reward_gamma),
            "done": not has_next,
            "transition_steps": 1,
            "previous_action_id": previous_action_id,
            "previous_reward": previous_reward,
        }
        prepared.append(row)
    return prepared


def pack_selfplay_trajectory(
    rows: Sequence[dict[str, Any]],
    *,
    final_opponent_pokemon: Sequence[dict[str, Any]] | None = None,
    opponent_true_pokemon: Sequence[dict[str, Any]] | None = None,
    verify_invariance: bool = True,
) -> dict[str, np.ndarray]:
    """Pack one finalized self-play trajectory into compact-trajectory-v1 arrays."""
    chunk = pack_trajectory_rows(rows, verify_invariance=verify_invariance)
    opponent_final_ids = build_selfplay_opponent_final_ids(
        rows,
        final_opponent_pokemon=final_opponent_pokemon,
        opponent_true_pokemon=opponent_true_pokemon,
    )
    chunk["opponent_final_ids"] = opponent_final_ids[None, ...]
    return chunk


@dataclass
class SelfPlayTrajectoryRecorder:
    """Capture live decision streams from one player and pack completed battles."""

    pending: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    finished_meta: dict[str, dict[str, Any]] = field(default_factory=dict)

    def handle_event(self, event: dict[str, Any]) -> None:
        kind = event.get("event")
        battle_id = str(event["battle_id"])
        if kind == "decision":
            self.record_decision(
                battle_id,
                event["observation"],
                action_id=int(event["action_id"]),
            )
        elif kind == "battle_finished":
            self.finished_meta[battle_id] = {
                "won": bool(event.get("won")),
                "lost": bool(event.get("lost")),
                "opponent": event.get("opponent"),
                "turns": int(event.get("turns", 0) or 0),
            }

    def record_decision(
        self,
        battle_id: str,
        observation: dict[str, Any],
        *,
        action_id: int,
    ) -> None:
        entries = self.pending.setdefault(battle_id, [])
        snapshot = {
            "observation": copy.deepcopy(observation),
            "action_id": int(action_id),
        }
        turn_index = int(observation.get("turn_index", len(entries)))
        if entries and int(entries[-1]["observation"].get("turn_index", -1)) == turn_index:
            entries[-1] = snapshot
        else:
            entries.append(snapshot)

    def pop_and_pack_battle(
        self,
        battle_id: str,
        *,
        won: bool | None = None,
        lost: bool | None = None,
        battle: AbstractBattle | None = None,
        opponent_battle: AbstractBattle | None = None,
        opponent_initial_team: Sequence[dict[str, Any]] | None = None,
        rating: int = 1800,
        reward_gamma: float = DEFAULT_REWARD_GAMMA,
        verify_invariance: bool = True,
    ) -> dict[str, np.ndarray] | None:
        decisions = self.pending.pop(battle_id, [])
        meta = self.finished_meta.pop(battle_id, {})
        if not decisions:
            return None
        resolved_won = bool(meta.get("won")) if won is None else bool(won)
        resolved_lost = bool(meta.get("lost")) if lost is None else bool(lost)

        final_state: dict[str, Any] | None = None
        final_opponent_pokemon: list[dict[str, Any]] = []
        if battle is not None:
            if (
                getattr(battle, "active_pokemon", None) is not None
                and getattr(battle, "opponent_active_pokemon", None) is not None
            ):
                try:
                    final_state = battle_to_metamon_state(battle)
                except ValueError:
                    final_state = None
            for pokemon in getattr(battle, "opponent_team", {}).values():
                final_opponent_pokemon.append(_pokemon_to_state(pokemon))

        opponent_true_pokemon: list[dict[str, Any]] = []
        if opponent_battle is not None:
            for pokemon in getattr(opponent_battle, "team", {}).values():
                opponent_true_pokemon.append(_pokemon_to_state(pokemon))
        # Fold initial Turn-0 snapshot AFTER final battle.team so items consumed
        # or Knocked Off mid-battle are restored for exact hidden-set belief targets.
        if opponent_initial_team:
            opponent_true_pokemon.extend(opponent_initial_team)

        rows = finalize_selfplay_rows(
            decisions,
            battle_id=battle_id,
            won=resolved_won,
            lost=resolved_lost,
            final_state=final_state,
            rating=rating,
            reward_gamma=reward_gamma,
        )
        if not rows:
            return None
        return pack_selfplay_trajectory(
            rows,
            final_opponent_pokemon=final_opponent_pokemon,
            opponent_true_pokemon=opponent_true_pokemon,
            verify_invariance=verify_invariance,
        )


def choose_selfplay_split(
    trajectory_index: int,
    *,
    validation_fraction: float = 0.1,
) -> str:
    """Deterministically route trajectories to train/validation at exact ratio."""
    if validation_fraction <= 0.0:
        return "train"
    if validation_fraction >= 1.0:
        return "validation"
    if int((trajectory_index + 1) * validation_fraction) > int(
        trajectory_index * validation_fraction
    ):
        return "validation"
    return "train"


class CompactSelfPlaySink:
    """Buffer packed trajectories and flush standard compact-trajectory-v1 shards + manifest."""

    def __init__(
        self,
        output_dir: str | Path,
        *,
        shard_trajectories: int = 256,
        validation_fraction: float = 0.1,
        reward_gamma: float = DEFAULT_REWARD_GAMMA,
        compression_level: int = 3,
        configuration: dict[str, Any] | None = None,
    ) -> None:
        if shard_trajectories <= 0:
            raise ValueError("shard_trajectories must be positive")
        if not 0.0 <= validation_fraction <= 1.0:
            raise ValueError("validation_fraction must be in [0, 1]")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.shard_trajectories = int(shard_trajectories)
        self.validation_fraction = float(validation_fraction)
        self.reward_gamma = float(reward_gamma)
        self.compression_level = int(compression_level)
        self.manifest_path = self.output_dir / "manifest.json"
        self._buffers: dict[str, list[dict[str, np.ndarray]]] = {
            "train": [],
            "validation": [],
        }
        self._buffered_trajectories = 0
        self._total_added = 0
        self._next_shard = 0
        self.manifest: dict[str, Any] = {
            "schema": COMPACT_CACHE_SCHEMA,
            "schema_version": TRAJECTORY_SCHEMA_VERSION,
            "schema_fingerprint": compact_schema_fingerprint(),
            "configuration": dict(configuration or {}),
            "status": "running",
            "shards": [],
        }
        self._write_manifest()

    def add_chunk(
        self,
        chunk: dict[str, np.ndarray],
        *,
        split: str | None = None,
    ) -> str:
        target_split = split or choose_selfplay_split(
            self._total_added,
            validation_fraction=self.validation_fraction,
        )
        if target_split not in self._buffers:
            raise ValueError(f"Unsupported split: {target_split!r}")
        self._buffers[target_split].append(chunk)
        self._buffered_trajectories += int(chunk["trajectory_spans"].shape[0])
        self._total_added += int(chunk["trajectory_spans"].shape[0])
        if self._buffered_trajectories >= self.shard_trajectories:
            self.flush()
        return target_split

    def flush(self) -> dict[str, Any] | None:
        if self._buffered_trajectories <= 0:
            return None
        shard_index = self._next_shard
        files: dict[str, str] = {}
        rows_per_split: dict[str, int] = {}
        trajectories_per_split: dict[str, int] = {}
        storage_per_split: dict[str, dict[str, Any]] = {}
        compressed_bytes = 0
        uncompressed_compact_bytes = 0
        interaction_v1_equivalent_bytes = 0

        for split in ("train", "validation"):
            chunks = self._buffers[split]
            if not chunks:
                continue
            combined = concatenate_compact_chunks(chunks)
            split_dir = self.output_dir / split
            split_dir.mkdir(parents=True, exist_ok=True)
            destination = split_dir / f"part-{shard_index:06d}{COMPACT_SHARD_SUFFIX}"
            report = write_compact_shard(
                destination,
                combined,
                reward_gamma=self.reward_gamma,
                compression_level=self.compression_level,
                metadata={"split": split, "shard": shard_index, "source": "selfplay"},
            )
            split_comp = int(report["compressed_bytes"])
            split_raw = int(report["raw_bytes"])
            split_v1 = int(report["interaction_v1_equivalent_bytes"])
            split_rows = int(report["rows"])
            split_trajs = int(report["trajectories"])

            compressed_bytes += split_comp
            uncompressed_compact_bytes += split_raw
            interaction_v1_equivalent_bytes += split_v1
            files[split] = str(destination.relative_to(self.output_dir))
            rows_per_split[split] = split_rows
            trajectories_per_split[split] = split_trajs
            storage_per_split[split] = {
                "rows": split_rows,
                "trajectories": split_trajs,
                "compressed_bytes": split_comp,
                "uncompressed_compact_bytes": split_raw,
                "interaction_v1_equivalent_bytes": split_v1,
            }
            self._buffers[split] = []

        self._buffered_trajectories = 0
        self._next_shard += 1
        shard_record = {
            "shard": shard_index,
            "files": files,
            "rows": rows_per_split,
            "trajectories": trajectories_per_split,
            "compressed_bytes": compressed_bytes,
            "uncompressed_compact_bytes": uncompressed_compact_bytes,
            "interaction_v1_equivalent_bytes": interaction_v1_equivalent_bytes,
            "storage_per_split": storage_per_split,
        }
        self.manifest["shards"].append(shard_record)
        self._write_manifest()
        return shard_record

    def _aggregate_summary(self) -> dict[str, Any]:
        rows: Counter[str] = Counter()
        trajectories: Counter[str] = Counter()
        split_comp: Counter[str] = Counter()
        split_raw: Counter[str] = Counter()
        split_v1: Counter[str] = Counter()
        compressed_bytes = 0
        uncompressed_compact_bytes = 0
        interaction_v1_equivalent_bytes = 0
        for shard in self.manifest["shards"]:
            rows.update(shard["rows"])
            trajectories.update(shard["trajectories"])
            compressed_bytes += int(shard.get("compressed_bytes", 0))
            uncompressed_compact_bytes += int(shard.get("uncompressed_compact_bytes", 0))
            interaction_v1_equivalent_bytes += int(
                shard.get("interaction_v1_equivalent_bytes", 0)
            )
            for split, stats in (shard.get("storage_per_split") or {}).items():
                split_comp[split] += int(stats.get("compressed_bytes", 0))
                split_raw[split] += int(stats.get("uncompressed_compact_bytes", 0))
                split_v1[split] += int(stats.get("interaction_v1_equivalent_bytes", 0))
        total_rows = sum(rows.values())
        total_trajectories = sum(trajectories.values())
        return {
            "total_rows": total_rows,
            "total_trajectories": total_trajectories,
            "compressed_bytes": compressed_bytes,
            "uncompressed_compact_bytes": uncompressed_compact_bytes,
            "interaction_v1_equivalent_bytes": interaction_v1_equivalent_bytes,
            "bytes_per_row": (compressed_bytes / total_rows) if total_rows else 0.0,
            "compression_vs_interaction_v1": (
                (interaction_v1_equivalent_bytes / compressed_bytes)
                if compressed_bytes
                else 0.0
            ),
            "transitions_per_split": dict(rows),
            "trajectories_per_split": dict(trajectories),
            "storage_per_split": {
                split: {
                    "rows": int(rows.get(split, 0)),
                    "trajectories": int(trajectories.get(split, 0)),
                    "compressed_bytes": int(split_comp.get(split, 0)),
                    "uncompressed_compact_bytes": int(split_raw.get(split, 0)),
                    "interaction_v1_equivalent_bytes": int(split_v1.get(split, 0)),
                }
                for split in ("train", "validation")
            },
        }

    def _write_manifest(self) -> None:
        self.manifest["summary"] = self._aggregate_summary()
        partial = self.manifest_path.with_name(self.manifest_path.name + ".partial")
        partial.write_text(
            json.dumps(self.manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(partial, self.manifest_path)

    def finalize(self, *, selfplay_metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        self.flush()
        self.manifest["status"] = "complete"
        if selfplay_metadata is not None:
            self.manifest["selfplay"] = selfplay_metadata
        self._write_manifest()
        return self.manifest


class _SelfPlayInteractionPlayer(InteractionPlayer):
    """InteractionPlayer that snapshots each battle's Turn-0 own team before item consumption."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.initial_team_snapshots: dict[str, list[dict[str, Any]]] = {}
        super().__init__(*args, **kwargs)

    def _snapshot_initial_team(self, battle: AbstractBattle) -> None:
        if battle.battle_tag in self.initial_team_snapshots:
            return
        team = list(getattr(battle, "team", {}).values())
        if team:
            self.initial_team_snapshots[battle.battle_tag] = [
                _pokemon_to_state(pokemon) for pokemon in team
            ]

    def teampreview(self, battle: AbstractBattle) -> str:
        self._snapshot_initial_team(battle)
        return super().teampreview(battle)

    def choose_move(self, battle: AbstractBattle) -> BattleOrder:
        self._snapshot_initial_team(battle)
        return super().choose_move(battle)


class _SelfPlayHeuristicPlayer(DeterministicSimpleHeuristicsPlayer):
    """Heuristic opponent that also snapshots its starting team for exact belief labels."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.initial_team_snapshots: dict[str, list[dict[str, Any]]] = {}
        super().__init__(*args, **kwargs)

    def _snapshot_initial_team(self, battle: AbstractBattle) -> None:
        if battle.battle_tag in self.initial_team_snapshots:
            return
        team = list(getattr(battle, "team", {}).values())
        if team:
            self.initial_team_snapshots[battle.battle_tag] = [
                _pokemon_to_state(pokemon) for pokemon in team
            ]

    def teampreview(self, battle: AbstractBattle) -> str:
        self._snapshot_initial_team(battle)
        return super().teampreview(battle)

    def choose_move(self, battle: AbstractBattle) -> BattleOrder:
        self._snapshot_initial_team(battle)
        return super().choose_move(battle)


async def _play_local_matchup_batch(
    *,
    actor_runtime: InteractionPolicyRuntime,
    opponent_entry: OpponentEntry,
    opponent_runtime: InteractionPolicyRuntime | None,
    actor_team: Teambuilder | str,
    opponent_team: Teambuilder | str,
    games: int,
    concurrent_games: int,
    battle_format: str,
    server_port: int,
    temperature: float,
    opponent_temperature: float,
    sample_actor: bool,
    sample_opponent: bool,
    team_preview_policy: str,
    collect_both_sides: bool,
    fail_fast: bool,
    round_index: int,
    rating: int,
    reward_gamma: float,
    external_opponents: Sequence[ExternalOpponentProcess] = (),
) -> tuple[dict[str, Any], list[dict[str, np.ndarray]]]:
    server_configuration = ServerConfiguration(
        f"ws://localhost:{server_port}/showdown/websocket",
        LocalhostServerConfiguration.authentication_url,
    )
    actor_recorder = SelfPlayTrajectoryRecorder()
    record_opponent_side = bool(
        collect_both_sides
        and opponent_entry.kind == "checkpoint"
        and opponent_runtime is actor_runtime
    )
    opponent_recorder = SelfPlayTrajectoryRecorder() if record_opponent_side else None

    actor_username = f"PBAct{round_index % 10000:04d}"
    opponent_username = f"PBOpp{round_index % 10000:04d}"
    actor = _SelfPlayInteractionPlayer(
        actor_runtime,
        account_configuration=AccountConfiguration(actor_username, None),
        battle_format=battle_format,
        max_concurrent_battles=max(concurrent_games, 1),
        save_replays=False,
        server_configuration=server_configuration,
        team=actor_team,
        sample_actions=sample_actor,
        sampling_temperature=temperature,
        team_preview_policy=team_preview_policy,
        decision_callback=actor_recorder.handle_event,
        fail_fast=fail_fast,
    )

    opponent: _SelfPlayInteractionPlayer | _SelfPlayHeuristicPlayer | None = None
    if opponent_entry.kind == "checkpoint":
        assert opponent_runtime is not None
        opponent = _SelfPlayInteractionPlayer(
            opponent_runtime,
            account_configuration=AccountConfiguration(opponent_username, None),
            battle_format=battle_format,
            max_concurrent_battles=max(concurrent_games, 1),
            save_replays=False,
            server_configuration=server_configuration,
            team=opponent_team,
            sample_actions=sample_opponent,
            sampling_temperature=opponent_temperature,
            team_preview_policy=team_preview_policy,
            decision_callback=(
                opponent_recorder.handle_event if opponent_recorder is not None else None
            ),
            fail_fast=fail_fast,
        )
    elif opponent_entry.kind == "heuristic":
        opponent = _SelfPlayHeuristicPlayer(
            account_configuration=AccountConfiguration(opponent_username, None),
            battle_format=battle_format,
            max_concurrent_battles=max(concurrent_games, 1),
            save_replays=False,
            server_configuration=server_configuration,
            team=opponent_team,
        )

    try:
        if opponent_entry.kind == "foul-play":
            if not external_opponents:
                raise RuntimeError("Foul Play matchup requires active ExternalOpponentProcess workers")
            deadline = asyncio.get_running_loop().time() + 10.0
            while not actor.ps_client.logged_in.is_set():
                if asyncio.get_running_loop().time() >= deadline:
                    raise TimeoutError(f"{actor_username} did not log in within 10 seconds")
                await asyncio.sleep(0.05)
            for manager in external_opponents:
                manager.start_challenges()
            await actor.accept_challenges(
                [manager.username for manager in external_opponents],
                games,
            )
            for manager in external_opponents:
                manager.ensure_success()
        else:
            assert opponent is not None
            await actor.battle_against(opponent, n_battles=games)

        battles = list(actor.battles.values())
        wins = sum(battle.won is True for battle in battles)
        losses = sum(battle.lost is True for battle in battles)
        ties = len(battles) - wins - losses

        chunks: list[dict[str, np.ndarray]] = []
        opponent_battles = opponent.battles if opponent is not None else {}
        opponent_initial_map = (
            opponent.initial_team_snapshots if opponent is not None else {}
        )

        for battle in battles:
            battle_id = battle.battle_tag
            opp_battle = opponent_battles.get(battle_id)
            chunk = actor_recorder.pop_and_pack_battle(
                battle_id,
                won=battle.won is True,
                lost=battle.lost is True,
                battle=battle,
                opponent_battle=opp_battle,
                opponent_initial_team=opponent_initial_map.get(battle_id),
                rating=rating,
                reward_gamma=reward_gamma,
                verify_invariance=True,
            )
            if chunk is not None:
                chunks.append(chunk)

            if opponent_recorder is not None and opp_battle is not None:
                opp_chunk = opponent_recorder.pop_and_pack_battle(
                    battle_id,
                    won=opp_battle.won is True,
                    lost=opp_battle.lost is True,
                    battle=opp_battle,
                    opponent_battle=battle,
                    opponent_initial_team=actor.initial_team_snapshots.get(battle_id),
                    rating=rating,
                    reward_gamma=reward_gamma,
                    verify_invariance=True,
                )
                if opp_chunk is not None:
                    chunks.append(opp_chunk)

        stats = {
            "games": len(battles),
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "decisions": actor.decision_count,
            "fallbacks": actor.fallback_count,
            "latencies": list(actor.inference_latencies),
            "trajectories_packed": len(chunks),
        }
        return stats, chunks
    finally:
        actor.trackers.clear()
        actor.initial_team_snapshots.clear()
        clients = [actor.ps_client]
        if opponent is not None:
            if hasattr(opponent, "trackers"):
                opponent.trackers.clear()
            opponent.initial_team_snapshots.clear()
            clients.append(opponent.ps_client)
        await close_poke_env_clients(*clients)


def build_opponent_pool(
    *,
    actor_checkpoint: Path,
    opponent_checkpoints: Sequence[Path] = (),
    include_self: bool = True,
    include_heuristic: bool = False,
    include_foul_play: bool = False,
    pfsp_mode: str = "hard",
    pfsp_floor: float = 0.02,
    pfsp_stats_path: Path | None = None,
) -> PFSPOpponentPool:
    entries: list[OpponentEntry] = []
    seen_checkpoints: set[Path] = set()
    resolved_actor = actor_checkpoint.resolve()

    if include_self:
        entries.append(
            OpponentEntry(
                opponent_id="self",
                kind="checkpoint",
                checkpoint=resolved_actor,
                is_self=True,
            )
        )
        seen_checkpoints.add(resolved_actor)

    for index, raw_path in enumerate(opponent_checkpoints):
        resolved = Path(raw_path).resolve()
        if resolved in seen_checkpoints:
            continue
        seen_checkpoints.add(resolved)
        entries.append(
            OpponentEntry(
                opponent_id=f"checkpoint-{index:02d}-{resolved.name}",
                kind="checkpoint",
                checkpoint=resolved,
                is_self=(resolved == resolved_actor),
            )
        )

    if include_heuristic:
        entries.append(OpponentEntry(opponent_id="heuristic", kind="heuristic"))
    if include_foul_play:
        entries.append(OpponentEntry(opponent_id="foul-play", kind="foul-play"))

    if not entries:
        entries.append(
            OpponentEntry(
                opponent_id="self",
                kind="checkpoint",
                checkpoint=resolved_actor,
                is_self=True,
            )
        )

    pool = PFSPOpponentPool(entries, mode=pfsp_mode, floor=pfsp_floor)
    if pfsp_stats_path is not None:
        pool.load_prior_stats(pfsp_stats_path)
    return pool


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run fast concurrent local Showdown PFSP self-play and pack completed "
            "trajectories directly into compact-trajectory-v1 .ptc.lz4 shards."
        )
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--opponent-checkpoint",
        dest="opponent_checkpoints",
        type=Path,
        action="append",
        default=[],
        help="Repeatable frozen opponent checkpoint(s) for the PFSP pool.",
    )
    parser.add_argument(
        "--include-self",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include --checkpoint itself as a mirror self-play opponent (reuses runtime).",
    )
    parser.add_argument(
        "--include-heuristic",
        action="store_true",
        help="Also include local SimpleHeuristicsPlayer in the PFSP pool.",
    )
    parser.add_argument(
        "--include-foul-play",
        action="store_true",
        help="Also include local Foul Play workers in the PFSP pool.",
    )
    parser.add_argument(
        "--pfsp-mode",
        choices=("hard", "uniform"),
        default="hard",
        help="PFSP weighting: 'hard' uses f(p)=(1-p)^2; 'uniform' weights equally.",
    )
    parser.add_argument("--pfsp-floor", type=float, default=0.02)
    parser.add_argument("--pfsp-stats", type=Path)
    parser.add_argument(
        "--team-manifest",
        dest="team_manifests",
        type=Path,
        action="append",
        default=[],
    )
    parser.add_argument(
        "--team-dir",
        dest="team_dirs",
        type=Path,
        action="append",
        default=[],
    )
    parser.add_argument(
        "--team-file",
        dest="team_files",
        type=Path,
        action="append",
        default=[],
    )
    parser.add_argument(
        "--opponent-team-manifest",
        dest="opponent_team_manifests",
        type=Path,
        action="append",
        default=[],
    )
    parser.add_argument(
        "--opponent-team-dir",
        dest="opponent_team_dirs",
        type=Path,
        action="append",
        default=[],
    )
    parser.add_argument(
        "--opponent-team-file",
        dest="opponent_team_files",
        type=Path,
        action="append",
        default=[],
    )
    parser.add_argument("--max-teams", type=int)
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--concurrent-games", type=int, default=8)
    parser.add_argument(
        "--games-per-matchup",
        type=int,
        help="Games played per PFSP opponent sample (defaults to --concurrent-games).",
    )
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--opponent-temperature", type=float, default=1.0)
    parser.add_argument(
        "--sample-actor",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--sample-opponent",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--action-value-weight", type=float)
    parser.add_argument("--structured-only", action="store_true")
    parser.add_argument("--opponent-structured-only", action="store_true")
    parser.add_argument(
        "--team-preview-policy",
        choices=("learned", "first", "random"),
        default="learned",
    )
    parser.add_argument(
        "--collect-both-sides",
        action="store_true",
        help="In mirror self-play games, pack trajectories from both players' POVs.",
    )
    parser.add_argument("--shard-trajectories", type=int, default=256)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--reward-gamma", type=float, default=DEFAULT_REWARD_GAMMA)
    parser.add_argument("--compression-level", type=int, default=3)
    parser.add_argument("--selfplay-rating", type=int, default=1800)
    parser.add_argument("--battle-format", default="gen9ou")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--showdown-dir", type=Path, default=Path("data/pokemon-showdown"))
    parser.add_argument("--opponents-dir", type=Path, default=Path("data/opponents"))
    parser.add_argument("--server-port", type=int, default=8000)
    parser.add_argument("--no-bootstrap-server", action="store_true")
    parser.add_argument("--keep-server", action="store_true")
    parser.add_argument("--server-startup-timeout", type=float, default=60.0)
    parser.add_argument("--no-bootstrap-opponents", action="store_true")
    parser.add_argument("--foul-play-search-time-ms", type=int, default=100)
    parser.add_argument(
        "--dtype",
        choices=("auto", "float32", "float16", "bfloat16"),
    )
    parser.add_argument("--fail-fast", action="store_true")
    return parser


def run_selfplay(args: argparse.Namespace) -> dict[str, Any]:
    if args.games <= 0:
        raise ValueError("--games must be positive")
    if args.concurrent_games <= 0:
        raise ValueError("--concurrent-games must be positive")
    if args.temperature <= 0 or args.opponent_temperature <= 0:
        raise ValueError("--temperature and --opponent-temperature must be positive")
    if args.shard_trajectories <= 0:
        raise ValueError("--shard-trajectories must be positive")
    if not 0.0 <= args.validation_fraction <= 1.0:
        raise ValueError("--validation-fraction must be between 0 and 1")
    if not 1 <= args.server_port <= 65535:
        raise ValueError("--server-port must be between 1 and 65535")

    output_dir = Path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Self-play output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    actor_teams = resolve_selfplay_teams(
        team_files=args.team_files,
        team_manifests=args.team_manifests,
        team_dirs=args.team_dirs,
        max_teams=args.max_teams,
        seed=args.seed,
    )
    has_explicit_opp_teams = bool(
        args.opponent_team_files
        or args.opponent_team_manifests
        or args.opponent_team_dirs
    )
    if has_explicit_opp_teams:
        opponent_teams = resolve_selfplay_teams(
            team_files=args.opponent_team_files,
            team_manifests=args.opponent_team_manifests,
            team_dirs=args.opponent_team_dirs,
            max_teams=args.max_teams,
            seed=args.seed + 1009,
        )
    else:
        opponent_teams = list(actor_teams)

    actor_pool = LazyShuffledTeamPool(actor_teams, seed=args.seed)
    opponent_pool_teams = LazyShuffledTeamPool(opponent_teams, seed=args.seed + 7919)

    actor_runtime = InteractionPolicyRuntime(
        args.checkpoint,
        dtype=args.dtype,
        action_value_weight=args.action_value_weight,
        structured_only=bool(args.structured_only),
    )
    runtime_pool = RuntimePool(
        actor_checkpoint=args.checkpoint,
        actor_runtime=actor_runtime,
        dtype=args.dtype,
        opponent_structured_only=bool(args.opponent_structured_only),
    )
    pfsp_pool = build_opponent_pool(
        actor_checkpoint=args.checkpoint,
        opponent_checkpoints=args.opponent_checkpoints,
        include_self=bool(args.include_self),
        include_heuristic=bool(args.include_heuristic),
        include_foul_play=bool(args.include_foul_play),
        pfsp_mode=args.pfsp_mode,
        pfsp_floor=args.pfsp_floor,
        pfsp_stats_path=args.pfsp_stats,
    )

    sink = CompactSelfPlaySink(
        output_dir,
        shard_trajectories=args.shard_trajectories,
        validation_fraction=args.validation_fraction,
        reward_gamma=args.reward_gamma,
        compression_level=args.compression_level,
        configuration={
            "checkpoint": str(args.checkpoint),
            "model": actor_runtime.model_name,
            "battle_format": args.battle_format,
            "games": args.games,
            "concurrent_games": args.concurrent_games,
            "temperature": args.temperature,
            "opponent_temperature": args.opponent_temperature,
            "pfsp_mode": args.pfsp_mode,
            "actor_team_count": len(actor_teams),
            "opponent_team_count": len(opponent_teams),
            "seed": args.seed,
            "collect_both_sides": bool(args.collect_both_sides),
        },
    )

    games_per_matchup = args.games_per_matchup or args.concurrent_games
    rng = random.Random(args.seed)
    started = time.monotonic()

    total_games = 0
    total_wins = 0
    total_losses = 0
    total_ties = 0
    total_decisions = 0
    total_fallbacks = 0
    all_latencies: list[float] = []
    round_index = 0

    with LocalShowdownServer(
        args.showdown_dir,
        port=args.server_port,
        bootstrap=not args.no_bootstrap_server,
        startup_timeout=args.server_startup_timeout,
        log_path=output_dir / "showdown.log",
        stop_on_exit=not args.keep_server,
    ):
        while total_games < args.games:
            batch_games = min(games_per_matchup, args.games - total_games)
            batch_concurrency = min(args.concurrent_games, batch_games)
            opponent_entry = pfsp_pool.sample(rng)
            opponent_runtime = (
                runtime_pool.get(opponent_entry.checkpoint)
                if opponent_entry.kind == "checkpoint"
                and opponent_entry.checkpoint is not None
                else None
            )

            if opponent_entry.kind == "foul-play":
                actor_username = f"PBAct{round_index % 10000:04d}"
                foul_play_teams = [
                    opponent_teams[rng.randrange(len(opponent_teams))]
                    for _ in range(batch_games)
                ]
                worker_schedules = [
                    foul_play_teams[worker::batch_concurrency]
                    for worker in range(batch_concurrency)
                ]
                managers: list[ExternalOpponentProcess] = []
                for worker, worker_schedule in enumerate(worker_schedules):
                    worker_out = (
                        output_dir
                        / "foul_play_logs"
                        / f"round-{round_index:04d}-w{worker:02d}"
                    )
                    worker_out.mkdir(parents=True, exist_ok=True)
                    manager = ExternalOpponentProcess(
                        "foul-play",
                        opponents_dir=args.opponents_dir,
                        output_dir=worker_out,
                        team_file=worker_schedule[0],
                        battle_format=args.battle_format,
                        games=len(worker_schedule),
                        server_port=args.server_port,
                        bootstrap=not args.no_bootstrap_opponents,
                        challenger=actor_username,
                        foul_play_search_time_ms=args.foul_play_search_time_ms,
                        foul_play_team_files=worker_schedule,
                        capture_teacher_trace=False,
                        username=f"PBSpFp{round_index % 100:02d}W{worker:02d}",
                    )
                    manager.prepare()
                    managers.append(manager)
                with ExitStack() as stack:
                    for manager in managers:
                        stack.enter_context(manager)
                    stats, chunks = asyncio.run(
                        _play_local_matchup_batch(
                            actor_runtime=actor_runtime,
                            opponent_entry=opponent_entry,
                            opponent_runtime=None,
                            actor_team=actor_pool,
                            opponent_team=opponent_pool_teams,
                            games=batch_games,
                            concurrent_games=batch_concurrency,
                            battle_format=args.battle_format,
                            server_port=args.server_port,
                            temperature=args.temperature,
                            opponent_temperature=args.opponent_temperature,
                            sample_actor=bool(args.sample_actor),
                            sample_opponent=bool(args.sample_opponent),
                            team_preview_policy=args.team_preview_policy,
                            collect_both_sides=False,
                            fail_fast=bool(args.fail_fast),
                            round_index=round_index,
                            rating=args.selfplay_rating,
                            reward_gamma=args.reward_gamma,
                            external_opponents=managers,
                        )
                    )
            else:
                stats, chunks = asyncio.run(
                    _play_local_matchup_batch(
                        actor_runtime=actor_runtime,
                        opponent_entry=opponent_entry,
                        opponent_runtime=opponent_runtime,
                        actor_team=actor_pool,
                        opponent_team=opponent_pool_teams,
                        games=batch_games,
                        concurrent_games=batch_concurrency,
                        battle_format=args.battle_format,
                        server_port=args.server_port,
                        temperature=args.temperature,
                        opponent_temperature=args.opponent_temperature,
                        sample_actor=bool(args.sample_actor),
                        sample_opponent=bool(args.sample_opponent),
                        team_preview_policy=args.team_preview_policy,
                        collect_both_sides=bool(args.collect_both_sides),
                        fail_fast=bool(args.fail_fast),
                        round_index=round_index,
                        rating=args.selfplay_rating,
                        reward_gamma=args.reward_gamma,
                    )
                )

            for chunk in chunks:
                sink.add_chunk(chunk)

            pfsp_pool.record_results(
                opponent_entry.opponent_id,
                wins=stats["wins"],
                losses=stats["losses"],
                ties=stats["ties"],
            )
            total_games += stats["games"]
            total_wins += stats["wins"]
            total_losses += stats["losses"]
            total_ties += stats["ties"]
            total_decisions += stats["decisions"]
            total_fallbacks += stats["fallbacks"]
            all_latencies.extend(stats["latencies"])
            round_index += 1

            print(
                json.dumps(
                    {
                        "phase": "sequence-selfplay",
                        "round": round_index,
                        "opponent": opponent_entry.opponent_id,
                        "completed_games": total_games,
                        "target_games": args.games,
                        "batch_record": f"{stats['wins']}-{stats['losses']}-{stats['ties']}",
                        "trajectories_packed": stats["trajectories_packed"],
                        "elapsed_seconds": round(time.monotonic() - started, 1),
                    }
                ),
                flush=True,
            )

    elapsed = time.monotonic() - started
    selfplay_summary: dict[str, Any] = {
        "schema": SELFPLAY_REPORT_SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(args.checkpoint),
        "model": actor_runtime.model_name,
        "loaded_runtimes": runtime_pool.loaded_count,
        "requested_games": args.games,
        "completed_games": total_games,
        "wins": total_wins,
        "losses": total_losses,
        "ties": total_ties,
        "win_rate": total_wins / total_games if total_games else None,
        "win_rate_wilson_95": _wilson_interval(total_wins, total_games),
        "decisions": total_decisions,
        "fallbacks": total_fallbacks,
        "fallback_rate": (
            total_fallbacks / total_decisions if total_decisions else 0.0
        ),
        "mean_inference_latency_ms": (
            statistics.fmean(all_latencies) * 1000.0 if all_latencies else None
        ),
        "elapsed_seconds": round(elapsed, 2),
        "games_per_second": round(total_games / elapsed, 3) if elapsed > 0 else None,
        "pfsp_pool": pfsp_pool.to_dict(),
    }

    manifest = sink.finalize(selfplay_metadata=selfplay_summary)
    (output_dir / "pfsp_pool.json").write_text(
        json.dumps(pfsp_pool.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    report = {
        **selfplay_summary,
        "compact_summary": manifest["summary"],
        "shards": len(manifest["shards"]),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main(argv: Sequence[str] | None = None) -> None:
    install_safe_poke_env_shutdown()
    run_selfplay(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
