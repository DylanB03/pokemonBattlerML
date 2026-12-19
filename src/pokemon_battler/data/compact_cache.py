from __future__ import annotations

import bisect
import copy
import hashlib
import json
import os
import random
import struct
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import lz4.frame
import numpy as np
import torch
from torch.utils.data import ConcatDataset, Dataset, Sampler, Subset

from pokemon_battler.core.actions import ACTION_COUNT, sorted_moves
from pokemon_battler.core.mechanics import BOOST_STATS
from pokemon_battler.core.mechanics_v2 import (
    MECHANICS_FEATURE_COUNT,
    MECHANICS_FEATURE_NAMES,
    MECHANICS_IDENTITY_COUNT,
    MECHANICS_IDENTITY_FIELDS,
    MECHANICS_IDENTITY_NAMES,
    SIDE_CONDITION_NAMES,
    _move_identity,
    _species_identity,
)
from pokemon_battler.data.interaction_cache import (
    ARRAY_SPECS as INTERACTION_V1_ARRAY_SPECS,
    _schema_fingerprint as _interaction_v1_schema_fingerprint,
)
from pokemon_battler.data.prepare import (
    _merge_revealed_pokemon,
    _pokemon_key,
    _preview_pokemon,
)
from pokemon_battler.data.trajectory_prepare import PREVIOUS_ACTION_SENTINEL
from pokemon_battler.models.interaction_features import (
    GLOBAL_ID_FIELDS,
    GLOBAL_NUMERIC_NAMES,
    HISTORY_ID_FIELDS,
    HISTORY_NUMERIC_NAMES,
    INTERACTION_VOCAB_SIZES,
    POKEMON_ID_FIELDS,
    POKEMON_NUMERIC_NAMES,
    _public_pokemon,
    build_interaction_features,
    identity,
)

COMPACT_CACHE_SCHEMA = "compact-trajectory-v1"
COMPACT_SHARD_MAGIC = b"PBTC0001"
COMPACT_SHARD_SUFFIX = ".ptc.lz4"
_HEADER_PREFIX_STRUCT = struct.Struct("<8sI")
_ARRAY_ALIGNMENT = 8

# All categorical vocabulary IDs must fit cleanly inside uint16.
assert max(INTERACTION_VOCAB_SIZES.values()) <= np.iinfo(np.uint16).max, (
    f"Vocabulary size {max(INTERACTION_VOCAB_SIZES.values())} exceeds uint16 capacity"
)

# Columns of MECHANICS_FEATURE_NAMES (207) that are provably invariant across
# every legal action_id in 0..12 for a given state (verified in mechanics.py and
# mechanics_v2.py, and re-verified per turn on extraction).
STATE_SHARED_NUMERIC_NAMES: tuple[str, ...] = (
    "bias",
    "forced_switch",
    "tera_available",
    "turn_fraction",
    "player_hp_fraction",
    "opponent_hp_fraction",
    "player_remaining_fraction",
    "opponent_remaining_fraction",
    *(f"player_base_{stat}" for stat in ("hp", "atk", "def", "spa", "spd", "spe")),
    *(f"opponent_base_{stat}" for stat in ("hp", "atk", "def", "spa", "spd", "spe")),
    *(f"player_{stat}_stage" for stat in BOOST_STATS),
    *(f"opponent_{stat}_stage" for stat in BOOST_STATS),
    *(f"player_side_{name}" for name in SIDE_CONDITION_NAMES),
    *(f"opponent_side_{name}" for name in SIDE_CONDITION_NAMES),
    "field_trick_room",
    "opponent_estimated_speed",
    "candidate_opponent_moves_known_fraction",
)

# Columns of MECHANICS_IDENTITY_NAMES (32) that are provably invariant across
# every legal action_id in 0..12 for a given state.
STATE_SHARED_IDENTITY_NAMES: tuple[str, ...] = (
    "opponent_species",
    "opponent_item",
    "opponent_ability",
    "opponent_type_1",
    "opponent_type_2",
    "opponent_status",
    "weather",
    "terrain",
    "opponent_effect",
    "previous_player_move",
    "previous_opponent_move",
    "opponent_move_1",
    "opponent_move_2",
    "opponent_move_3",
    "opponent_move_4",
)

_STATE_SHARED_NUMERIC_SET = frozenset(STATE_SHARED_NUMERIC_NAMES)
_STATE_SHARED_IDENTITY_SET = frozenset(STATE_SHARED_IDENTITY_NAMES)

assert len(_STATE_SHARED_NUMERIC_SET) == len(STATE_SHARED_NUMERIC_NAMES)
assert len(_STATE_SHARED_IDENTITY_SET) == len(STATE_SHARED_IDENTITY_NAMES)
assert _STATE_SHARED_NUMERIC_SET.issubset(MECHANICS_FEATURE_NAMES)
assert _STATE_SHARED_IDENTITY_SET.issubset(MECHANICS_IDENTITY_NAMES)

# Keep state-shared and action-specific columns ordered by their original index
# in MECHANICS_FEATURE_NAMES / MECHANICS_IDENTITY_NAMES.
STATE_SHARED_NUMERIC_NAMES = tuple(
    name for name in MECHANICS_FEATURE_NAMES if name in _STATE_SHARED_NUMERIC_SET
)
ACTION_SPECIFIC_NUMERIC_NAMES: tuple[str, ...] = tuple(
    name for name in MECHANICS_FEATURE_NAMES if name not in _STATE_SHARED_NUMERIC_SET
)
STATE_SHARED_IDENTITY_NAMES = tuple(
    name for name in MECHANICS_IDENTITY_NAMES if name in _STATE_SHARED_IDENTITY_SET
)
ACTION_SPECIFIC_IDENTITY_NAMES: tuple[str, ...] = tuple(
    name for name in MECHANICS_IDENTITY_NAMES if name not in _STATE_SHARED_IDENTITY_SET
)

STATE_SHARED_NUMERIC_INDICES = np.array(
    [MECHANICS_FEATURE_NAMES.index(name) for name in STATE_SHARED_NUMERIC_NAMES],
    dtype=np.intp,
)
ACTION_SPECIFIC_NUMERIC_INDICES = np.array(
    [MECHANICS_FEATURE_NAMES.index(name) for name in ACTION_SPECIFIC_NUMERIC_NAMES],
    dtype=np.intp,
)
STATE_SHARED_IDENTITY_INDICES = np.array(
    [MECHANICS_IDENTITY_NAMES.index(name) for name in STATE_SHARED_IDENTITY_NAMES],
    dtype=np.intp,
)
ACTION_SPECIFIC_IDENTITY_INDICES = np.array(
    [MECHANICS_IDENTITY_NAMES.index(name) for name in ACTION_SPECIFIC_IDENTITY_NAMES],
    dtype=np.intp,
)

STATE_SHARED_NUMERIC_COUNT = len(STATE_SHARED_NUMERIC_NAMES)
ACTION_SPECIFIC_NUMERIC_COUNT = len(ACTION_SPECIFIC_NUMERIC_NAMES)
STATE_SHARED_IDENTITY_COUNT = len(STATE_SHARED_IDENTITY_NAMES)
ACTION_SPECIFIC_IDENTITY_COUNT = len(ACTION_SPECIFIC_IDENTITY_NAMES)

assert STATE_SHARED_NUMERIC_COUNT + ACTION_SPECIFIC_NUMERIC_COUNT == MECHANICS_FEATURE_COUNT
assert STATE_SHARED_IDENTITY_COUNT + ACTION_SPECIFIC_IDENTITY_COUNT == MECHANICS_IDENTITY_COUNT

OPPONENT_FINAL_ID_FIELDS: tuple[tuple[str, str], ...] = (
    ("species", "species"),
    ("item", "item"),
    ("ability", "ability"),
    ("tera_type", "type"),
    ("move_1", "move"),
    ("move_2", "move"),
    ("move_3", "move"),
    ("move_4", "move"),
)
OPPONENT_FINAL_SLOTS = 6
OPPONENT_FINAL_ID_COUNT = len(OPPONENT_FINAL_ID_FIELDS)

TURN_FEATURE_SPECS: dict[str, tuple[Any, tuple[int, ...]]] = {
    "global_numeric": (np.float16, (len(GLOBAL_NUMERIC_NAMES),)),
    "global_ids": (np.uint16, (len(GLOBAL_ID_FIELDS),)),
    "pokemon_numeric": (np.float16, (12, len(POKEMON_NUMERIC_NAMES))),
    "pokemon_ids": (np.uint16, (12, len(POKEMON_ID_FIELDS))),
    "pokemon_mask": (np.uint8, (12,)),
    "state_candidate_numeric": (np.float16, (STATE_SHARED_NUMERIC_COUNT,)),
    "state_candidate_ids": (np.uint16, (STATE_SHARED_IDENTITY_COUNT,)),
    "action_candidate_numeric": (
        np.float16,
        (ACTION_COUNT, ACTION_SPECIFIC_NUMERIC_COUNT),
    ),
    "action_candidate_ids": (
        np.uint16,
        (ACTION_COUNT, ACTION_SPECIFIC_IDENTITY_COUNT),
    ),
    "candidate_mask": (np.uint8, (ACTION_COUNT,)),
    "candidate_actor_slot": (np.int8, (ACTION_COUNT,)),
    "history_numeric": (np.float16, (4, len(HISTORY_NUMERIC_NAMES))),
    "history_ids": (np.uint16, (4, len(HISTORY_ID_FIELDS))),
    "history_mask": (np.uint8, (4,)),
}

TURN_TARGET_SPECS: dict[str, tuple[Any, tuple[int, ...]]] = {
    "actions": (np.int8, ()),
    "outcomes": (np.int8, ()),
    "decision_counts": (np.int16, ()),
    "turn_indices": (np.int16, ()),
    "rewards": (np.float16, ()),
    "dones": (np.uint8, ()),
    "transition_steps": (np.uint8, ()),
    "previous_actions": (np.int8, ()),
    "previous_rewards": (np.float16, ()),
    "ratings": (np.int16, ()),
}

TRAJECTORY_ARRAY_SPECS: dict[str, tuple[Any, tuple[int, ...]]] = {
    "trajectory_spans": (np.int32, (2,)),
    "opponent_final_ids": (np.uint16, (OPPONENT_FINAL_SLOTS, OPPONENT_FINAL_ID_COUNT)),
}

ALL_COMPACT_ARRAY_SPECS: dict[str, tuple[Any, tuple[int, ...]]] = {
    **TURN_FEATURE_SPECS,
    **TURN_TARGET_SPECS,
    **TRAJECTORY_ARRAY_SPECS,
}


def _spec_bytes_per_row(specs: dict[str, tuple[Any, tuple[int, ...]]]) -> int:
    total = 0
    for dtype, tail in specs.values():
        elements = 1
        for dim in tail:
            elements *= dim
        total += np.dtype(dtype).itemsize * elements
    return total


# Exact interaction-v1 bytes per row (all 12 feature arrays + 4B structured targets).
INTERACTION_V1_FEATURE_BYTES_PER_ROW = _spec_bytes_per_row(INTERACTION_V1_ARRAY_SPECS)
INTERACTION_V1_TARGET_BYTES_PER_ROW = (
    np.dtype(np.int8).itemsize + np.dtype(np.int8).itemsize + np.dtype(np.int16).itemsize
)
INTERACTION_V1_BYTES_PER_ROW = (
    INTERACTION_V1_FEATURE_BYTES_PER_ROW + INTERACTION_V1_TARGET_BYTES_PER_ROW
)
COMPACT_TURN_BYTES_PER_ROW = _spec_bytes_per_row(TURN_FEATURE_SPECS) + _spec_bytes_per_row(
    TURN_TARGET_SPECS
)


def compact_schema_descriptor() -> dict[str, Any]:
    return {
        "schema": COMPACT_CACHE_SCHEMA,
        "interaction_v1_fingerprint": _interaction_v1_schema_fingerprint(),
        "turn_features": {
            name: {"dtype": np.dtype(dtype).name, "tail_shape": list(tail)}
            for name, (dtype, tail) in TURN_FEATURE_SPECS.items()
        },
        "turn_targets": {
            name: {"dtype": np.dtype(dtype).name, "tail_shape": list(tail)}
            for name, (dtype, tail) in TURN_TARGET_SPECS.items()
        },
        "trajectory_arrays": {
            name: {"dtype": np.dtype(dtype).name, "tail_shape": list(tail)}
            for name, (dtype, tail) in TRAJECTORY_ARRAY_SPECS.items()
        },
        "feature_names": {
            "global_numeric": list(GLOBAL_NUMERIC_NAMES),
            "global_ids": [name for name, _ in GLOBAL_ID_FIELDS],
            "pokemon_numeric": list(POKEMON_NUMERIC_NAMES),
            "pokemon_ids": [name for name, _ in POKEMON_ID_FIELDS],
            "state_candidate_numeric": list(STATE_SHARED_NUMERIC_NAMES),
            "state_candidate_ids": list(STATE_SHARED_IDENTITY_NAMES),
            "action_candidate_numeric": list(ACTION_SPECIFIC_NUMERIC_NAMES),
            "action_candidate_ids": list(ACTION_SPECIFIC_IDENTITY_NAMES),
            "candidate_numeric": list(MECHANICS_FEATURE_NAMES),
            "candidate_ids": [name for name, _ in MECHANICS_IDENTITY_FIELDS],
            "history_numeric": list(HISTORY_NUMERIC_NAMES),
            "history_ids": [name for name, _ in HISTORY_ID_FIELDS],
            "opponent_final_ids": [name for name, _ in OPPONENT_FINAL_ID_FIELDS],
        },
        "vocabulary_sizes": dict(sorted(INTERACTION_VOCAB_SIZES.items())),
    }


def compact_schema_fingerprint() -> str:
    payload = json.dumps(
        compact_schema_descriptor(),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


_COMPACT_SCHEMA_FINGERPRINT = compact_schema_fingerprint()


def _to_uint16(values: Any, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.int64)
    if arr.size and (int(arr.min()) < 0 or int(arr.max()) > np.iinfo(np.uint16).max):
        raise ValueError(
            f"Compact ID array {name!r} has out-of-range uint16 values: "
            f"[{int(arr.min())}, {int(arr.max())}]"
        )
    return arr.astype(np.uint16, copy=False)


def _outcome_code(value: Any) -> int:
    if isinstance(value, (int, np.integer)):
        numeric = int(value)
        return 1 if numeric > 0 else -1 if numeric < 0 else 0
    text = str(value or "").upper()
    return 1 if text == "WIN" else -1 if text == "LOSS" else 0


def _clip_float16(value: float) -> np.float16:
    clipped = float(np.clip(float(value), -65504.0, 65504.0))
    return np.float16(clipped)


def extract_compact_turn(
    row: dict[str, Any],
    *,
    verify_invariance: bool = True,
) -> dict[str, np.ndarray]:
    """Extract deduplicated compact turn features and targets from one prepared row."""
    features = build_interaction_features(row)
    return compact_turn_from_interaction_features(
        features,
        row,
        verify_invariance=verify_invariance,
    )


def compact_turn_from_interaction_features(
    features: dict[str, Any],
    row: dict[str, Any],
    *,
    verify_invariance: bool = True,
) -> dict[str, np.ndarray]:
    candidate_numeric = np.asarray(features["candidate_numeric"], dtype=np.float16)
    candidate_ids = _to_uint16(features["candidate_ids"], "candidate_ids")
    candidate_mask = np.asarray(features["candidate_mask"], dtype=np.uint8)
    legal_indices = np.flatnonzero(candidate_mask)
    if legal_indices.size == 0:
        raise ValueError("Cannot pack compact turn with zero legal actions")
    first_legal = int(legal_indices[0])

    state_candidate_numeric = np.ascontiguousarray(
        candidate_numeric[first_legal, STATE_SHARED_NUMERIC_INDICES]
    )
    state_candidate_ids = np.ascontiguousarray(
        candidate_ids[first_legal, STATE_SHARED_IDENTITY_INDICES]
    )

    if verify_invariance:
        if legal_indices.size > 1:
            legal_shared_num = candidate_numeric[legal_indices][:, STATE_SHARED_NUMERIC_INDICES]
            if not np.array_equal(
                legal_shared_num.view(np.uint16),
                np.broadcast_to(
                    state_candidate_numeric.view(np.uint16),
                    legal_shared_num.shape,
                ),
            ):
                mismatched = [
                    STATE_SHARED_NUMERIC_NAMES[idx]
                    for idx in range(STATE_SHARED_NUMERIC_COUNT)
                    if not np.all(
                        legal_shared_num[:, idx].view(np.uint16)
                        == state_candidate_numeric[idx].view(np.uint16)
                    )
                ]
                raise AssertionError(
                    f"State-shared numeric columns varied across legal actions: {mismatched}"
                )
            legal_shared_ids = candidate_ids[legal_indices][:, STATE_SHARED_IDENTITY_INDICES]
            if not np.array_equal(
                legal_shared_ids,
                np.broadcast_to(state_candidate_ids, legal_shared_ids.shape),
            ):
                mismatched = [
                    STATE_SHARED_IDENTITY_NAMES[idx]
                    for idx in range(STATE_SHARED_IDENTITY_COUNT)
                    if not np.all(legal_shared_ids[:, idx] == state_candidate_ids[idx])
                ]
                raise AssertionError(
                    f"State-shared identity columns varied across legal actions: {mismatched}"
                )
        illegal_mask = candidate_mask == 0
        if bool(illegal_mask.any()):
            if bool(np.any(candidate_numeric[illegal_mask].view(np.uint16) != 0)):
                raise AssertionError("Illegal candidate_numeric rows contain non-zero bits")
            if bool(np.any(candidate_ids[illegal_mask] != 0)):
                raise AssertionError("Illegal candidate_ids rows contain non-zero entries")

    action_candidate_numeric = np.ascontiguousarray(
        candidate_numeric[:, ACTION_SPECIFIC_NUMERIC_INDICES]
    )
    action_candidate_ids = np.ascontiguousarray(
        candidate_ids[:, ACTION_SPECIFIC_IDENTITY_INDICES]
    )

    outcome = (
        _outcome_code(row["outcome_code"])
        if "outcome_code" in row and row["outcome_code"] is not None
        else _outcome_code(row.get("outcome"))
    )
    decision_count = min(
        max(int(row.get("battle_decision_count", 1) or 1), 1),
        int(np.iinfo(np.int16).max),
    )
    turn_index = min(
        max(int(row.get("turn_index", 0) or 0), 0),
        int(np.iinfo(np.int16).max),
    )
    transition_steps = min(
        max(int(row.get("transition_steps", 1) or 1), 1),
        int(np.iinfo(np.uint8).max),
    )
    previous_action = int(row.get("previous_action_id", PREVIOUS_ACTION_SENTINEL))
    rating = min(
        max(int(row.get("rating", 0) or 0), 0),
        int(np.iinfo(np.int16).max),
    )

    return {
        "global_numeric": np.asarray(features["global_numeric"], dtype=np.float16),
        "global_ids": _to_uint16(features["global_ids"], "global_ids"),
        "pokemon_numeric": np.asarray(features["pokemon_numeric"], dtype=np.float16),
        "pokemon_ids": _to_uint16(features["pokemon_ids"], "pokemon_ids"),
        "pokemon_mask": np.asarray(features["pokemon_mask"], dtype=np.uint8),
        "state_candidate_numeric": state_candidate_numeric,
        "state_candidate_ids": state_candidate_ids,
        "action_candidate_numeric": action_candidate_numeric,
        "action_candidate_ids": action_candidate_ids,
        "candidate_mask": candidate_mask,
        "candidate_actor_slot": np.asarray(features["candidate_actor_slot"], dtype=np.int8),
        "history_numeric": np.asarray(features["history_numeric"], dtype=np.float16),
        "history_ids": _to_uint16(features["history_ids"], "history_ids"),
        "history_mask": np.asarray(features["history_mask"], dtype=np.uint8),
        "actions": np.int8(int(row["action_id"])),
        "outcomes": np.int8(outcome),
        "decision_counts": np.int16(decision_count),
        "turn_indices": np.int16(turn_index),
        "rewards": _clip_float16(float(row.get("reward", 0.0) or 0.0)),
        "dones": np.uint8(1 if bool(row.get("done", False)) else 0),
        "transition_steps": np.uint8(transition_steps),
        "previous_actions": np.int8(previous_action),
        "previous_rewards": _clip_float16(float(row.get("previous_reward", 0.0) or 0.0)),
        "ratings": np.int16(rating),
    }


def extract_opponent_final_ids(
    rows: Sequence[dict[str, Any]],
    *,
    raw_states: Sequence[dict[str, Any]] | None = None,
) -> np.ndarray:
    """Extract end-of-trajectory revealed opponent IDs [6, 8] without mutating decision rows."""
    if not rows:
        raise ValueError("Cannot extract opponent_final_ids from an empty trajectory")

    # Reconstruct final opponent roster preserving exact slot alignment from rows[-1].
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

    def observe(pokemon: dict[str, Any], *, revealed: bool) -> None:
        key = _pokemon_key(pokemon)
        if not key:
            return
        if key not in opponent_roster:
            opponent_roster[key] = {}
            opponent_order.append(key)
        opponent_roster[key] = _merge_revealed_pokemon(opponent_roster[key], pokemon)
        opponent_roster[key]["present"] = True
        opponent_roster[key]["side"] = "opponent"
        opponent_roster[key]["revealed"] = bool(
            opponent_roster[key].get("revealed", False) or revealed
        )

    # Fold any trailing raw states (including the terminal state states[-1]) so
    # last-turn reveals appear in auxiliary belief targets without leaking into earlier turns.
    if raw_states:
        last_raw_index = int(
            rows[-1].get("raw_state_index", rows[-1].get("turn_index", -1))
        )
        start_index = max(last_raw_index + 1, 0)
        for state in raw_states[start_index:]:
            if not isinstance(state, dict):
                continue
            for preview in state.get("opponent_teampreview") or []:
                pokemon = _preview_pokemon(preview)
                if pokemon is not None:
                    observe(pokemon, revealed=False)
            active_opp = state.get("opponent_active_pokemon")
            if isinstance(active_opp, dict):
                observe(active_opp, revealed=True)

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


def pack_trajectory_rows(
    rows: Sequence[dict[str, Any]],
    *,
    raw_states: Sequence[dict[str, Any]] | None = None,
    verify_invariance: bool = True,
) -> dict[str, np.ndarray]:
    """Pack one trajectory's prepared rows into contiguous compact arrays."""
    if not rows:
        raise ValueError("Cannot pack an empty trajectory")
    turns = [extract_compact_turn(row, verify_invariance=verify_invariance) for row in rows]
    length = len(turns)
    packed: dict[str, np.ndarray] = {}
    for name, (dtype, tail) in (*TURN_FEATURE_SPECS.items(), *TURN_TARGET_SPECS.items()):
        array = np.empty((length, *tail), dtype=dtype)
        for index, turn in enumerate(turns):
            array[index] = turn[name]
        packed[name] = array
    packed["trajectory_spans"] = np.array([[0, length]], dtype=np.int32)
    packed["opponent_final_ids"] = extract_opponent_final_ids(
        rows, raw_states=raw_states
    )[None, ...]
    return packed


def concatenate_compact_chunks(chunks: Sequence[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Concatenate multiple packed compact chunks, shifting trajectory_spans offsets."""
    if not chunks:
        raise ValueError("Cannot concatenate zero compact chunks")
    combined: dict[str, np.ndarray] = {}
    for name in (*TURN_FEATURE_SPECS, *TURN_TARGET_SPECS):
        combined[name] = np.ascontiguousarray(
            np.concatenate([chunk[name] for chunk in chunks], axis=0)
        )
    spans_list: list[np.ndarray] = []
    offset = 0
    for chunk in chunks:
        chunk_rows = int(chunk["actions"].shape[0])
        chunk_spans = np.asarray(chunk["trajectory_spans"], dtype=np.int32)
        spans_list.append(chunk_spans + offset)
        offset += chunk_rows
    combined["trajectory_spans"] = np.ascontiguousarray(np.concatenate(spans_list, axis=0))
    combined["opponent_final_ids"] = np.ascontiguousarray(
        np.concatenate([chunk["opponent_final_ids"] for chunk in chunks], axis=0)
    )
    return combined


def reconstruct_candidate_numeric(
    state_candidate_numeric: np.ndarray,
    action_candidate_numeric: np.ndarray,
    candidate_mask: np.ndarray,
) -> np.ndarray:
    """Losslessly reconstruct full [..., 13, 207] float16 candidate_numeric."""
    state_arr = np.asarray(state_candidate_numeric, dtype=np.float16)
    action_arr = np.asarray(action_candidate_numeric, dtype=np.float16)
    mask = np.asarray(candidate_mask, dtype=np.bool_)
    lead = state_arr.shape[:-1]
    out = np.zeros((*lead, ACTION_COUNT, MECHANICS_FEATURE_COUNT), dtype=np.float16)
    if state_arr.ndim == 1:
        legal = np.flatnonzero(mask)
        if legal.size:
            out[np.ix_(legal, STATE_SHARED_NUMERIC_INDICES)] = state_arr
            out[np.ix_(legal, ACTION_SPECIFIC_NUMERIC_INDICES)] = action_arr[legal]
        return out
    shared = np.broadcast_to(
        state_arr[..., None, :],
        (*lead, ACTION_COUNT, STATE_SHARED_NUMERIC_COUNT),
    )
    out[..., STATE_SHARED_NUMERIC_INDICES] = np.where(mask[..., None], shared, np.float16(0.0))
    out[..., ACTION_SPECIFIC_NUMERIC_INDICES] = np.where(
        mask[..., None], action_arr, np.float16(0.0)
    )
    return out


def reconstruct_candidate_ids(
    state_candidate_ids: np.ndarray,
    action_candidate_ids: np.ndarray,
    candidate_mask: np.ndarray,
    *,
    dtype: Any = np.uint32,
) -> np.ndarray:
    """Losslessly reconstruct full [..., 13, 32] candidate_ids (default uint32)."""
    target_dtype = np.dtype(dtype)
    state_arr = np.asarray(state_candidate_ids, dtype=target_dtype)
    action_arr = np.asarray(action_candidate_ids, dtype=target_dtype)
    mask = np.asarray(candidate_mask, dtype=np.bool_)
    lead = state_arr.shape[:-1]
    out = np.zeros((*lead, ACTION_COUNT, MECHANICS_IDENTITY_COUNT), dtype=target_dtype)
    if state_arr.ndim == 1:
        legal = np.flatnonzero(mask)
        if legal.size:
            out[np.ix_(legal, STATE_SHARED_IDENTITY_INDICES)] = state_arr
            out[np.ix_(legal, ACTION_SPECIFIC_IDENTITY_INDICES)] = action_arr[legal]
        return out
    shared = np.broadcast_to(
        state_arr[..., None, :],
        (*lead, ACTION_COUNT, STATE_SHARED_IDENTITY_COUNT),
    )
    zero = target_dtype.type(0)
    out[..., STATE_SHARED_IDENTITY_INDICES] = np.where(mask[..., None], shared, zero)
    out[..., ACTION_SPECIFIC_IDENTITY_INDICES] = np.where(mask[..., None], action_arr, zero)
    return out


def reconstruct_interaction_row(compact: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Reconstruct one exact interaction-v1 feature dict from compact turn arrays."""
    mask = np.asarray(compact["candidate_mask"], dtype=np.uint8).copy()
    return {
        "global_numeric": np.asarray(compact["global_numeric"], dtype=np.float16).copy(),
        "global_ids": np.asarray(compact["global_ids"], dtype=np.uint32),
        "pokemon_numeric": np.asarray(compact["pokemon_numeric"], dtype=np.float16).copy(),
        "pokemon_ids": np.asarray(compact["pokemon_ids"], dtype=np.uint32),
        "pokemon_mask": np.asarray(compact["pokemon_mask"], dtype=np.uint8).copy(),
        "candidate_numeric": reconstruct_candidate_numeric(
            compact["state_candidate_numeric"],
            compact["action_candidate_numeric"],
            mask,
        ),
        "candidate_ids": reconstruct_candidate_ids(
            compact["state_candidate_ids"],
            compact["action_candidate_ids"],
            mask,
            dtype=np.uint32,
        ),
        "candidate_mask": mask,
        "candidate_actor_slot": np.asarray(
            compact["candidate_actor_slot"], dtype=np.int8
        ).copy(),
        "history_numeric": np.asarray(compact["history_numeric"], dtype=np.float16).copy(),
        "history_ids": np.asarray(compact["history_ids"], dtype=np.uint32),
        "history_mask": np.asarray(compact["history_mask"], dtype=np.uint8).copy(),
    }


def reconstruct_interaction_batch(compact: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Vectorized lossless reconstruction of batched compact arrays into interaction-v1."""
    mask = np.asarray(compact["candidate_mask"], dtype=np.uint8)
    return {
        "global_numeric": np.asarray(compact["global_numeric"], dtype=np.float16),
        "global_ids": np.asarray(compact["global_ids"], dtype=np.uint32),
        "pokemon_numeric": np.asarray(compact["pokemon_numeric"], dtype=np.float16),
        "pokemon_ids": np.asarray(compact["pokemon_ids"], dtype=np.uint32),
        "pokemon_mask": np.asarray(compact["pokemon_mask"], dtype=np.uint8),
        "candidate_numeric": reconstruct_candidate_numeric(
            compact["state_candidate_numeric"],
            compact["action_candidate_numeric"],
            mask,
        ),
        "candidate_ids": reconstruct_candidate_ids(
            compact["state_candidate_ids"],
            compact["action_candidate_ids"],
            mask,
            dtype=np.uint32,
        ),
        "candidate_mask": mask,
        "candidate_actor_slot": np.asarray(compact["candidate_actor_slot"], dtype=np.int8),
        "history_numeric": np.asarray(compact["history_numeric"], dtype=np.float16),
        "history_ids": np.asarray(compact["history_ids"], dtype=np.uint32),
        "history_mask": np.asarray(compact["history_mask"], dtype=np.uint8),
    }


def _validate_compact_arrays(arrays: dict[str, np.ndarray]) -> tuple[int, int]:
    missing = sorted(set(ALL_COMPACT_ARRAY_SPECS).difference(arrays))
    if missing:
        raise ValueError(f"Compact shard is missing arrays: {', '.join(missing)}")
    rows = int(arrays["actions"].shape[0])
    trajectories = int(arrays["trajectory_spans"].shape[0])
    if rows <= 0 or trajectories <= 0:
        raise ValueError("Compact shard must contain at least one row and one trajectory")
    for name, (dtype, tail) in (*TURN_FEATURE_SPECS.items(), *TURN_TARGET_SPECS.items()):
        arr = arrays[name]
        if arr.dtype != np.dtype(dtype) or tuple(arr.shape) != (rows, *tail):
            raise ValueError(
                f"Compact array {name!r} expected {(rows, *tail)} {np.dtype(dtype).name}, "
                f"got {tuple(arr.shape)} {arr.dtype.name}"
            )
    for name, (dtype, tail) in TRAJECTORY_ARRAY_SPECS.items():
        arr = arrays[name]
        if arr.dtype != np.dtype(dtype) or tuple(arr.shape) != (trajectories, *tail):
            raise ValueError(
                f"Compact trajectory array {name!r} expected "
                f"{(trajectories, *tail)} {np.dtype(dtype).name}, "
                f"got {tuple(arr.shape)} {arr.dtype.name}"
            )
    spans = arrays["trajectory_spans"]
    if int(spans[0, 0]) != 0 or int(spans[-1, 1]) != rows:
        raise ValueError("trajectory_spans must cover [0, rows) contiguously")
    if bool(np.any(spans[:, 1] <= spans[:, 0])):
        raise ValueError("trajectory_spans contains an empty or inverted span")
    if trajectories > 1 and bool(np.any(spans[1:, 0] != spans[:-1, 1])):
        raise ValueError("trajectory_spans must be contiguous with no gaps or overlaps")
    return rows, trajectories


def write_compact_shard(
    destination: str | Path,
    arrays: dict[str, np.ndarray],
    *,
    reward_gamma: float = 0.99,
    compression_level: int = 3,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically write one LZ4-compressed compact-trajectory-v1 binary shard."""
    path = Path(destination)
    normalized: dict[str, np.ndarray] = {}
    for name, (dtype, _tail) in ALL_COMPACT_ARRAY_SPECS.items():
        if name not in arrays:
            raise ValueError(f"Missing compact array: {name}")
        target_dtype = np.dtype(dtype).newbyteorder("<")
        normalized[name] = np.ascontiguousarray(arrays[name], dtype=target_dtype)
    rows, trajectories = _validate_compact_arrays(normalized)

    array_headers: dict[str, dict[str, Any]] = {}
    chunks: list[bytes] = []
    offset = 0
    for name in ALL_COMPACT_ARRAY_SPECS:
        arr = normalized[name]
        pad = (-offset) % _ARRAY_ALIGNMENT
        if pad:
            chunks.append(b"\x00" * pad)
            offset += pad
        raw_view = memoryview(arr).cast("B")
        nbytes = len(raw_view)
        array_headers[name] = {
            "dtype": np.dtype(arr.dtype).name,
            "shape": list(arr.shape),
            "offset": offset,
            "nbytes": nbytes,
        }
        chunks.append(raw_view.tobytes())
        offset += nbytes

    raw_payload = b"".join(chunks)
    raw_bytes = len(raw_payload)
    compressed_payload = lz4.frame.compress(
        raw_payload,
        compression_level=compression_level,
    )
    spans = normalized["trajectory_spans"]
    trajectory_lengths = [int(end - start) for start, end in spans.tolist()]

    header: dict[str, Any] = {
        "schema": COMPACT_CACHE_SCHEMA,
        "schema_fingerprint": _COMPACT_SCHEMA_FINGERPRINT,
        "rows": rows,
        "trajectories": trajectories,
        "reward_gamma": float(reward_gamma),
        "raw_bytes": raw_bytes,
        "interaction_v1_equivalent_bytes": rows * INTERACTION_V1_BYTES_PER_ROW,
        "trajectory_lengths": trajectory_lengths,
        "arrays": array_headers,
    }
    if metadata:
        header["metadata"] = dict(metadata)

    header_bytes = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    prefix = _HEADER_PREFIX_STRUCT.pack(COMPACT_SHARD_MAGIC, len(header_bytes))

    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    try:
        with partial.open("wb") as stream:
            stream.write(prefix)
            stream.write(header_bytes)
            stream.write(compressed_payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(partial, path)
    except BaseException:
        if partial.exists():
            partial.unlink()
        raise

    compressed_bytes = path.stat().st_size
    return {
        **header,
        "path": str(path),
        "compressed_bytes": compressed_bytes,
        "payload_compressed_bytes": len(compressed_payload),
    }


def read_compact_shard_header(
    path: str | Path,
    *,
    validate_fingerprint: bool = True,
) -> tuple[dict[str, Any], int]:
    """Read and validate the JSON header of a .ptc.lz4 shard without decompressing payload."""
    shard_path = Path(path)
    with shard_path.open("rb") as stream:
        prefix = stream.read(_HEADER_PREFIX_STRUCT.size)
        if len(prefix) != _HEADER_PREFIX_STRUCT.size:
            raise ValueError(f"Truncated compact shard header: {shard_path}")
        magic, header_length = _HEADER_PREFIX_STRUCT.unpack(prefix)
        if magic != COMPACT_SHARD_MAGIC:
            raise ValueError(f"Invalid compact shard magic in {shard_path}: {magic!r}")
        header_bytes = stream.read(header_length)
        if len(header_bytes) != header_length:
            raise ValueError(f"Truncated compact shard JSON header: {shard_path}")
    header = json.loads(header_bytes.decode("utf-8"))
    if header.get("schema") != COMPACT_CACHE_SCHEMA:
        raise ValueError(
            f"Unsupported compact shard schema in {shard_path}: {header.get('schema')!r}"
        )
    if validate_fingerprint and header.get("schema_fingerprint") != _COMPACT_SCHEMA_FINGERPRINT:
        raise ValueError(
            f"Compact shard schema fingerprint mismatch in {shard_path}; "
            "rebuild the cache with this version of the codebase"
        )
    payload_offset = _HEADER_PREFIX_STRUCT.size + header_length
    return header, payload_offset


class CompactShardReader:
    """Lazy reader for one .ptc.lz4 shard: parses header immediately, decompresses on demand."""

    def __init__(self, path: str | Path, *, validate_fingerprint: bool = True) -> None:
        self.path = Path(path)
        self.header, self.payload_offset = read_compact_shard_header(
            self.path, validate_fingerprint=validate_fingerprint
        )
        self.rows = int(self.header["rows"])
        self.trajectories = int(self.header["trajectories"])
        self.raw_bytes = int(self.header["raw_bytes"])
        self.interaction_v1_equivalent_bytes = int(
            self.header["interaction_v1_equivalent_bytes"]
        )
        self.compressed_bytes = self.path.stat().st_size

    def trajectory_spans_from_header(self) -> list[tuple[int, int]]:
        lengths = self.header.get("trajectory_lengths")
        if isinstance(lengths, list) and len(lengths) == self.trajectories:
            spans: list[tuple[int, int]] = []
            cursor = 0
            for length in lengths:
                end = cursor + int(length)
                spans.append((cursor, end))
                cursor = end
            if cursor == self.rows:
                return spans
        arrays = self.read_arrays()
        return [(int(start), int(end)) for start, end in arrays["trajectory_spans"].tolist()]

    def read_arrays(self) -> dict[str, np.ndarray]:
        with self.path.open("rb") as stream:
            stream.seek(self.payload_offset)
            compressed = stream.read()
        raw = lz4.frame.decompress(compressed)
        if len(raw) != self.raw_bytes:
            raise ValueError(
                f"Decompressed payload size mismatch in {self.path}: "
                f"expected {self.raw_bytes}, got {len(raw)}"
            )
        arrays: dict[str, np.ndarray] = {}
        for name, spec in self.header["arrays"].items():
            dtype = np.dtype(spec["dtype"]).newbyteorder("<")
            shape = tuple(int(dim) for dim in spec["shape"])
            offset = int(spec["offset"])
            nbytes = int(spec["nbytes"])
            count = nbytes // dtype.itemsize
            arrays[name] = np.frombuffer(
                raw, dtype=dtype, count=count, offset=offset
            ).reshape(shape)
        return arrays


def is_compact_cache_dir(path: str | Path) -> bool:
    """Detect whether a directory or file is a compact-trajectory-v1 cache."""
    target = Path(path)
    if target.is_file() and target.name.endswith(COMPACT_SHARD_SUFFIX):
        return True
    if not target.is_dir():
        return False
    manifest_path = target / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("schema") == COMPACT_CACHE_SCHEMA:
                return True
        except (OSError, ValueError, json.JSONDecodeError):
            pass
    if any(target.glob(f"*{COMPACT_SHARD_SUFFIX}")):
        return True
    return any(
        (target / split).is_dir() and any((target / split).glob(f"*{COMPACT_SHARD_SUFFIX}"))
        for split in ("train", "validation", "test")
    )


def discover_compact_shards(
    cache_dir: str | Path,
    split: str | None = None,
) -> list[Path]:
    """Locate sorted .ptc.lz4 shard files for a cache root or split."""
    root = Path(cache_dir)
    if root.is_file():
        if not root.name.endswith(COMPACT_SHARD_SUFFIX):
            raise ValueError(f"Expected a {COMPACT_SHARD_SUFFIX} file, got {root}")
        return [root]
    if not root.is_dir():
        raise FileNotFoundError(f"Compact cache directory does not exist: {root}")

    manifest_path = root / "manifest.json"
    if split is not None and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema") != COMPACT_CACHE_SCHEMA:
            raise ValueError(
                f"Expected compact cache schema {COMPACT_CACHE_SCHEMA!r}, "
                f"found {manifest.get('schema')!r}"
            )
        if manifest.get("status") not in {None, "complete"}:
            raise ValueError(
                f"Compact cache manifest is not complete (status={manifest.get('status')!r})"
            )
        if (
            "schema_fingerprint" in manifest
            and manifest["schema_fingerprint"] != _COMPACT_SCHEMA_FINGERPRINT
        ):
            raise ValueError("Compact cache manifest schema fingerprint does not match this code")
        manifest_paths = [
            root / shard["files"][split]
            for shard in manifest.get("shards", [])
            if split in (shard.get("files") or {})
        ]
        if manifest_paths:
            return manifest_paths

    search_dir = root / split if split is not None else root
    if not search_dir.is_dir():
        raise FileNotFoundError(f"Compact cache split directory is missing: {search_dir}")
    paths = sorted(search_dir.glob(f"*{COMPACT_SHARD_SUFFIX}"))
    if not paths:
        raise ValueError(f"No {COMPACT_SHARD_SUFFIX} shards found under {search_dir}")
    return paths


class _ShardLRUCache:
    def __init__(self, max_cached_shards: int = 2) -> None:
        if max_cached_shards <= 0:
            raise ValueError("max_cached_shards must be positive")
        self.max_cached_shards = max_cached_shards
        self._entries: OrderedDict[Any, dict[str, np.ndarray]] = OrderedDict()

    def get(self, shard_key: Any, reader: CompactShardReader) -> dict[str, np.ndarray]:
        cached = self._entries.get(shard_key)
        if cached is not None:
            self._entries.move_to_end(shard_key)
            return cached
        arrays = reader.read_arrays()
        self._entries[shard_key] = arrays
        while len(self._entries) > self.max_cached_shards:
            self._entries.popitem(last=False)
        return arrays

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


class CompactTurnDataset(Dataset[dict[str, Any]]):
    """Memory-safe single-turn PyTorch dataset backed by LZ4 compact shards."""

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        split: str | None = None,
        *,
        shard_paths: Sequence[str | Path] | None = None,
        max_cached_shards: int = 2,
        reconstruct: bool = True,
        validate_fingerprint: bool = True,
    ) -> None:
        if shard_paths is not None:
            resolved_paths = [Path(path) for path in shard_paths]
        elif cache_dir is not None:
            resolved_paths = discover_compact_shards(cache_dir, split)
        else:
            raise ValueError("Provide either cache_dir or shard_paths")
        if not resolved_paths:
            raise ValueError("CompactTurnDataset requires at least one shard")

        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.split = split
        self.reconstruct = reconstruct
        self.max_cached_shards = max_cached_shards
        self.readers = [
            CompactShardReader(path, validate_fingerprint=validate_fingerprint)
            for path in resolved_paths
        ]
        self.shard_ranges: list[tuple[int, int]] = []
        self.shard_starts: list[int] = []
        self.shard_ends: list[int] = []
        cursor = 0
        for reader in self.readers:
            end = cursor + reader.rows
            self.shard_ranges.append((cursor, end))
            self.shard_starts.append(cursor)
            self.shard_ends.append(end)
            cursor = end
        self._total_rows = cursor
        self._cache = _ShardLRUCache(max_cached_shards=max_cached_shards)

    def __len__(self) -> int:
        return self._total_rows

    def _load_shard(self, shard_index: int) -> dict[str, np.ndarray]:
        return self._cache.get(shard_index, self.readers[shard_index])

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0 or index >= self._total_rows:
            raise IndexError(f"Index {index} out of range for dataset of size {self._total_rows}")
        shard_index = bisect.bisect_right(self.shard_ends, index)
        local_index = index - self.shard_starts[shard_index]
        arrays = self._load_shard(shard_index)

        # Copy slices out of the decompressed shard buffer so batches never pin the full shard.
        compact_slice = {
            name: np.array(arrays[name][local_index], copy=True) for name in TURN_FEATURE_SPECS
        }
        item: dict[str, Any] = {
            "action_id": int(arrays["actions"][local_index]),
            "outcome_code": int(arrays["outcomes"][local_index]),
            "battle_decision_count": int(arrays["decision_counts"][local_index]),
            "turn_index": int(arrays["turn_indices"][local_index]),
            "reward": float(arrays["rewards"][local_index]),
            "done": bool(arrays["dones"][local_index]),
            "transition_steps": int(arrays["transition_steps"][local_index]),
            "previous_action_id": int(arrays["previous_actions"][local_index]),
            "previous_reward": float(arrays["previous_rewards"][local_index]),
            "rating": int(arrays["ratings"][local_index]),
        }
        if self.reconstruct:
            item["_interaction_features"] = reconstruct_interaction_row(compact_slice)
        else:
            item["_compact_features"] = compact_slice
        return item

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_cache"] = _ShardLRUCache(max_cached_shards=self.max_cached_shards)
        return state


def _extract_keyed_shard_groups(
    dataset: Dataset[Any],
    *,
    offset: int = 0,
    next_dataset_index: int = 0,
) -> tuple[list[tuple[tuple[int, int], tuple[int, int] | list[int]]], int]:
    """Return ``[((dataset_index, shard_index), range_or_indices), ...]``."""
    if isinstance(dataset, (CompactTurnDataset, CompactSequenceDataset)):
        ds_idx = next_dataset_index
        groups: list[tuple[tuple[int, int], tuple[int, int] | list[int]]] = [
            ((ds_idx, shard_idx), (start + offset, end + offset))
            for shard_idx, (start, end) in enumerate(dataset.shard_ranges)
            if end > start
        ]
        return groups, ds_idx + 1
    if isinstance(dataset, MultiSourceCompactSequenceDataset):
        groups = []
        cursor = offset
        ds_idx = next_dataset_index
        for sub_dataset in dataset.datasets:
            sub_groups, ds_idx = _extract_keyed_shard_groups(
                sub_dataset,
                offset=cursor,
                next_dataset_index=ds_idx,
            )
            groups.extend(sub_groups)
            cursor += len(sub_dataset)
        return groups, ds_idx
    if isinstance(dataset, ConcatDataset):
        groups = []
        cursor = offset
        ds_idx = next_dataset_index
        for sub_dataset in dataset.datasets:
            sub_groups, ds_idx = _extract_keyed_shard_groups(
                sub_dataset,
                offset=cursor,
                next_dataset_index=ds_idx,
            )
            groups.extend(sub_groups)
            cursor += len(sub_dataset)  # type: ignore[arg-type]
        return groups, ds_idx
    if isinstance(dataset, Subset):
        inner = dataset.dataset
        indices = list(dataset.indices)
        if not indices:
            return [], next_dataset_index + 1
        inner_groups, next_ds_idx = _extract_keyed_shard_groups(
            inner,
            offset=0,
            next_dataset_index=next_dataset_index,
        )
        range_ends: list[int] = []
        range_keys: list[tuple[int, int]] = []
        all_ranges = True
        expected_start = 0
        for key, group in inner_groups:
            if isinstance(group, tuple) and group[0] == expected_start:
                range_ends.append(group[1])
                range_keys.append(key)
                expected_start = group[1]
            else:
                all_ranges = False
                break
        grouped: dict[tuple[int, int], list[int]] = {}
        if all_ranges and range_ends:
            for outer_position, inner_index in enumerate(indices):
                pos = bisect.bisect_right(range_ends, inner_index)
                key = range_keys[pos]
                grouped.setdefault(key, []).append(offset + outer_position)
        else:
            index_to_key: dict[int, tuple[int, int]] = {}
            for key, group in inner_groups:
                seq = range(group[0], group[1]) if isinstance(group, tuple) else group
                for idx in seq:
                    index_to_key[idx] = key
            for outer_position, inner_index in enumerate(indices):
                key = index_to_key[inner_index]
                grouped.setdefault(key, []).append(offset + outer_position)
        return [(key, grouped[key]) for key in sorted(grouped)], next_ds_idx
    length = len(dataset)  # type: ignore[arg-type]
    if length > 0:
        return [((next_dataset_index, 0), (offset, offset + length))], next_dataset_index + 1
    return [], next_dataset_index + 1


def extract_shard_groups(
    dataset: Dataset[Any],
    *,
    offset: int = 0,
) -> list[tuple[int, int] | list[int]]:
    """Extract contiguous or explicit index groups aligned to underlying compact shards."""
    keyed, _ = _extract_keyed_shard_groups(dataset, offset=offset)
    return [group for _, group in keyed]


class ShardGroupedBatchSampler(Sampler[list[int]]):
    """Yield shuffled batches with shard-level locality to avoid LZ4 cache thrashing."""

    def __init__(
        self,
        source: Dataset[Any] | Sequence[tuple[int, int] | Sequence[int]],
        batch_size: int,
        *,
        shuffle: bool = True,
        shard_window: int = 1,
        drop_last: bool = False,
        seed: int = 42,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if shard_window <= 0:
            raise ValueError("shard_window must be positive")
        if isinstance(source, Dataset):
            raw_groups = extract_shard_groups(source)
        else:
            raw_groups = list(source)
        self.groups: list[tuple[int, int] | list[int]] = []
        total = 0
        for group in raw_groups:
            if (
                isinstance(group, tuple)
                and len(group) == 2
                and isinstance(group[0], int)
                and isinstance(group[1], int)
            ):
                start, end = group
                if end > start:
                    self.groups.append((start, end))
                    total += end - start
            else:
                items = [int(value) for value in group]
                if items:
                    self.groups.append(items)
                    total += len(items)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.shard_window = shard_window
        self.drop_last = drop_last
        self.seed = seed
        self._total_items = total
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def __len__(self) -> int:
        if self._total_items == 0:
            return 0
        if self.drop_last:
            return self._total_items // self.batch_size
        return (self._total_items + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        if self._total_items == 0:
            return
        rng = random.Random(self.seed + self._epoch)
        self._epoch += 1
        order = list(range(len(self.groups)))
        if self.shuffle:
            rng.shuffle(order)

        carryover: list[int] = []
        for window_start in range(0, len(order), self.shard_window):
            window_indices: list[int] = []
            for group_id in order[window_start : window_start + self.shard_window]:
                group = self.groups[group_id]
                if isinstance(group, tuple):
                    window_indices.extend(range(group[0], group[1]))
                else:
                    window_indices.extend(group)
            if self.shuffle:
                rng.shuffle(window_indices)
            if carryover:
                combined = carryover + window_indices
                carryover = []
            else:
                combined = window_indices
            cursor = 0
            limit = len(combined)
            while cursor + self.batch_size <= limit:
                yield combined[cursor : cursor + self.batch_size]
                cursor += self.batch_size
            if cursor < limit:
                carryover = combined[cursor:]
        if carryover and not self.drop_last:
            yield carryover


class ShardGroupedSequenceSampler(Sampler[Any]):
    """Group sequence windows by (dataset_index, shard_index) to prevent LZ4 cache thrashing.

    When ``batch_size`` is None (default), yields individual window indices (``Sampler[int]``)
    for ``DataLoader(dataset, batch_size=B, sampler=sampler)``. When ``batch_size`` is set,
    yields batches of indices (``Sampler[list[int]]``) for ``DataLoader(dataset, batch_sampler=sampler)``.
    """

    def __init__(
        self,
        dataset: Dataset[Any],
        batch_size: int | None = None,
        *,
        shuffle: bool = True,
        shard_window: int = 2,
        drop_last: bool = False,
        seed: int = 42,
    ) -> None:
        if batch_size is not None and batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if shard_window <= 0:
            raise ValueError("shard_window must be positive")
        keyed_groups, _ = _extract_keyed_shard_groups(dataset)
        self.shard_keys: list[tuple[int, int]] = []
        self.groups: list[tuple[int, int] | list[int]] = []
        total = 0
        for key, group in keyed_groups:
            if isinstance(group, tuple):
                start, end = group
                if end > start:
                    self.shard_keys.append(key)
                    self.groups.append((start, end))
                    total += end - start
            elif group:
                items = [int(value) for value in group]
                self.shard_keys.append(key)
                self.groups.append(items)
                total += len(items)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.shard_window = shard_window
        self.drop_last = drop_last
        self.seed = seed
        self._total_items = total
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def __len__(self) -> int:
        if self._total_items == 0:
            return 0
        if self.batch_size is None:
            return self._total_items
        if self.drop_last:
            return self._total_items // self.batch_size
        return (self._total_items + self.batch_size - 1) // self.batch_size

    def _iter_indices(self) -> Iterator[int]:
        if self._total_items == 0:
            return
        rng = random.Random(self.seed + self._epoch)
        self._epoch += 1
        order = list(range(len(self.groups)))
        if self.shuffle:
            rng.shuffle(order)
        for window_start in range(0, len(order), self.shard_window):
            window_indices: list[int] = []
            for group_id in order[window_start : window_start + self.shard_window]:
                group = self.groups[group_id]
                if isinstance(group, tuple):
                    window_indices.extend(range(group[0], group[1]))
                else:
                    window_indices.extend(group)
            if self.shuffle:
                rng.shuffle(window_indices)
            yield from window_indices

    def __iter__(self) -> Iterator[Any]:
        if self.batch_size is None:
            yield from self._iter_indices()
            return
        batch: list[int] = []
        for idx in self._iter_indices():
            batch.append(idx)
            if len(batch) == self.batch_size:
                yield batch
                batch = []
        if batch and not self.drop_last:
            yield batch


class CompactSequenceDataset(Dataset[dict[str, torch.Tensor]]):
    """Full-battle sequence window dataset with burn-in, TD lookahead, and belief targets."""

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        split: str | None = None,
        *,
        shard_paths: Sequence[str | Path] | None = None,
        sequence_length: int = 64,
        burn_in: int = 16,
        max_cached_shards: int = 2,
        validate_fingerprint: bool = True,
        actor_weight: float = 1.0,
        source_name: str = "",
        max_trajectories: int | None = None,
        max_windows: int | None = None,
    ) -> None:
        if sequence_length <= 0 or burn_in < 0:
            raise ValueError("sequence_length must be positive and burn_in non-negative")
        if actor_weight < 0.0:
            raise ValueError("actor_weight must be non-negative")
        if max_trajectories is not None and max_trajectories <= 0:
            raise ValueError("max_trajectories must be positive")
        if max_windows is not None and max_windows <= 0:
            raise ValueError("max_windows must be positive")
        if shard_paths is not None:
            resolved_paths = [Path(path) for path in shard_paths]
        elif cache_dir is not None:
            resolved_paths = discover_compact_shards(cache_dir, split)
        else:
            raise ValueError("Provide either cache_dir or shard_paths")
        if not resolved_paths:
            raise ValueError("CompactSequenceDataset requires at least one shard")

        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.split = split
        self.sequence_length = sequence_length
        self.burn_in = burn_in
        self.max_cached_shards = max_cached_shards
        self.actor_weight = float(actor_weight)
        self.source_name = str(source_name)
        self.max_trajectories = max_trajectories
        self.max_windows = max_windows
        self.readers = [
            CompactShardReader(path, validate_fingerprint=validate_fingerprint)
            for path in resolved_paths
        ]
        # (shard_index, traj_index, span_start, window_start, train_start, train_end, fetch_end, span_end)
        self.windows: list[tuple[int, int, int, int, int, int, int, int]] = []
        self.shard_ranges: list[tuple[int, int]] = []
        self.shard_starts: list[int] = []
        self.shard_ends: list[int] = []

        total_trajectories = 0
        stop = False
        for shard_index, reader in enumerate(self.readers):
            shard_window_start = len(self.windows)
            if not stop:
                spans = reader.trajectory_spans_from_header()
                for traj_index, (start, end) in enumerate(spans):
                    if max_trajectories is not None and total_trajectories >= max_trajectories:
                        stop = True
                        break
                    if end <= start:
                        raise ValueError(f"Empty trajectory span in {reader.path}")
                    train_start = start
                    traj_had_window = False
                    while train_start < end:
                        if max_windows is not None and len(self.windows) >= max_windows:
                            stop = True
                            break
                        train_end = min(train_start + sequence_length, end)
                        window_start = max(start, train_start - burn_in)
                        fetch_end = min(train_end + 1, end)
                        self.windows.append(
                            (
                                shard_index,
                                traj_index,
                                start,
                                window_start,
                                train_start,
                                train_end,
                                fetch_end,
                                end,
                            )
                        )
                        traj_had_window = True
                        train_start = train_end
                    if traj_had_window:
                        total_trajectories += 1
                    if stop:
                        break
            shard_window_end = len(self.windows)
            self.shard_ranges.append((shard_window_start, shard_window_end))
            self.shard_starts.append(shard_window_start)
            self.shard_ends.append(shard_window_end)
        self.trajectory_count = total_trajectories
        self._cache = _ShardLRUCache(max_cached_shards=max_cached_shards)

    def __len__(self) -> int:
        return len(self.windows)

    def _get_window(
        self,
        index: int,
        *,
        cache: _ShardLRUCache | None = None,
        cache_key_prefix: int | None = None,
        actor_weight_override: float | None = None,
    ) -> dict[str, torch.Tensor]:
        if index < 0 or index >= len(self.windows):
            raise IndexError(
                f"Window index {index} out of range for dataset of size {len(self.windows)}"
            )
        (
            shard_index,
            traj_index,
            span_start,
            window_start,
            train_start,
            train_end,
            fetch_end,
            span_end,
        ) = self.windows[index]
        active_cache = self._cache if cache is None else cache
        cache_key: Any = (
            shard_index if cache_key_prefix is None else (cache_key_prefix, shard_index)
        )
        arrays = active_cache.get(cache_key, self.readers[shard_index])
        length = fetch_end - window_start

        loss_mask = np.zeros(length, dtype=np.bool_)
        loss_mask[train_start - window_start : train_end - window_start] = True
        indices = np.arange(window_start, fetch_end)
        has_next = indices + 1 < span_end
        weight = self.actor_weight if actor_weight_override is None else float(actor_weight_override)

        def slice_tensor(name: str, dtype: torch.dtype) -> torch.Tensor:
            return torch.tensor(np.array(arrays[name][window_start:fetch_end]), dtype=dtype)

        return {
            "global_numeric": slice_tensor("global_numeric", torch.float32),
            "global_ids": slice_tensor("global_ids", torch.long),
            "pokemon_numeric": slice_tensor("pokemon_numeric", torch.float32),
            "pokemon_ids": slice_tensor("pokemon_ids", torch.long),
            "pokemon_mask": slice_tensor("pokemon_mask", torch.bool),
            "state_candidate_numeric": slice_tensor("state_candidate_numeric", torch.float32),
            "state_candidate_ids": slice_tensor("state_candidate_ids", torch.long),
            "action_candidate_numeric": slice_tensor("action_candidate_numeric", torch.float32),
            "action_candidate_ids": slice_tensor("action_candidate_ids", torch.long),
            "candidate_mask": slice_tensor("candidate_mask", torch.bool),
            "candidate_actor_slot": slice_tensor("candidate_actor_slot", torch.long),
            "history_numeric": slice_tensor("history_numeric", torch.float32),
            "history_ids": slice_tensor("history_ids", torch.long),
            "history_mask": slice_tensor("history_mask", torch.bool),
            "actions": slice_tensor("actions", torch.long),
            "outcomes": slice_tensor("outcomes", torch.float32),
            "decision_counts": slice_tensor("decision_counts", torch.long),
            "turn_indices": slice_tensor("turn_indices", torch.long),
            "rewards": slice_tensor("rewards", torch.float32),
            "dones": slice_tensor("dones", torch.bool),
            "transition_steps": slice_tensor("transition_steps", torch.float32),
            "previous_actions": slice_tensor("previous_actions", torch.long),
            "previous_rewards": slice_tensor("previous_rewards", torch.float32),
            "ratings": slice_tensor("ratings", torch.long),
            "sequence_mask": torch.ones(length, dtype=torch.bool),
            "loss_mask": torch.tensor(loss_mask, dtype=torch.bool),
            "has_next": torch.tensor(has_next, dtype=torch.bool),
            "opponent_final_ids": torch.tensor(
                np.array(arrays["opponent_final_ids"][traj_index]), dtype=torch.long
            ),
            "is_trajectory_start": torch.tensor(window_start == span_start, dtype=torch.bool),
            "actor_weight": torch.tensor(weight, dtype=torch.float32),
        }

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self._get_window(index)

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_cache"] = _ShardLRUCache(max_cached_shards=self.max_cached_shards)
        return state


class MultiSourceCompactSequenceDataset(Dataset[dict[str, torch.Tensor]]):
    """Combine multiple CompactSequenceDatasets with per-source actor weights and shared shard LRU."""

    def __init__(
        self,
        datasets: Sequence[CompactSequenceDataset],
        *,
        actor_weights: Sequence[float] | None = None,
        source_names: Sequence[str] | None = None,
        max_cached_shards: int = 2,
    ) -> None:
        if not datasets:
            raise ValueError("MultiSourceCompactSequenceDataset requires at least one dataset")
        if any(not isinstance(ds, CompactSequenceDataset) for ds in datasets):
            raise TypeError(
                "MultiSourceCompactSequenceDataset elements must be CompactSequenceDataset instances"
            )
        if actor_weights is not None:
            if len(actor_weights) != len(datasets):
                raise ValueError("actor_weights must match the number of datasets")
            if any(float(weight) < 0.0 for weight in actor_weights):
                raise ValueError("actor_weights must be non-negative")
            resolved_weights = [float(weight) for weight in actor_weights]
        else:
            resolved_weights = [ds.actor_weight for ds in datasets]
        if source_names is not None:
            if len(source_names) != len(datasets):
                raise ValueError("source_names must match the number of datasets")
            resolved_names = [str(name) for name in source_names]
        else:
            resolved_names = [
                ds.source_name or f"source-{index}" for index, ds in enumerate(datasets)
            ]

        self.datasets = list(datasets)
        self.actor_weights = resolved_weights
        self.source_names = resolved_names
        self.max_cached_shards = max_cached_shards
        self.dataset_starts: list[int] = []
        self.dataset_ends: list[int] = []
        cursor = 0
        for ds in self.datasets:
            self.dataset_starts.append(cursor)
            cursor += len(ds)
            self.dataset_ends.append(cursor)
        self._total_windows = cursor
        self._cache = _ShardLRUCache(max_cached_shards=max_cached_shards)

    def __len__(self) -> int:
        return self._total_windows

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if index < 0 or index >= self._total_windows:
            raise IndexError(
                f"Window index {index} out of range for dataset of size {self._total_windows}"
            )
        dataset_index = bisect.bisect_right(self.dataset_ends, index)
        local_index = index - self.dataset_starts[dataset_index]
        return self.datasets[dataset_index]._get_window(
            local_index,
            cache=self._cache,
            cache_key_prefix=dataset_index,
            actor_weight_override=self.actor_weights[dataset_index],
        )

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_cache"] = _ShardLRUCache(max_cached_shards=self.max_cached_shards)
        return state


def collate_compact_sequence_windows(
    rows: Sequence[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Pad variable-length sequence windows along dim 0 and stack fixed trajectory labels."""
    if not rows:
        raise ValueError("Cannot collate an empty sequence batch")
    maximum = max(int(row["actions"].shape[0]) for row in rows)
    fixed_keys = {"opponent_final_ids", "is_trajectory_start", "actor_weight"}

    def pad_turn_tensor(name: str, pad_value: float | int | bool = 0) -> torch.Tensor:
        pieces: list[torch.Tensor] = []
        for row in rows:
            source = row[name]
            padding = maximum - int(source.shape[0])
            if padding:
                shape = (padding, *source.shape[1:])
                source = torch.cat(
                    (source, torch.full(shape, pad_value, dtype=source.dtype)), dim=0
                )
            pieces.append(source)
        return torch.stack(pieces)

    batch: dict[str, torch.Tensor] = {}
    for key in rows[0]:
        if key in fixed_keys or rows[0][key].ndim == 0:
            batch[key] = torch.stack([row[key] for row in rows])
        elif key == "candidate_actor_slot":
            batch[key] = pad_turn_tensor(key, -1)
        elif key == "previous_actions":
            batch[key] = pad_turn_tensor(key, PREVIOUS_ACTION_SENTINEL)
        elif key == "decision_counts":
            batch[key] = pad_turn_tensor(key, 1)
        else:
            batch[key] = pad_turn_tensor(key, 0)

    padded_turns = ~batch["sequence_mask"]
    if bool(padded_turns.any()):
        batch["candidate_mask"][..., 0] |= padded_turns
    return batch


collate_compact_sequences = collate_compact_sequence_windows
