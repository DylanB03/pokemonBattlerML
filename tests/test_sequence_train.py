from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pokemon_battler.core.actions import ACTION_COUNT
from pokemon_battler.core.mechanics_v2 import MECHANICS_IDENTITY_FIELDS
from pokemon_battler.data.compact_cache import (
    ACTION_SPECIFIC_IDENTITY_COUNT,
    ACTION_SPECIFIC_IDENTITY_NAMES,
    ACTION_SPECIFIC_NUMERIC_COUNT,
    COMPACT_SHARD_SUFFIX,
    OPPONENT_FINAL_ID_COUNT,
    OPPONENT_FINAL_SLOTS,
    STATE_SHARED_IDENTITY_COUNT,
    STATE_SHARED_IDENTITY_NAMES,
    STATE_SHARED_NUMERIC_COUNT,
    TURN_FEATURE_SPECS,
    TURN_TARGET_SPECS,
    write_compact_shard,
)
from pokemon_battler.data.trajectory_prepare import PREVIOUS_ACTION_SENTINEL
from pokemon_battler.models.interaction_features import (
    GLOBAL_ID_FIELDS,
    GLOBAL_NUMERIC_COUNT,
    GLOBAL_NUMERIC_NAMES,
    HISTORY_ID_FIELDS,
    HISTORY_NUMERIC_NAMES,
    INTERACTION_VOCAB_SIZES,
    POKEMON_ID_FIELDS,
    POKEMON_NUMERIC_COUNT,
    POKEMON_NUMERIC_NAMES,
)
from pokemon_battler.models.sequence_policy import (
    BattleSequenceConfig,
    BattleSequencePolicy,
    belief_item_bucket,
    has_sequence_policy,
    load_sequence_policy,
    make_value_support,
    two_hot_encode,
    two_hot_expected_value,
)
from pokemon_battler.training.sequence_train import (
    METRICS_JSONL_FILENAME,
    REPORT_FILENAME,
    TRAINER_STATE_FILENAME,
    SequenceLossConfig,
    SourceSpec,
    compute_masked_belief_loss,
    compute_td_lambda_returns,
    compute_team_preview_loss,
    forward_team_preview,
    main,
    parse_source_spec,
    sequence_offline_rl_loss,
    train_sequence_policy,
)

_MECHANICS_NS = dict(MECHANICS_IDENTITY_FIELDS)
_GLOBAL_ID_NS = tuple(ns for _, ns in GLOBAL_ID_FIELDS)
_STATE_CAND_ID_NS = tuple(_MECHANICS_NS[name] for name in STATE_SHARED_IDENTITY_NAMES)
_ACTION_CAND_ID_NS = tuple(_MECHANICS_NS[name] for name in ACTION_SPECIFIC_IDENTITY_NAMES)
_POKEMON_ID_NS = tuple(ns for _, ns in POKEMON_ID_FIELDS)
_HISTORY_ID_NS = tuple(ns for _, ns in HISTORY_ID_FIELDS)

_FORCED_SWITCH_IDX = GLOBAL_NUMERIC_NAMES.index("forced_switch")
_PLAYER_REM_IDX = GLOBAL_NUMERIC_NAMES.index("player_remaining_fraction")
_OPP_REM_IDX = GLOBAL_NUMERIC_NAMES.index("opponent_remaining_fraction")
_PRESENT_IDX = POKEMON_NUMERIC_NAMES.index("present")
_PLAYER_SIDE_IDX = POKEMON_NUMERIC_NAMES.index("player_side")
_ACTIVE_IDX = POKEMON_NUMERIC_NAMES.index("active")
_FAINTED_IDX = POKEMON_NUMERIC_NAMES.index("fainted")
_TERASTALLIZED_IDX = POKEMON_NUMERIC_NAMES.index("terastallized")

_POKEMON_ID_NAMES = tuple(name for name, _ in POKEMON_ID_FIELDS)
_OPP_SPECIES_IDX = _POKEMON_ID_NAMES.index("species")
_OPP_ITEM_IDX = _POKEMON_ID_NAMES.index("item")
_OPP_ABILITY_IDX = _POKEMON_ID_NAMES.index("ability")
_OPP_TERA_IDX = _POKEMON_ID_NAMES.index("tera_type")
_OPP_MOVE_START_IDX = _POKEMON_ID_NAMES.index("move_1")


def _small_config(**overrides: object) -> BattleSequenceConfig:
    defaults: dict[str, object] = {
        "d_model": 64,
        "nhead": 4,
        "spatial_layers": 2,
        "temporal_layers": 2,
        "feedforward_size": 128,
        "dropout": 0.0,
        "identity_embedding_size": 8,
        "max_seq_len": 32,
    }
    defaults.update(overrides)
    return BattleSequenceConfig(**defaults)  # type: ignore[arg-type]


def _rand_ids(
    g: torch.Generator,
    leading_shape: tuple[int, ...],
    namespaces: tuple[str, ...],
) -> torch.Tensor:
    return torch.stack(
        [
            torch.randint(
                1,
                max(2, INTERACTION_VOCAB_SIZES[ns]),
                leading_shape,
                generator=g,
                dtype=torch.long,
            )
            for ns in namespaces
        ],
        dim=-1,
    )


def _make_synthetic_sequence_batch(
    batch_size: int = 2,
    seq_len: int = 5,
    *,
    seed: int = 101,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)

    global_numeric = torch.randn(batch_size, seq_len, GLOBAL_NUMERIC_COUNT, generator=g) * 0.5
    global_numeric[..., _FORCED_SWITCH_IDX] = 0.0
    global_ids = _rand_ids(g, (batch_size, seq_len), _GLOBAL_ID_NS)

    pokemon_numeric = (
        torch.randn(batch_size, seq_len, 12, POKEMON_NUMERIC_COUNT, generator=g) * 0.5
    )
    pokemon_ids = _rand_ids(g, (batch_size, seq_len, 12), _POKEMON_ID_NS)
    pokemon_mask = torch.ones(batch_size, seq_len, 12, dtype=torch.bool)
    pokemon_numeric[..., _PRESENT_IDX] = 1.0
    pokemon_numeric[..., :6, _PLAYER_SIDE_IDX] = 1.0
    pokemon_numeric[..., 6:, _PLAYER_SIDE_IDX] = 0.0
    pokemon_numeric[..., _ACTIVE_IDX] = 0.0
    pokemon_numeric[..., _FAINTED_IDX] = 0.0
    pokemon_numeric[..., _TERASTALLIZED_IDX] = 0.0

    for b in range(batch_size):
        for t in range(seq_len):
            active_p = (b + t) % 6
            active_o = (b + 2 * t) % 6
            pokemon_numeric[b, t, active_p, _ACTIVE_IDX] = 1.0
            pokemon_numeric[b, t, 6 + active_o, _ACTIVE_IDX] = 1.0

    state_candidate_numeric = (
        torch.randn(batch_size, seq_len, STATE_SHARED_NUMERIC_COUNT, generator=g) * 0.5
    )
    state_candidate_ids = _rand_ids(g, (batch_size, seq_len), _STATE_CAND_ID_NS)
    action_candidate_numeric = (
        torch.randn(
            batch_size, seq_len, ACTION_COUNT, ACTION_SPECIFIC_NUMERIC_COUNT, generator=g
        )
        * 0.5
    )
    action_candidate_ids = _rand_ids(
        g, (batch_size, seq_len, ACTION_COUNT), _ACTION_CAND_ID_NS
    )

    candidate_mask = torch.zeros(batch_size, seq_len, ACTION_COUNT, dtype=torch.bool)
    candidate_actor_slot = torch.full(
        (batch_size, seq_len, ACTION_COUNT), -1, dtype=torch.long
    )
    actions = torch.zeros(batch_size, seq_len, dtype=torch.long)

    for b in range(batch_size):
        for t in range(seq_len):
            active_p = (b + t) % 6
            for m in range(4):
                candidate_mask[b, t, m] = True
                candidate_actor_slot[b, t, m] = active_p
            bench = [s for s in range(6) if s != active_p]
            for idx, slot in enumerate(bench[:5]):
                candidate_mask[b, t, 4 + idx] = True
                candidate_actor_slot[b, t, 4 + idx] = slot
            if (b + t) % 2 == 0:
                for m in range(2):
                    candidate_mask[b, t, 9 + m] = True
                    candidate_actor_slot[b, t, 9 + m] = active_p
            legal = torch.nonzero(candidate_mask[b, t], as_tuple=False).squeeze(-1)
            actions[b, t] = legal[(b + 3 * t) % legal.numel()]

    action_candidate_numeric = action_candidate_numeric * candidate_mask.unsqueeze(-1)
    action_candidate_ids = action_candidate_ids * candidate_mask.unsqueeze(-1).long()

    history_numeric = (
        torch.randn(batch_size, seq_len, 4, len(HISTORY_NUMERIC_NAMES), generator=g) * 0.5
    )
    history_ids = _rand_ids(g, (batch_size, seq_len, 4), _HISTORY_ID_NS)
    history_mask = torch.ones(batch_size, seq_len, 4, dtype=torch.bool)
    history_mask[:, 0, :] = False

    previous_actions = torch.full((batch_size, seq_len), PREVIOUS_ACTION_SENTINEL, dtype=torch.long)
    if seq_len > 1:
        previous_actions[:, 1:] = actions[:, :-1]
    previous_rewards = torch.zeros(batch_size, seq_len, dtype=torch.float32)

    outcomes = torch.where(
        torch.arange(batch_size) % 2 == 0,
        torch.ones(batch_size),
        -torch.ones(batch_size),
    )[:, None].expand(batch_size, seq_len).clone()
    rewards = torch.zeros(batch_size, seq_len, dtype=torch.float32)
    rewards[:, -1] = outcomes[:, -1]
    dones = torch.zeros(batch_size, seq_len, dtype=torch.bool)
    dones[:, -1] = True
    has_next = torch.ones(batch_size, seq_len, dtype=torch.bool)
    has_next[:, -1] = False
    transition_steps = torch.ones(batch_size, seq_len, dtype=torch.float32)

    # Opponent final IDs [B, 6, 8]: aligned with opponent slots 6..11 at final turn.
    opp_final = torch.zeros(batch_size, 6, OPPONENT_FINAL_ID_COUNT, dtype=torch.long)
    opp_final[:, :, 0] = pokemon_ids[:, -1, 6:12, _OPP_SPECIES_IDX]
    opp_final[:, :, 1] = pokemon_ids[:, -1, 6:12, _OPP_ITEM_IDX]
    opp_final[:, :, 2] = pokemon_ids[:, -1, 6:12, _OPP_ABILITY_IDX]
    opp_final[:, :, 3] = pokemon_ids[:, -1, 6:12, _OPP_TERA_IDX]
    opp_final[:, :, 4:8] = pokemon_ids[:, -1, 6:12, _OPP_MOVE_START_IDX : _OPP_MOVE_START_IDX + 4]

    # Hide some opponent fields on early turns so belief supervision fires naturally.
    pokemon_ids[:, : max(seq_len - 1, 1), 6:12, _OPP_ITEM_IDX] = 0
    pokemon_ids[:, : max(seq_len - 1, 1), 6:12, _OPP_ABILITY_IDX] = 0
    pokemon_ids[:, : max(seq_len - 1, 1), 6:12, _OPP_TERA_IDX] = 0
    pokemon_ids[:, : max(seq_len - 1, 1), 6:12, _OPP_MOVE_START_IDX + 1 : _OPP_MOVE_START_IDX + 4] = 0

    batch = {
        "global_numeric": global_numeric,
        "global_ids": global_ids,
        "pokemon_numeric": pokemon_numeric,
        "pokemon_ids": pokemon_ids,
        "pokemon_mask": pokemon_mask,
        "state_candidate_numeric": state_candidate_numeric,
        "state_candidate_ids": state_candidate_ids,
        "action_candidate_numeric": action_candidate_numeric,
        "action_candidate_ids": action_candidate_ids,
        "candidate_mask": candidate_mask,
        "candidate_actor_slot": candidate_actor_slot,
        "history_numeric": history_numeric,
        "history_ids": history_ids,
        "history_mask": history_mask,
        "actions": actions,
        "outcomes": outcomes,
        "decision_counts": torch.full((batch_size, seq_len), seq_len, dtype=torch.long),
        "turn_indices": torch.arange(seq_len, dtype=torch.long)[None, :].expand(batch_size, seq_len).clone(),
        "rewards": rewards,
        "dones": dones,
        "transition_steps": transition_steps,
        "previous_actions": previous_actions,
        "previous_rewards": previous_rewards,
        "ratings": torch.full((batch_size, seq_len), 1650, dtype=torch.long),
        "sequence_mask": torch.ones(batch_size, seq_len, dtype=torch.bool),
        "loss_mask": torch.ones(batch_size, seq_len, dtype=torch.bool),
        "has_next": has_next,
        "opponent_final_ids": opp_final,
        "is_trajectory_start": torch.ones(batch_size, dtype=torch.bool),
        "actor_weight": torch.ones(batch_size, dtype=torch.float32),
    }
    target_device = torch.device(device)
    return {k: v.to(target_device) for k, v in batch.items()}


def _write_synthetic_compact_shard(
    path: Path,
    *,
    num_trajectories: int = 16,
    traj_len: int = 6,
    seed: int = 7,
) -> None:
    """Write a valid synthetic compact-trajectory-v1 shard with distinct, learnable trajectories."""
    rng = np.random.default_rng(seed)
    total_rows = num_trajectories * traj_len

    arrays: dict[str, np.ndarray] = {}
    for name, (dtype, tail) in (*TURN_FEATURE_SPECS.items(), *TURN_TARGET_SPECS.items()):
        arrays[name] = np.zeros((total_rows, *tail), dtype=dtype)

    spans = np.zeros((num_trajectories, 2), dtype=np.int32)
    opp_final = np.zeros(
        (num_trajectories, OPPONENT_FINAL_SLOTS, OPPONENT_FINAL_ID_COUNT), dtype=np.uint16
    )

    for traj_idx in range(num_trajectories):
        start = traj_idx * traj_len
        end = start + traj_len
        spans[traj_idx] = (start, end)
        won = (traj_idx % 2) == 0
        outcome = 1 if won else -1
        lead_slot = traj_idx % 6

        # Give each trajectory a distinctive species/team signature so it is cleanly memorizable.
        p_species = np.array(
            [1 + ((traj_idx * 7 + s * 13) % (INTERACTION_VOCAB_SIZES["species"] - 1)) for s in range(6)],
            dtype=np.uint16,
        )
        o_species = np.array(
            [1 + ((traj_idx * 11 + s * 17 + 50) % (INTERACTION_VOCAB_SIZES["species"] - 1)) for s in range(6)],
            dtype=np.uint16,
        )
        o_items = np.array(
            [1 + ((traj_idx * 19 + s * 23) % (INTERACTION_VOCAB_SIZES["item"] - 1)) for s in range(6)],
            dtype=np.uint16,
        )
        o_abilities = np.array(
            [1 + ((traj_idx * 29 + s * 31) % (INTERACTION_VOCAB_SIZES["ability"] - 1)) for s in range(6)],
            dtype=np.uint16,
        )
        o_teras = np.array(
            [1 + ((traj_idx * 3 + s * 5) % (INTERACTION_VOCAB_SIZES["type"] - 1)) for s in range(6)],
            dtype=np.uint16,
        )
        o_moves = np.zeros((6, 4), dtype=np.uint16)
        for s in range(6):
            base_m = 1 + ((traj_idx * 37 + s * 41) % (INTERACTION_VOCAB_SIZES["move"] - 5))
            o_moves[s] = [base_m, base_m + 1, base_m + 2, base_m + 3]

        opp_final[traj_idx, :, 0] = o_species
        opp_final[traj_idx, :, 1] = o_items
        opp_final[traj_idx, :, 2] = o_abilities
        opp_final[traj_idx, :, 3] = o_teras
        opp_final[traj_idx, :, 4:8] = o_moves

        prev_action = PREVIOUS_ACTION_SENTINEL
        prev_reward = 0.0
        for t in range(traj_len):
            row = start + t
            active_p = lead_slot if t == 0 else (lead_slot + t) % 6
            active_o = (traj_idx + t) % 6
            forced = (t == 2) and (traj_idx % 3 == 0)

            arrays["global_numeric"][row] = rng.normal(0.0, 0.3, size=(GLOBAL_NUMERIC_COUNT,)).astype(np.float16)
            arrays["global_numeric"][row, _FORCED_SWITCH_IDX] = np.float16(1.0 if forced else 0.0)
            arrays["global_numeric"][row, _PLAYER_REM_IDX] = np.float16(0.9 if won else 0.2)
            arrays["global_numeric"][row, _OPP_REM_IDX] = np.float16(0.2 if won else 0.9)
            arrays["global_ids"][row] = np.array(
                [1, 1 + (traj_idx % 4), 1 + (t % 4), 3], dtype=np.uint16
            )

            p_num = rng.normal(0.0, 0.25, size=(12, POKEMON_NUMERIC_COUNT)).astype(np.float16)
            p_num[:, _PRESENT_IDX] = np.float16(1.0)
            p_num[:6, _PLAYER_SIDE_IDX] = np.float16(1.0)
            p_num[6:, _PLAYER_SIDE_IDX] = np.float16(0.0)
            p_num[:, _ACTIVE_IDX] = np.float16(0.0)
            p_num[:, _FAINTED_IDX] = np.float16(0.0)
            p_num[:, _TERASTALLIZED_IDX] = np.float16(0.0)
            p_num[active_p, _ACTIVE_IDX] = np.float16(1.0)
            p_num[6 + active_o, _ACTIVE_IDX] = np.float16(1.0)
            arrays["pokemon_numeric"][row] = p_num
            arrays["pokemon_mask"][row] = np.ones(12, dtype=np.uint8)

            p_ids = np.zeros((12, len(POKEMON_ID_FIELDS)), dtype=np.uint16)
            p_ids[:6, _OPP_SPECIES_IDX] = p_species
            p_ids[6:, _OPP_SPECIES_IDX] = o_species
            # Reveal opponent fields progressively after half-way through battle.
            if t >= traj_len - 2:
                p_ids[6:, _OPP_ITEM_IDX] = o_items
                p_ids[6:, _OPP_ABILITY_IDX] = o_abilities
                p_ids[6:, _OPP_TERA_IDX] = o_teras
                p_ids[6:, _OPP_MOVE_START_IDX : _OPP_MOVE_START_IDX + 4] = o_moves
            else:
                # Only first move known early on; item/ability/tera/moves 2-4 hidden.
                p_ids[6:, _OPP_MOVE_START_IDX] = o_moves[:, 0]
            arrays["pokemon_ids"][row] = p_ids

            arrays["state_candidate_numeric"][row] = rng.normal(
                0.0, 0.3, size=(STATE_SHARED_NUMERIC_COUNT,)
            ).astype(np.float16)
            arrays["state_candidate_ids"][row] = np.ones(
                STATE_SHARED_IDENTITY_COUNT, dtype=np.uint16
            )

            cand_mask = np.zeros(ACTION_COUNT, dtype=np.uint8)
            actor_slot = np.full(ACTION_COUNT, -1, dtype=np.int8)
            bench = [s for s in range(6) if s != active_p]
            if forced:
                for idx, s in enumerate(bench[:5]):
                    cand_mask[4 + idx] = 1
                    actor_slot[4 + idx] = s
                target_action = 4 + ((traj_idx + t) % len(bench))
            else:
                for m in range(4):
                    cand_mask[m] = 1
                    actor_slot[m] = active_p
                for idx, s in enumerate(bench[:5]):
                    cand_mask[4 + idx] = 1
                    actor_slot[4 + idx] = s
                if t == 1:
                    for m in range(4):
                        cand_mask[9 + m] = 1
                        actor_slot[9 + m] = active_p
                    target_action = 9 + (traj_idx % 4)
                elif t == 3:
                    target_action = 4 + (traj_idx % len(bench))
                else:
                    target_action = (traj_idx + t) % 4

            cand_num = rng.normal(
                0.0, 0.25, size=(ACTION_COUNT, ACTION_SPECIFIC_NUMERIC_COUNT)
            ).astype(np.float16)
            # Add a clean distinguishable feature cue on the chosen candidate action.
            cand_num[target_action, 0] = np.float16(1.5)
            cand_num[cand_mask == 0] = np.float16(0.0)
            cand_ids = np.ones(
                (ACTION_COUNT, ACTION_SPECIFIC_IDENTITY_COUNT), dtype=np.uint16
            )
            cand_ids[cand_mask == 0] = 0

            arrays["action_candidate_numeric"][row] = cand_num
            arrays["action_candidate_ids"][row] = cand_ids
            arrays["candidate_mask"][row] = cand_mask
            arrays["candidate_actor_slot"][row] = actor_slot

            arrays["history_numeric"][row] = rng.normal(
                0.0, 0.2, size=(4, len(HISTORY_NUMERIC_NAMES))
            ).astype(np.float16)
            arrays["history_ids"][row] = np.ones((4, len(HISTORY_ID_FIELDS)), dtype=np.uint16)
            arrays["history_mask"][row] = np.ones(4, dtype=np.uint8) if t > 0 else np.zeros(4, dtype=np.uint8)

            is_done = t == traj_len - 1
            reward = float(outcome) if is_done else (0.05 if won else -0.05)

            arrays["actions"][row] = np.int8(target_action)
            arrays["outcomes"][row] = np.int8(outcome)
            arrays["decision_counts"][row] = np.int16(traj_len)
            arrays["turn_indices"][row] = np.int16(t)
            arrays["rewards"][row] = np.float16(reward)
            arrays["dones"][row] = np.uint8(1 if is_done else 0)
            arrays["transition_steps"][row] = np.uint8(1)
            arrays["previous_actions"][row] = np.int8(prev_action)
            arrays["previous_rewards"][row] = np.float16(prev_reward)
            arrays["ratings"][row] = np.int16(1700)

            prev_action = target_action
            prev_reward = reward

    arrays["trajectory_spans"] = spans
    arrays["opponent_final_ids"] = opp_final
    write_compact_shard(path, arrays)


class SequenceTrainTests(unittest.TestCase):
    def test_parse_source_spec(self) -> None:
        s1 = parse_source_spec("data/compact-gen9ou-v1/human-1600:1.5")
        self.assertEqual(s1.path, Path("data/compact-gen9ou-v1/human-1600"))
        self.assertAlmostEqual(s1.actor_weight, 1.5)
        self.assertEqual(s1.name, "human-1600")

        s2 = parse_source_spec("data/compact-gen9ou-v1/pac-exploratory:0.35")
        self.assertAlmostEqual(s2.actor_weight, 0.35)

        s3 = parse_source_spec("data/compact-gen9ou-v1/pac-base")
        self.assertEqual(s3.path, Path("data/compact-gen9ou-v1/pac-base"))
        self.assertAlmostEqual(s3.actor_weight, 1.0)

        s4 = parse_source_spec("data/critic-only:0.0")
        self.assertAlmostEqual(s4.actor_weight, 0.0)

        with self.assertRaises(ValueError):
            parse_source_spec("data/bad:-0.5")
        with self.assertRaises(ValueError):
            parse_source_spec("   ")

    def test_td_lambda_returns_exact_manual_check(self) -> None:
        gammas = (0.9, 0.99)
        lam = 0.8

        # Row 0: 3-turn finished trajectory + 1 padded step.
        # Row 1: 4-turn truncated window (step 3 is lookahead, not done, has_next=True outside window).
        rewards = torch.tensor(
            [
                [0.1, -0.2, 1.0, 99.0],
                [0.2, 0.3, -0.1, 0.5],
            ],
            dtype=torch.float32,
        )
        dones = torch.tensor(
            [
                [False, False, True, False],
                [False, False, False, False],
            ],
            dtype=torch.bool,
        )
        has_next = torch.tensor(
            [
                [True, True, False, False],
                [True, True, True, True],
            ],
            dtype=torch.bool,
        )
        sequence_mask = torch.tensor(
            [
                [True, True, True, False],
                [True, True, True, True],
            ],
            dtype=torch.bool,
        )
        transition_steps = torch.tensor(
            [
                [1.0, 2.0, 1.0, 0.0],
                [2.0, 1.0, 3.0, 1.0],
            ],
            dtype=torch.float32,
        )
        target_v = torch.tensor(
            [
                [[0.15, 0.25], [0.40, 0.50], [0.80, 0.90], [-5.0, -5.0]],
                [[0.05, 0.10], [0.20, 0.30], [0.45, 0.55], [0.60, 0.70]],
            ],
            dtype=torch.float32,
        )

        returns, td_mask = compute_td_lambda_returns(
            rewards,
            dones,
            has_next,
            transition_steps,
            target_v,
            gammas,
            td_lambda=lam,
            sequence_mask=sequence_mask,
        )

        expected_mask = torch.tensor(
            [
                [True, True, True, False],
                [True, True, True, False],
            ],
            dtype=torch.bool,
        )
        self.assertTrue(torch.equal(td_mask, expected_mask))

        # Exact manual verification for every (b, t, g).
        for g_idx, g in enumerate(gammas):
            # Row 0: terminal at t=2; padded step t=3 must have zero effect!
            g0_2 = 1.0
            g0_1 = -0.2 + (g ** 2.0) * ((1.0 - lam) * target_v[0, 2, g_idx].item() + lam * g0_2)
            g0_0 = 0.1 + (g ** 1.0) * ((1.0 - lam) * target_v[0, 1, g_idx].item() + lam * g0_1)
            self.assertAlmostEqual(float(returns[0, 2, g_idx]), g0_2, places=6)
            self.assertAlmostEqual(float(returns[0, 1, g_idx]), g0_1, places=6)
            self.assertAlmostEqual(float(returns[0, 0, g_idx]), g0_0, places=6)

            # Row 1: truncated at t=3 (G_3 = target_v[1, 3]); t=2 is exact 1-step bootstrap!
            g1_3 = target_v[1, 3, g_idx].item()
            g1_2 = -0.1 + (g ** 3.0) * g1_3
            g1_1 = 0.3 + (g ** 1.0) * ((1.0 - lam) * target_v[1, 2, g_idx].item() + lam * g1_2)
            g1_0 = 0.2 + (g ** 2.0) * ((1.0 - lam) * target_v[1, 1, g_idx].item() + lam * g1_1)
            self.assertAlmostEqual(float(returns[1, 2, g_idx]), g1_2, places=6)
            self.assertAlmostEqual(float(returns[1, 1, g_idx]), g1_1, places=6)
            self.assertAlmostEqual(float(returns[1, 0, g_idx]), g1_0, places=6)

        # Verify lambda=0.0 matches TD(0) and lambda=1.0 matches Monte Carlo on Row 0.
        ret_td0, _ = compute_td_lambda_returns(
            rewards, dones, has_next, transition_steps, target_v, gammas, td_lambda=0.0, sequence_mask=sequence_mask
        )
        ret_mc, _ = compute_td_lambda_returns(
            rewards, dones, has_next, transition_steps, target_v, gammas, td_lambda=1.0, sequence_mask=sequence_mask
        )
        for g_idx, g in enumerate(gammas):
            self.assertAlmostEqual(
                float(ret_td0[0, 0, g_idx]),
                0.1 + (g ** 1.0) * target_v[0, 1, g_idx].item(),
                places=6,
            )
            self.assertAlmostEqual(
                float(ret_mc[0, 0, g_idx]),
                0.1 + (g ** 1.0) * (-0.2 + (g ** 2.0) * 1.0),
                places=6,
            )

    def test_expectile_distributional_v_tracks_analytical_expectile(self) -> None:
        # Bimodal distribution: 50% at -0.5, 50% at +0.5 -> analytical tau=0.7 expectile is +0.2.
        support = make_value_support(51, -1.2, 1.2)
        min_q = torch.tensor([-0.5, 0.5] * 32, dtype=torch.float32)
        min_q_two_hot = two_hot_encode(min_q, support)
        v_logits_param = torch.nn.Parameter(torch.zeros(51, dtype=torch.float32))
        opt = torch.optim.Adam([v_logits_param], lr=0.1)
        expectile = 0.7

        for _ in range(250):
            v_logits = v_logits_param.unsqueeze(0).expand(min_q.shape[0], -1)
            v_val = two_hot_expected_value(v_logits, support)
            w_exp = torch.where(
                min_q >= v_val.detach(),
                torch.full_like(min_q, expectile),
                torch.full_like(min_q, 1.0 - expectile),
            )
            v_ce = -(min_q_two_hot * F.log_softmax(v_logits, dim=-1)).sum(dim=-1)
            v_mse = (min_q - v_val).square()
            loss = (w_exp * v_ce).mean() + 0.5 * (w_exp * v_mse).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

        learned_v = float(two_hot_expected_value(v_logits_param, support).item())
        self.assertAlmostEqual(learned_v, 0.2, delta=0.02)

    def test_masked_belief_loss_zero_when_revealed_and_positive_when_hidden(self) -> None:
        torch.manual_seed(13)
        cfg = _small_config()
        model = BattleSequencePolicy(cfg).train()
        batch = _make_synthetic_sequence_batch(batch_size=2, seq_len=3, seed=21)

        # Case 1: ALL opponent fields already revealed at every turn -> EXACT 0.0 belief loss!
        revealed_batch = {k: v.clone() for k, v in batch.items()}
        final = revealed_batch["opponent_final_ids"]  # [B, 6, 8]
        for t in range(3):
            revealed_batch["pokemon_ids"][:, t, 6:12, _OPP_ITEM_IDX] = final[:, :, 1]
            revealed_batch["pokemon_ids"][:, t, 6:12, _OPP_ABILITY_IDX] = final[:, :, 2]
            revealed_batch["pokemon_ids"][:, t, 6:12, _OPP_TERA_IDX] = final[:, :, 3]
            revealed_batch["pokemon_ids"][:, t, 6:12, _OPP_MOVE_START_IDX : _OPP_MOVE_START_IDX + 4] = final[:, :, 4:8]

        outputs_rev = model(revealed_batch)
        belief_loss_rev, metrics_rev = compute_masked_belief_loss(outputs_rev, revealed_batch)
        self.assertEqual(float(belief_loss_rev.item()), 0.0)
        self.assertEqual(float(metrics_rev["belief_item_loss"].item()), 0.0)
        self.assertEqual(float(metrics_rev["belief_ability_loss"].item()), 0.0)
        self.assertEqual(float(metrics_rev["belief_tera_loss"].item()), 0.0)
        self.assertEqual(float(metrics_rev["belief_move_loss"].item()), 0.0)
        self.assertEqual(int(metrics_rev["belief_item_count"].item()), 0)
        self.assertEqual(int(metrics_rev["belief_ability_count"].item()), 0)
        self.assertEqual(int(metrics_rev["belief_tera_count"].item()), 0)
        self.assertEqual(int(metrics_rev["belief_move_slot_count"].item()), 0)

        # Case 2: Hide fields ONLY on (b=0, t=0, opp_slot=0); leave everything else revealed.
        # Also mark opp_slot=5 as absent (pokemon_mask=False) with hidden fields -> must be ignored!
        hidden_batch = {k: v.clone() for k, v in revealed_batch.items()}
        hidden_batch["opponent_final_ids"][0, 0, 1] = 777  # item
        hidden_batch["opponent_final_ids"][0, 0, 2] = 42  # ability
        hidden_batch["opponent_final_ids"][0, 0, 3] = 9  # tera
        hidden_batch["opponent_final_ids"][0, 0, 4:8] = torch.tensor([11, 22, 33, 0])
        hidden_batch["pokemon_ids"][0, 0, 6 + 0, _OPP_ITEM_IDX] = 0
        hidden_batch["pokemon_ids"][0, 0, 6 + 0, _OPP_ABILITY_IDX] = 0
        hidden_batch["pokemon_ids"][0, 0, 6 + 0, _OPP_TERA_IDX] = 0
        # Move 11 is ALREADY revealed; only 22 and 33 are unrevealed!
        hidden_batch["pokemon_ids"][0, 0, 6 + 0, _OPP_MOVE_START_IDX : _OPP_MOVE_START_IDX + 4] = torch.tensor([11, 0, 0, 0])
        # Keep turns t=1,2 matching final_ids so only (b=0, t=0, s=0) is unrevealed.
        for t in (1, 2):
            hidden_batch["pokemon_ids"][0, t, 6 + 0, _OPP_ITEM_IDX] = 777
            hidden_batch["pokemon_ids"][0, t, 6 + 0, _OPP_ABILITY_IDX] = 42
            hidden_batch["pokemon_ids"][0, t, 6 + 0, _OPP_TERA_IDX] = 9
            hidden_batch["pokemon_ids"][0, t, 6 + 0, _OPP_MOVE_START_IDX : _OPP_MOVE_START_IDX + 4] = torch.tensor([11, 22, 33, 0])

        # Absent opponent slot with hidden fields must receive zero credit/supervision.
        hidden_batch["pokemon_mask"][0, 0, 6 + 5] = False
        hidden_batch["pokemon_ids"][0, 0, 6 + 5, _OPP_ITEM_IDX] = 0
        hidden_batch["pokemon_ids"][0, 0, 6 + 5, _OPP_ABILITY_IDX] = 0
        hidden_batch["pokemon_ids"][0, 0, 6 + 5, _OPP_TERA_IDX] = 0
        hidden_batch["pokemon_ids"][0, 0, 6 + 5, _OPP_MOVE_START_IDX : _OPP_MOVE_START_IDX + 4] = 0

        outputs_hid = model(hidden_batch)
        belief_loss_hid, metrics_hid = compute_masked_belief_loss(outputs_hid, hidden_batch)
        self.assertTrue(bool(torch.isfinite(belief_loss_hid)))
        self.assertGreater(float(belief_loss_hid.item()), 0.0)
        self.assertEqual(int(metrics_hid["belief_item_count"].item()), 1)
        self.assertEqual(int(metrics_hid["belief_ability_count"].item()), 1)
        self.assertEqual(int(metrics_hid["belief_tera_count"].item()), 1)
        self.assertEqual(int(metrics_hid["belief_move_slot_count"].item()), 1)

        # Verify exact unrevealed move NLL formula: -0.5 * (log_p[22] + log_p[33]) (NOT move 11!).
        log_p_move = F.log_softmax(outputs_hid["belief_move_logits"][0, 0, 0].float(), dim=-1)
        expected_move_nll = -0.5 * (log_p_move[22] + log_p_move[33])
        self.assertAlmostEqual(
            float(metrics_hid["belief_move_loss"].item()),
            float(expected_move_nll.item()),
            places=5,
        )
        # Verify item bucket target matches belief_item_bucket(777).
        expected_item_bucket = int(belief_item_bucket(torch.tensor(777), num_buckets=cfg.belief_item_buckets).item())
        expected_item_ce = F.cross_entropy(
            outputs_hid["belief_item_logits"][0, 0, 0].float().unsqueeze(0),
            torch.tensor([expected_item_bucket]),
        )
        self.assertAlmostEqual(
            float(metrics_hid["belief_item_loss"].item()),
            float(expected_item_ce.item()),
            places=5,
        )

        # Confirm gradients flow cleanly to all four belief heads.
        model.zero_grad(set_to_none=True)
        belief_loss_hid.backward()
        for head_name in (
            "belief_item_head",
            "belief_ability_head",
            "belief_tera_head",
            "belief_move_head",
        ):
            head = getattr(model, head_name)
            self.assertIsNotNone(head.weight.grad, f"Missing grad for {head_name}")
            self.assertTrue(bool(torch.isfinite(head.weight.grad).all()))
            self.assertGreater(float(head.weight.grad.abs().sum().item()), 0.0)

    def test_team_preview_loss_only_on_trajectory_starts_and_zero_leakage(self) -> None:
        torch.manual_seed(19)
        model = BattleSequencePolicy(_small_config()).eval()
        batch = _make_synthetic_sequence_batch(batch_size=4, seq_len=4, seed=33)

        # Only rows 0 (win=+1) and 2 (win=+1) are trajectory starts; rows 1, 3 are mid-battle windows.
        batch["is_trajectory_start"] = torch.tensor([True, False, True, False], dtype=torch.bool)
        batch["outcomes"][2, :] = -1.0  # Make row 2 a loss so outcome weights differ.

        logits, targets, mask = forward_team_preview(model, batch)
        self.assertIsNotNone(logits)
        assert logits is not None
        self.assertEqual(tuple(logits.shape), (2, 6))
        self.assertEqual(targets.tolist(), [0, 2])  # active_p = (b + 0) % 6

        loss_rl, metrics_rl = compute_team_preview_loss(
            logits, targets, mask, batch, behavior_clone_only=False
        )
        loss_bc, metrics_bc = compute_team_preview_loss(
            logits, targets, mask, batch, behavior_clone_only=True
        )
        self.assertEqual(int(metrics_rl["preview_count"].item()), 2)
        self.assertTrue(bool(torch.isfinite(loss_rl)))
        # Outcome weighting (1.25 vs 0.5) must differ from uniform BC weighting when per-row CE differs.
        self.assertNotAlmostEqual(float(loss_rl.item()), float(loss_bc.item()), places=5)
        self.assertEqual(int(metrics_bc["preview_count"].item()), 2)

        # Zero leakage: perturb opponent private fields + flip player active on rows 0, 2 in preview inputs
        # (keeping targets fixed) -> predict_team_preview logits must be bit-identical!
        pert_batch = {k: v.clone() for k, v in batch.items()}
        pert_batch["pokemon_ids"][:, 0, 6:12, _OPP_ITEM_IDX] = 1234
        pert_batch["pokemon_ids"][:, 0, 6:12, _OPP_ABILITY_IDX] = 123
        pert_batch["pokemon_ids"][:, 0, 6:12, _OPP_TERA_IDX] = 7
        pert_batch["pokemon_ids"][:, 0, 6:12, _OPP_MOVE_START_IDX : _OPP_MOVE_START_IDX + 4] = 55
        pert_logits, _, _ = forward_team_preview(model, pert_batch)
        assert pert_logits is not None
        self.assertEqual(float((logits - pert_logits).abs().max().item()), 0.0)

        # No trajectory starts -> preview_loss == 0.0, preview_count == 0.
        no_start = {k: v.clone() for k, v in batch.items()}
        no_start["is_trajectory_start"] = torch.zeros(4, dtype=torch.bool)
        none_logits, empty_targets, empty_mask = forward_team_preview(model, no_start)
        self.assertIsNone(none_logits)
        zero_loss, zero_metrics = compute_team_preview_loss(
            none_logits, empty_targets, empty_mask, no_start
        )
        self.assertEqual(float(zero_loss.item()), 0.0)
        self.assertEqual(int(zero_metrics["preview_count"].item()), 0)

        # Burn-in overlap guard: is_trajectory_start=True with loss_mask[:, 0]=False must NOT double-count!
        burnin_start = {k: v.clone() for k, v in batch.items()}
        burnin_start["loss_mask"][:, 0] = False
        b_logits, _, _ = forward_team_preview(model, burnin_start)
        self.assertIsNone(b_logits)

    def test_offline_rl_loss_filter_modes_and_source_weights(self) -> None:
        torch.manual_seed(29)
        cfg = _small_config(dropout=0.1)
        model = BattleSequencePolicy(cfg).train()
        target_model = BattleSequencePolicy(cfg).eval()
        target_model.load_state_dict(model.state_dict())

        batch = _make_synthetic_sequence_batch(batch_size=3, seq_len=5, seed=41)
        batch["actor_weight"] = torch.tensor([1.5, 0.35, 0.0], dtype=torch.float32)

        # Force diverse legal action masks including single-family turns.
        batch["candidate_mask"][0, 1, :] = False
        batch["candidate_mask"][0, 1, [4, 5]] = True
        batch["candidate_actor_slot"][0, 1, :] = -1
        batch["candidate_actor_slot"][0, 1, [4, 5]] = torch.tensor([2, 3])
        batch["actions"][0, 1] = 4

        for filter_mode in ("sigmoid", "binary", "exp"):
            for bc_only in (True, False):
                with self.subTest(filter_mode=filter_mode, bc_only=bc_only):
                    model.zero_grad(set_to_none=True)
                    outputs = model(batch)
                    with torch.no_grad():
                        target_outputs = target_model(batch)
                    loss, metrics = sequence_offline_rl_loss(
                        outputs,
                        target_outputs,
                        batch,
                        gammas=cfg.gammas,
                        support=model.value_support,
                        loss_config=SequenceLossConfig(filter_mode=filter_mode),
                        behavior_clone_only=bc_only,
                        model=model,
                    )
                    self.assertTrue(bool(torch.isfinite(loss)))
                    loss.backward()
                    for name, param in model.named_parameters():
                        if param.grad is not None:
                            self.assertTrue(
                                bool(torch.isfinite(param.grad).all()),
                                f"Non-finite gradient in {name} ({filter_mode}, bc_only={bc_only})",
                            )
                    self.assertTrue(bool(torch.isfinite(metrics["q_loss"])))
                    self.assertTrue(bool(torch.isfinite(metrics["v_loss"])))
                    self.assertTrue(bool(torch.isfinite(metrics["belief_loss"])))
                    self.assertTrue(bool(torch.isfinite(metrics["preview_loss"])))

    def test_end_to_end_overfit_memorization_checkpoint_reload_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "compact-data"
            _write_synthetic_compact_shard(
                data_dir / "train" / f"shard-000{COMPACT_SHARD_SUFFIX}",
                num_trajectories=16,
                traj_len=6,
                seed=77,
            )
            _write_synthetic_compact_shard(
                data_dir / "validation" / f"shard-000{COMPACT_SHARD_SUFFIX}",
                num_trajectories=4,
                traj_len=6,
                seed=88,
            )
            out_dir = root / "overfit-run"

            cfg = BattleSequenceConfig(
                d_model=128,
                nhead=4,
                spatial_layers=2,
                temporal_layers=2,
                feedforward_size=256,
                dropout=0.0,
                identity_embedding_size=8,
                max_seq_len=32,
            )
            report = train_sequence_policy(
                sources=[SourceSpec(path=data_dir, actor_weight=1.0, name="synthetic")],
                output_dir=out_dir,
                model_config=cfg,
                loss_config=SequenceLossConfig(q_policy_weight=0.02, bc_weight=0.5),
                epochs=25,
                critic_warmup_epochs=1,
                sequence_length=16,
                burn_in=4,
                batch_size=4,
                grad_accum_steps=1,
                learning_rate=2e-3,
                weight_decay=0.0,
                warmup_ratio=0.05,
                target_ema=0.95,
                num_workers=0,
                overfit_trajectories=16,
                seed=42,
                log_steps=100,
            )

            self.assertEqual(report["completed_epochs"], 25)
            self.assertEqual(len(report["history"]), 25)

            first_val = report["history"][0]["validation"]
            last_val = report["history"][-1]["validation"]
            best_acc = max(entry["validation"]["action_accuracy"] for entry in report["history"])

            # Sharp loss drop + >= 90% memorization accuracy gate across policy, preview, value & belief!
            self.assertLess(last_val["total_loss"], first_val["total_loss"] * 0.55)
            self.assertLess(last_val["policy_loss"], first_val["policy_loss"] * 0.15)
            self.assertGreaterEqual(best_acc, 0.95)
            self.assertGreaterEqual(last_val["action_accuracy"], 0.90)
            self.assertGreaterEqual(last_val["preview_top1_accuracy"], 0.85)
            self.assertGreaterEqual(last_val["value_accuracy"], 0.80)
            self.assertGreaterEqual(last_val["belief_ability_top1"], 0.50)
            self.assertGreaterEqual(last_val["belief_move_top4_recall"], 0.50)

            # Verify every required validation metric is reported cleanly.
            required_keys = (
                "total_loss",
                "policy_loss",
                "bc_loss",
                "q_loss",
                "v_loss",
                "belief_loss",
                "preview_loss",
                "action_accuracy",
                "move_accuracy",
                "switch_accuracy",
                "tera_accuracy",
                "predicted_move_rate",
                "predicted_switch_rate",
                "predicted_tera_rate",
                "value_brier",
                "value_accuracy",
                "belief_ability_top1",
                "belief_tera_top1",
                "belief_move_top4_recall",
                "preview_top1_accuracy",
                "turns_per_second",
                "peak_vram_mib",
                "elapsed_seconds",
            )
            for key in required_keys:
                self.assertIn(key, last_val, f"Missing validation metric: {key}")
                self.assertTrue(
                    np.isfinite(last_val[key]),
                    f"Non-finite validation metric {key}: {last_val[key]}",
                )

            # Verify checkpoints, report JSON, and metrics JSONL exist and reload cleanly.
            self.assertTrue(has_sequence_policy(out_dir / "best"))
            self.assertTrue(has_sequence_policy(out_dir / "latest"))
            self.assertTrue((out_dir / TRAINER_STATE_FILENAME).is_file())
            self.assertTrue((out_dir / REPORT_FILENAME).is_file())
            self.assertTrue((out_dir / METRICS_JSONL_FILENAME).is_file())

            reloaded_best = load_sequence_policy(out_dir / "best", "cpu").eval()
            reloaded_latest = load_sequence_policy(out_dir / "latest", "cpu").eval()
            self.assertEqual(reloaded_best.config, cfg)
            self.assertEqual(reloaded_latest.config, cfg)

            probe = _make_synthetic_sequence_batch(batch_size=2, seq_len=4, seed=99)
            with torch.no_grad():
                out_best = reloaded_best(probe)
            self.assertTrue(bool(torch.isfinite(out_best["v_values"]).all()))

            # Test seamless --resume continuing from epoch 25 -> epoch 27!
            steps_before_resume = report["global_step"]
            resumed_report = train_sequence_policy(
                sources=[SourceSpec(path=data_dir, actor_weight=1.0, name="synthetic")],
                output_dir=out_dir,
                model_config=cfg,
                loss_config=SequenceLossConfig(q_policy_weight=0.02, bc_weight=0.5),
                epochs=27,
                critic_warmup_epochs=1,
                sequence_length=16,
                burn_in=4,
                batch_size=4,
                grad_accum_steps=1,
                learning_rate=2e-3,
                weight_decay=0.0,
                warmup_ratio=0.05,
                target_ema=0.95,
                num_workers=0,
                overfit_trajectories=16,
                seed=42,
                log_steps=100,
                resume="AUTO",
            )
            self.assertEqual(resumed_report["completed_epochs"], 27)
            self.assertEqual(len(resumed_report["history"]), 27)
            self.assertEqual(resumed_report["global_step"], steps_before_resume + 8)
            self.assertGreaterEqual(
                resumed_report["final_validation"]["action_accuracy"], 0.90
            )
            reloaded_after = load_sequence_policy(out_dir / "latest", "cpu")
            self.assertEqual(reloaded_after.config, cfg)

    def test_multi_source_cli_and_spawn_workers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_a = root / "human-1600"
            src_b = root / "pac-exploratory"
            _write_synthetic_compact_shard(
                src_a / "train" / f"shard-000{COMPACT_SHARD_SUFFIX}",
                num_trajectories=6,
                traj_len=5,
                seed=11,
            )
            _write_synthetic_compact_shard(
                src_a / "validation" / f"shard-000{COMPACT_SHARD_SUFFIX}",
                num_trajectories=3,
                traj_len=5,
                seed=12,
            )
            _write_synthetic_compact_shard(
                src_b / "train" / f"shard-000{COMPACT_SHARD_SUFFIX}",
                num_trajectories=6,
                traj_len=5,
                seed=13,
            )
            _write_synthetic_compact_shard(
                src_b / "validation" / f"shard-000{COMPACT_SHARD_SUFFIX}",
                num_trajectories=3,
                traj_len=5,
                seed=14,
            )

            out_dir = root / "multi-source-out"
            main(
                [
                    "--source",
                    f"{src_a}:1.5",
                    "--source",
                    f"{src_b}:0.35",
                    "--output-dir",
                    str(out_dir),
                    "--d-model",
                    "64",
                    "--nhead",
                    "4",
                    "--spatial-layers",
                    "2",
                    "--temporal-layers",
                    "2",
                    "--feedforward-size",
                    "128",
                    "--epochs",
                    "2",
                    "--critic-warmup-epochs",
                    "1",
                    "--batch-size",
                    "4",
                    "--grad-accum-steps",
                    "2",
                    "--num-workers",
                    "1",
                    "--log-steps",
                    "1",
                ]
            )

            report = json.loads((out_dir / REPORT_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(report["completed_epochs"], 2)
            self.assertEqual(len(report["train_sources"]), 2)
            self.assertAlmostEqual(report["train_sources"][0]["actor_weight"], 1.5)
            self.assertAlmostEqual(report["train_sources"][1]["actor_weight"], 0.35)
            self.assertTrue(has_sequence_policy(out_dir / "best"))
            self.assertTrue(has_sequence_policy(out_dir / "latest"))


if __name__ == "__main__":
    unittest.main()
