from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from pokemon_battler.core.actions import ACTION_COUNT
from pokemon_battler.core.mechanics_v2 import MECHANICS_IDENTITY_FIELDS
from pokemon_battler.data.compact_cache import (
    ACTION_SPECIFIC_IDENTITY_COUNT,
    ACTION_SPECIFIC_IDENTITY_NAMES,
    ACTION_SPECIFIC_NUMERIC_COUNT,
    STATE_SHARED_IDENTITY_COUNT,
    STATE_SHARED_IDENTITY_NAMES,
    STATE_SHARED_NUMERIC_COUNT,
    collate_compact_sequences,
)
from pokemon_battler.data.trajectory_prepare import PREVIOUS_ACTION_SENTINEL
from pokemon_battler.models.interaction_features import (
    GLOBAL_ID_FIELDS,
    GLOBAL_NUMERIC_COUNT,
    HISTORY_ID_FIELDS,
    HISTORY_NUMERIC_NAMES,
    INTERACTION_VOCAB_SIZES,
    POKEMON_ID_FIELDS,
    POKEMON_NUMERIC_COUNT,
    POKEMON_NUMERIC_NAMES,
)
from pokemon_battler.models.interaction_modeling import InteractionPolicyHead
from pokemon_battler.models.sequence_policy import (
    BELIEF_ITEM_BUCKETS,
    DEFAULT_GAMMAS,
    DEFAULT_VALUE_BINS,
    DEFAULT_VALUE_MAX,
    DEFAULT_VALUE_MIN,
    SEQUENCE_CONFIG_FILENAME,
    SEQUENCE_POLICY_FILENAME,
    SEQUENCE_POLICY_SCHEMA,
    BattleSequenceConfig,
    BattleSequencePolicy,
    belief_item_bucket,
    has_sequence_policy,
    load_sequence_policy,
    make_value_support,
    save_sequence_policy,
    two_hot_encode,
    two_hot_expected_value,
)

_MECHANICS_NS = dict(MECHANICS_IDENTITY_FIELDS)
_GLOBAL_ID_NS = tuple(ns for _, ns in GLOBAL_ID_FIELDS)
_STATE_CAND_ID_NS = tuple(_MECHANICS_NS[name] for name in STATE_SHARED_IDENTITY_NAMES)
_ACTION_CAND_ID_NS = tuple(_MECHANICS_NS[name] for name in ACTION_SPECIFIC_IDENTITY_NAMES)
_POKEMON_ID_NS = tuple(ns for _, ns in POKEMON_ID_FIELDS)
_HISTORY_ID_NS = tuple(ns for _, ns in HISTORY_ID_FIELDS)

_PRESENT_IDX = POKEMON_NUMERIC_NAMES.index("present")
_PLAYER_SIDE_IDX = POKEMON_NUMERIC_NAMES.index("player_side")
_ACTIVE_IDX = POKEMON_NUMERIC_NAMES.index("active")
_FAINTED_IDX = POKEMON_NUMERIC_NAMES.index("fainted")
_TERASTALLIZED_IDX = POKEMON_NUMERIC_NAMES.index("terastallized")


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
    generator: torch.Generator,
    leading_shape: tuple[int, ...],
    namespaces: tuple[str, ...],
) -> torch.Tensor:
    columns = [
        torch.randint(
            1,
            max(2, INTERACTION_VOCAB_SIZES[ns]),
            leading_shape,
            generator=generator,
            dtype=torch.long,
        )
        for ns in namespaces
    ]
    return torch.stack(columns, dim=-1)


def _make_synthetic_batch(
    batch_size: int = 2,
    seq_len: int = 6,
    *,
    seed: int = 123,
    device: torch.device | str = "cpu",
    player_present_counts: tuple[int, ...] | None = None,
    opp_present_counts: tuple[int, ...] | None = None,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)

    global_numeric = torch.randn(batch_size, seq_len, GLOBAL_NUMERIC_COUNT, generator=g) * 0.5
    global_ids = _rand_ids(g, (batch_size, seq_len), _GLOBAL_ID_NS)

    pokemon_numeric = (
        torch.randn(batch_size, seq_len, 12, POKEMON_NUMERIC_COUNT, generator=g) * 0.5
    )
    pokemon_ids = _rand_ids(g, (batch_size, seq_len, 12), _POKEMON_ID_NS)
    pokemon_mask = torch.ones(batch_size, seq_len, 12, dtype=torch.bool)

    # Set clean side, present, active, fainted, terastallized flags.
    pokemon_numeric[..., _PRESENT_IDX] = 1.0
    pokemon_numeric[..., :6, _PLAYER_SIDE_IDX] = 1.0
    pokemon_numeric[..., 6:, _PLAYER_SIDE_IDX] = 0.0
    pokemon_numeric[..., _ACTIVE_IDX] = 0.0
    pokemon_numeric[..., _FAINTED_IDX] = 0.0
    pokemon_numeric[..., _TERASTALLIZED_IDX] = 0.0

    for b in range(batch_size):
        p_count = player_present_counts[b] if player_present_counts is not None else 6
        o_count = opp_present_counts[b] if opp_present_counts is not None else 6
        if p_count < 6:
            pokemon_mask[b, :, p_count:6] = False
            pokemon_numeric[b, :, p_count:6, :] = 0.0
            pokemon_ids[b, :, p_count:6, :] = 0
        if o_count < 6:
            pokemon_mask[b, :, 6 + o_count : 12] = False
            pokemon_numeric[b, :, 6 + o_count : 12, :] = 0.0
            pokemon_ids[b, :, 6 + o_count : 12, :] = 0
        for t in range(seq_len):
            active_p = int(torch.randint(0, p_count, (1,), generator=g).item())
            active_o = int(torch.randint(0, o_count, (1,), generator=g).item())
            pokemon_numeric[b, t, active_p, _ACTIVE_IDX] = 1.0
            pokemon_numeric[b, t, 6 + active_o, _ACTIVE_IDX] = 1.0
            if t >= seq_len // 2 and o_count > 0:
                pokemon_numeric[b, t, 6 + active_o, _TERASTALLIZED_IDX] = 1.0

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

    for b in range(batch_size):
        p_count = player_present_counts[b] if player_present_counts is not None else 6
        for t in range(seq_len):
            active_p = int(pokemon_numeric[b, t, :6, _ACTIVE_IDX].argmax().item())
            bench_slots = [s for s in range(p_count) if s != active_p]
            # Enable 2-4 moves, available switches, and 2 Tera moves on even turns.
            move_count = 2 + (b + t) % 3
            for m in range(move_count):
                candidate_mask[b, t, m] = True
                candidate_actor_slot[b, t, m] = active_p
            for idx, slot in enumerate(bench_slots[:5]):
                if (idx + t) % 2 == 0 or idx == 0:
                    candidate_mask[b, t, 4 + idx] = True
                    candidate_actor_slot[b, t, 4 + idx] = slot
            if (b + t) % 2 == 0:
                for m in range(min(move_count, 2)):
                    candidate_mask[b, t, 9 + m] = True
                    candidate_actor_slot[b, t, 9 + m] = active_p

    # Zero out illegal candidate features for realism.
    action_candidate_numeric = action_candidate_numeric * candidate_mask.unsqueeze(-1)
    action_candidate_ids = action_candidate_ids * candidate_mask.unsqueeze(-1).long()

    history_numeric = (
        torch.randn(batch_size, seq_len, 4, len(HISTORY_NUMERIC_NAMES), generator=g) * 0.5
    )
    history_ids = _rand_ids(g, (batch_size, seq_len, 4), _HISTORY_ID_NS)
    history_mask = torch.ones(batch_size, seq_len, 4, dtype=torch.bool)
    history_mask[:, 0, :] = False  # Turn 0 has no prior history event.
    history_numeric[:, 0, :, :] = 0.0
    history_ids[:, 0, :, :] = 0

    previous_actions = torch.randint(0, ACTION_COUNT, (batch_size, seq_len), generator=g)
    previous_actions[:, 0] = PREVIOUS_ACTION_SENTINEL
    previous_rewards = torch.randn(batch_size, seq_len, generator=g) * 0.2
    previous_rewards[:, 0] = 0.0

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
        "previous_actions": previous_actions,
        "previous_rewards": previous_rewards,
        "sequence_mask": torch.ones(batch_size, seq_len, dtype=torch.bool),
    }
    target_device = torch.device(device)
    return {k: v.to(target_device) for k, v in batch.items()}


class SequencePolicyTests(unittest.TestCase):
    def test_config_roundtrip_and_validation(self) -> None:
        cfg = BattleSequenceConfig(
            d_model=128,
            nhead=4,
            spatial_layers=3,
            temporal_layers=5,
            feedforward_size=512,
            dropout=0.15,
            identity_embedding_size=12,
            gammas=(0.9, 0.99),
            num_value_bins=41,
            value_min=-1.5,
            value_max=1.5,
            belief_item_buckets=256,
            max_seq_len=128,
            gradient_checkpointing=True,
        )
        serialized = cfg.to_dict()
        self.assertEqual(serialized["schema"], SEQUENCE_POLICY_SCHEMA)
        restored = BattleSequenceConfig.from_dict(serialized)
        self.assertEqual(restored, cfg)

        # Schema validation rejects missing or mismatched schema.
        bad_schema = dict(serialized, schema="unknown-schema")
        with self.assertRaisesRegex(ValueError, "schema"):
            BattleSequenceConfig.from_dict(bad_schema)
        missing_schema = {k: v for k, v in serialized.items() if k != "schema"}
        with self.assertRaisesRegex(ValueError, "schema"):
            BattleSequenceConfig.from_dict(missing_schema)

        # Hyperparameter validation.
        with self.assertRaises(ValueError):
            BattleSequenceConfig(d_model=64, nhead=6)
        with self.assertRaises(ValueError):
            BattleSequenceConfig(d_model=12, nhead=4)  # head_dim=3 (odd, invalid for RoPE)
        with self.assertRaises(ValueError):
            BattleSequenceConfig(gammas=())
        with self.assertRaises(ValueError):
            BattleSequenceConfig(value_min=1.0, value_max=1.0)

    def test_belief_item_bucket(self) -> None:
        raw = torch.tensor([0, 1, 2, 511, 512, 513, 16383], dtype=torch.uint16)
        bucketed = belief_item_bucket(raw)
        self.assertEqual(bucketed.dtype, torch.long)
        self.assertEqual(bucketed.tolist(), [0, 1, 2, 511, 1, 2, 31])
        self.assertTrue(bool((bucketed >= 0).all() and (bucketed < BELIEF_ITEM_BUCKETS).all()))

    def test_two_hot_encode_decode_roundtrip(self) -> None:
        support = make_value_support(DEFAULT_VALUE_BINS, DEFAULT_VALUE_MIN, DEFAULT_VALUE_MAX)
        self.assertEqual(tuple(support.shape), (DEFAULT_VALUE_BINS,))
        self.assertAlmostEqual(float(support[0]), DEFAULT_VALUE_MIN, places=6)
        self.assertAlmostEqual(float(support[-1]), DEFAULT_VALUE_MAX, places=6)

        values = torch.tensor(
            [
                -2.5,
                DEFAULT_VALUE_MIN,
                -1.176,
                -0.731,
                -0.01,
                0.0,
                0.01,
                0.423,
                1.199,
                DEFAULT_VALUE_MAX,
                5.0,
            ],
            dtype=torch.float32,
        )
        probs = two_hot_encode(values, support)
        self.assertEqual(tuple(probs.shape), (len(values), DEFAULT_VALUE_BINS))
        self.assertTrue(bool((probs >= 0.0).all()))
        self.assertTrue(torch.allclose(probs.sum(dim=-1), torch.ones_like(values), atol=1e-6))
        # At most two non-zero bins per encoded scalar.
        self.assertTrue(bool(((probs > 0).sum(dim=-1) <= 2).all()))

        expected = (probs * support).sum(dim=-1)
        clamped = values.clamp(DEFAULT_VALUE_MIN, DEFAULT_VALUE_MAX)
        self.assertTrue(torch.allclose(expected, clamped, atol=1e-6))

        # Exact round-trip through two_hot_expected_value using log-probabilities.
        logits = torch.where(probs > 0, probs.clamp_min(1e-30).log(), torch.full_like(probs, -1e9))
        decoded = two_hot_expected_value(logits, support)
        self.assertTrue(torch.allclose(decoded, clamped, atol=1e-5))

        # 2D and 0D inputs preserve leading shape.
        grid = torch.linspace(-1.5, 1.5, 12).reshape(3, 4)
        grid_probs = two_hot_encode(grid, support)
        self.assertEqual(tuple(grid_probs.shape), (3, 4, DEFAULT_VALUE_BINS))
        self.assertTrue(
            torch.allclose(
                (grid_probs * support).sum(dim=-1),
                grid.clamp(DEFAULT_VALUE_MIN, DEFAULT_VALUE_MAX),
                atol=1e-6,
            )
        )
        scalar_probs = two_hot_encode(torch.tensor(0.37), support)
        self.assertEqual(tuple(scalar_probs.shape), (DEFAULT_VALUE_BINS,))
        self.assertAlmostEqual(float((scalar_probs * support).sum().item()), 0.37, places=6)

    def test_causal_masking_zero_future_leakage(self) -> None:
        torch.manual_seed(7)
        model = BattleSequencePolicy(_small_config()).eval()
        batch = _make_synthetic_batch(batch_size=2, seq_len=6, seed=11)

        with torch.no_grad():
            base_out = model(batch)

        # Perturb turns t+1..T-1 and verify turns 0..t are completely unaffected (< 1e-6).
        keys_to_check = (
            "action_log_probs",
            "candidate_scores",
            "family_logits",
            "q1_logits",
            "q2_logits",
            "v_logits",
            "q1_values",
            "q2_values",
            "v_values",
            "belief_item_logits",
            "belief_ability_logits",
            "belief_tera_logits",
            "belief_move_logits",
            "belief_state",
        )
        for t in (0, 2, 4):
            perturbed = {k: v.clone() for k, v in batch.items()}
            perturbed["global_numeric"][:, t + 1 :] += 3.5
            perturbed["pokemon_numeric"][:, t + 1 :, :, 8:15] += 2.0
            perturbed["state_candidate_numeric"][:, t + 1 :] -= 4.0
            perturbed["action_candidate_numeric"][:, t + 1 :] *= -2.0
            perturbed["previous_rewards"][:, t + 1 :] += 1.5
            perturbed["previous_actions"][:, t + 1 :] = (
                perturbed["previous_actions"][:, t + 1 :] + 3
            ) % ACTION_COUNT

            with torch.no_grad():
                pert_out = model(perturbed)

            for key in keys_to_check:
                a = base_out[key][:, : t + 1]
                b = pert_out[key][:, : t + 1]
                # Compare finite entries (masked -inf entries must match in position too).
                self.assertTrue(
                    torch.equal(torch.isfinite(a), torch.isfinite(b)),
                    f"Finiteness mismatch on {key} at t={t}",
                )
                finite = torch.isfinite(a)
                max_diff = (a[finite] - b[finite]).abs().max().item()
                self.assertLess(
                    max_diff,
                    1e-6,
                    f"Future perturbation at t+1={t + 1} leaked into turn <= {t} for {key}: {max_diff}",
                )

            # Confirm turn t+1 itself DID change.
            diff_future = (
                base_out["v_values"][:, t + 1] - pert_out["v_values"][:, t + 1]
            ).abs().max().item()
            self.assertGreater(diff_future, 1e-3)

        # Also confirm past turns DO influence future turns (temporal attention is active).
        past_pert = {k: v.clone() for k, v in batch.items()}
        past_pert["global_numeric"][:, 0] += 5.0
        with torch.no_grad():
            past_out = model(past_pert)
        diff_downstream = (
            base_out["belief_state"][:, 1:] - past_out["belief_state"][:, 1:]
        ).abs().max().item()
        self.assertGreater(diff_downstream, 1e-3)

    def test_kv_cache_exact_parity_single_step_and_chunked(self) -> None:
        torch.manual_seed(17)
        # Test with max_seq_len=4 while stepping T=8 to also exercise dynamic RoPE extension!
        model = BattleSequencePolicy(_small_config(max_seq_len=4)).eval()
        seq_len = 8
        batch = _make_synthetic_batch(batch_size=2, seq_len=seq_len, seed=29)

        with torch.no_grad():
            full_out = model(batch)

            # Step-by-step via step() across t=0..7.
            kv_cache = None
            step_outputs: list[dict[str, torch.Tensor]] = []
            for t in range(seq_len):
                turn_batch = {k: v[:, t] for k, v in batch.items()}
                out_t = model.step(turn_batch, kv_cache=kv_cache)
                kv_cache = out_t.pop("kv_cache")
                self.assertEqual(len(kv_cache), model.config.temporal_layers)
                self.assertEqual(kv_cache[0][0].shape[2], t + 1)
                step_outputs.append(out_t)

        compare_keys = (
            "action_log_probs",
            "candidate_scores",
            "family_logits",
            "q1_logits",
            "q2_logits",
            "v_logits",
            "q1_values",
            "q2_values",
            "v_values",
            "belief_item_logits",
            "belief_ability_logits",
            "belief_tera_logits",
            "belief_move_logits",
            "turn_summary",
            "belief_state",
        )
        for key in compare_keys:
            stacked = torch.stack([step_outputs[t][key] for t in range(seq_len)], dim=1)
            expected = full_out[key]
            self.assertEqual(stacked.shape, expected.shape, f"Shape mismatch on {key}")
            self.assertTrue(torch.equal(torch.isfinite(stacked), torch.isfinite(expected)))
            finite = torch.isfinite(expected)
            max_diff = (stacked[finite] - expected[finite]).abs().max().item()
            self.assertLess(
                max_diff,
                1e-4,
                f"KV-cache step() mismatch on {key}: max_diff={max_diff}",
            )

        # Also test multi-turn chunked KV-cache: [0:3] then [3:8] (exercises T_new > 1 path).
        with torch.no_grad():
            chunk1 = {k: v[:, :3] for k, v in batch.items()}
            chunk2 = {k: v[:, 3:] for k, v in batch.items()}
            out1 = model(chunk1, use_cache=True)
            out2 = model(chunk2, kv_cache=out1["kv_cache"], use_cache=True)

        for key in compare_keys:
            combined = torch.cat((out1[key], out2[key]), dim=1)
            expected = full_out[key]
            finite = torch.isfinite(expected)
            max_diff = (combined[finite] - expected[finite]).abs().max().item()
            self.assertLess(
                max_diff,
                1e-4,
                f"Chunked KV-cache mismatch on {key}: max_diff={max_diff}",
            )

    def test_roster_permutation_invariance_and_belief_equivariance(self) -> None:
        torch.manual_seed(23)
        model = BattleSequencePolicy(_small_config()).eval()
        batch = _make_synthetic_batch(
            batch_size=2,
            seq_len=5,
            seed=37,
            player_present_counts=(6, 4),
            opp_present_counts=(6, 5),
        )

        # Permute player slots 0..5 and opponent slots 6..11 independently.
        p_perm = torch.tensor([3, 5, 0, 4, 1, 2], dtype=torch.long)
        o_perm = torch.tensor([4, 1, 5, 2, 0, 3], dtype=torch.long)
        full_perm = torch.cat((p_perm, o_perm + 6), dim=0)

        # Inverse permutation maps old player slot -> new player slot.
        p_inv = torch.empty_like(p_perm)
        p_inv[p_perm] = torch.arange(6, dtype=torch.long)

        permuted = {k: v.clone() for k, v in batch.items()}
        permuted["pokemon_numeric"] = batch["pokemon_numeric"][:, :, full_perm, :]
        permuted["pokemon_ids"] = batch["pokemon_ids"][:, :, full_perm, :]
        permuted["pokemon_mask"] = batch["pokemon_mask"][:, :, full_perm]

        old_slots = batch["candidate_actor_slot"]
        new_slots = torch.where(
            old_slots >= 0,
            p_inv[old_slots.clamp(min=0)],
            old_slots,
        )
        permuted["candidate_actor_slot"] = new_slots

        with torch.no_grad():
            out_orig = model(batch)
            out_perm = model(permuted)

        for key in (
            "action_log_probs",
            "candidate_scores",
            "family_logits",
            "q1_values",
            "q2_values",
            "v_values",
            "belief_state",
        ):
            a = out_orig[key]
            b = out_perm[key]
            self.assertTrue(torch.equal(torch.isfinite(a), torch.isfinite(b)))
            finite = torch.isfinite(a)
            max_diff = (a[finite] - b[finite]).abs().max().item()
            self.assertLess(
                max_diff,
                1e-5,
                f"Roster permutation broke invariance on {key}: max_diff={max_diff}",
            )

        # Opponent belief heads must be strictly equivariant to o_perm!
        for key in (
            "belief_item_logits",
            "belief_ability_logits",
            "belief_tera_logits",
            "belief_move_logits",
        ):
            expected_perm = out_orig[key][:, :, o_perm, :]
            max_diff = (expected_perm - out_perm[key]).abs().max().item()
            self.assertLess(
                max_diff,
                1e-5,
                f"Opponent permutation broke equivariance on {key}: max_diff={max_diff}",
            )

    def test_legal_action_masking_and_hierarchical_parity(self) -> None:
        torch.manual_seed(31)
        model = BattleSequencePolicy(_small_config()).eval()
        batch = _make_synthetic_batch(batch_size=2, seq_len=5, seed=41)

        # Construct diverse legal masks: moves-only, switches-only, tera-only, single action,
        # and an all-False padded turn.
        mask = torch.zeros(2, 5, ACTION_COUNT, dtype=torch.bool)
        mask[0, 0, [0, 1, 2]] = True  # moves only
        mask[0, 1, [4, 6, 8]] = True  # switches only
        mask[0, 2, [9, 11]] = True  # tera only
        mask[0, 3, [5]] = True  # single legal action
        # mask[0, 4] stays all-False (padded turn)
        mask[1, 0, :] = True  # all 13 legal
        mask[1, 1, [0, 4, 9]] = True  # one per family
        mask[1, 2, [1, 3, 5, 7, 10, 12]] = True
        mask[1, 3, [0, 9]] = True  # moves + tera
        mask[1, 4, [2]] = True

        actor_slot = torch.full((2, 5, ACTION_COUNT), -1, dtype=torch.long)
        actor_slot[mask] = 0
        batch["candidate_mask"] = mask
        batch["candidate_actor_slot"] = actor_slot
        batch["sequence_mask"][0, 4] = False

        with torch.no_grad():
            out = model(batch)

        action_lp = out["action_log_probs"]
        cand_scores = out["candidate_scores"]
        fam_logits = out["family_logits"]
        fam_legal = out["family_legal_mask"]
        q1_vals = out["q1_values"]
        q2_vals = out["q2_values"]

        # Illegal actions must have -inf log-probs, candidate scores, and Q-values.
        self.assertTrue(bool(torch.isneginf(action_lp[~mask]).all()))
        self.assertTrue(bool(torch.isneginf(cand_scores[~mask]).all()))
        self.assertTrue(bool(torch.isneginf(q1_vals[~mask]).all()))
        self.assertTrue(bool(torch.isneginf(q2_vals[~mask]).all()))

        # Legal actions must be finite.
        self.assertTrue(bool(torch.isfinite(action_lp[mask]).all()))
        self.assertTrue(bool(torch.isfinite(q1_vals[mask]).all()))
        self.assertTrue(bool(torch.isfinite(q2_vals[mask]).all()))

        # Illegal families must have -inf family_logits.
        self.assertTrue(bool(torch.isneginf(fam_logits[~fam_legal]).all()))
        self.assertTrue(bool(torch.isfinite(fam_logits[fam_legal]).all()))

        # Probabilities sum to 1.0 on every valid turn and 0.0 on the all-False padded turn (zero NaNs).
        prob_sums = action_lp.exp().sum(dim=-1)
        self.assertFalse(bool(torch.isnan(action_lp).any()))
        valid_turns = mask.any(dim=-1)
        self.assertTrue(
            torch.allclose(prob_sums[valid_turns], torch.ones_like(prob_sums[valid_turns]), atol=1e-6)
        )
        self.assertEqual(float(prob_sums[0, 4].item()), 0.0)

        # Verify exact parity with InteractionPolicyHead._hierarchical_log_probabilities on valid turns.
        raw_scores = torch.randn(9, ACTION_COUNT)
        raw_family = torch.randn(9, 3)
        flat_valid_mask = mask[valid_turns]
        ref_lp, ref_fam = InteractionPolicyHead._hierarchical_log_probabilities(
            raw_scores, raw_family, flat_valid_mask
        )
        seq_lp, seq_fam, _ = model._hierarchical_log_probabilities(
            raw_scores, raw_family, flat_valid_mask
        )
        self.assertTrue(
            torch.allclose(
                seq_lp[flat_valid_mask], ref_lp[flat_valid_mask], atol=1e-6
            )
        )
        ref_fam_legal = InteractionPolicyHead._family_legal_mask(flat_valid_mask)
        self.assertTrue(
            torch.allclose(
                seq_fam[ref_fam_legal], ref_fam[ref_fam_legal], atol=1e-6
            )
        )

    def test_team_preview_zero_leakage_and_masking(self) -> None:
        torch.manual_seed(43)
        model = BattleSequencePolicy(_small_config()).eval()
        batch = _make_synthetic_batch(
            batch_size=3,
            seq_len=1,
            seed=53,
            player_present_counts=(6, 4, 5),
            opp_present_counts=(6, 6, 3),
        )
        poke_num = batch["pokemon_numeric"][:, 0]
        poke_ids = batch["pokemon_ids"][:, 0]
        poke_mask = batch["pokemon_mask"][:, 0]

        with torch.no_grad():
            base_logits = model.predict_team_preview(poke_num, poke_ids, poke_mask)

        self.assertEqual(tuple(base_logits.shape), (3, 6))
        own_mask = poke_mask[:, :6]
        self.assertTrue(bool(torch.isfinite(base_logits[own_mask]).all()))
        self.assertTrue(bool(torch.isneginf(base_logits[~own_mask]).all()))

        # 1) Perturb EVERY private/battle-only opponent field (item, ability, tera_type,
        #    status, moves, active, revealed, fainted, hp_fraction, boosts, matchup, effects).
        opp_pert_num = poke_num.clone()
        opp_pert_ids = poke_ids.clone()
        opp_keep_num = {"present", "player_side", "base_hp", "base_atk", "base_def", "base_spa", "base_spd", "base_spe"}
        for idx, name in enumerate(POKEMON_NUMERIC_NAMES):
            if name not in opp_keep_num:
                opp_pert_num[:, 6:, idx] = 99.0 if idx % 2 == 0 else -77.0
        opp_keep_id = {"species", "type_1", "type_2"}
        for idx, (name, ns) in enumerate(POKEMON_ID_FIELDS):
            if name not in opp_keep_id:
                opp_pert_ids[:, 6:, idx] = (opp_pert_ids[:, 6:, idx] + 5) % max(
                    2, INTERACTION_VOCAB_SIZES[ns]
                )

        with torch.no_grad():
            opp_pert_logits = model.predict_team_preview(opp_pert_num, opp_pert_ids, poke_mask)

        self.assertEqual(
            float((base_logits[own_mask] - opp_pert_logits[own_mask]).abs().max().item()),
            0.0,
        )

        # 2) Flip which player slot has active=1 AND perturb player battle-only fields
        #    (hp_fraction, boosts, matchup, effects, status).
        player_pert_num = poke_num.clone()
        player_pert_ids = poke_ids.clone()
        player_pert_num[:, :6, _ACTIVE_IDX] = 0.0
        player_pert_num[:, 3, _ACTIVE_IDX] = 1.0  # Flip lead to slot 3.
        player_pert_num[:, :6, POKEMON_NUMERIC_NAMES.index("hp_fraction")] = 0.12
        player_pert_num[:, :6, POKEMON_NUMERIC_NAMES.index("atk_stage")] = -0.5
        player_pert_num[:, :6, POKEMON_NUMERIC_NAMES.index("best_damage_pressure")] = 0.99
        player_pert_num[:, :6, POKEMON_NUMERIC_NAMES.index("effect_substitute")] = 1.0
        player_pert_ids[:, :6, [n for n, _ in POKEMON_ID_FIELDS].index("status")] = 3

        with torch.no_grad():
            player_pert_logits = model.predict_team_preview(
                player_pert_num, player_pert_ids, poke_mask
            )

        self.assertEqual(
            float((base_logits[own_mask] - player_pert_logits[own_mask]).abs().max().item()),
            0.0,
        )

        # 3) Confirm legal preview fields (opponent species/base stats and player item/moves)
        #    DO affect logits.
        legal_pert_ids = poke_ids.clone()
        legal_pert_ids[:, 6, 0] = (
            legal_pert_ids[:, 6, 0] % (INTERACTION_VOCAB_SIZES["species"] - 1)
        ) + 1
        if torch.equal(legal_pert_ids[:, 6, 0], poke_ids[:, 6, 0]):
            legal_pert_ids[:, 6, 0] = (
                legal_pert_ids[:, 6, 0] % (INTERACTION_VOCAB_SIZES["species"] - 2)
            ) + 2
        with torch.no_grad():
            species_pert_logits = model.predict_team_preview(
                poke_num, legal_pert_ids, poke_mask
            )
        self.assertGreater(
            float((base_logits[own_mask] - species_pert_logits[own_mask]).abs().max().item()),
            1e-6,
        )

        opp_stat_pert_num = poke_num.clone()
        opp_stat_pert_num[:, 6:, POKEMON_NUMERIC_NAMES.index("base_spe")] += 0.5
        with torch.no_grad():
            stat_pert_logits = model.predict_team_preview(
                opp_stat_pert_num, legal_pert_ids, poke_mask
            )
        self.assertGreater(
            float((base_logits[own_mask] - stat_pert_logits[own_mask]).abs().max().item()),
            1e-3,
        )

        own_move_pert_ids = poke_ids.clone()
        move1_idx = [n for n, _ in POKEMON_ID_FIELDS].index("move_1")
        own_move_pert_ids[:, 0, move1_idx] = (
            own_move_pert_ids[:, 0, move1_idx] % (INTERACTION_VOCAB_SIZES["move"] - 1)
        ) + 1
        with torch.no_grad():
            own_move_logits = model.predict_team_preview(
                poke_num, own_move_pert_ids, poke_mask
            )
        self.assertGreater(
            float((base_logits[own_mask] - own_move_logits[own_mask]).abs().max().item()),
            1e-6,
        )

        # 4) Confirm team preview is equivariant over player slots and invariant over opponent slots.
        p_perm = torch.tensor([2, 0, 5, 1, 4, 3], dtype=torch.long)
        o_perm = torch.tensor([5, 3, 1, 4, 0, 2], dtype=torch.long)
        full_perm = torch.cat((p_perm, o_perm + 6), dim=0)
        with torch.no_grad():
            perm_logits = model.predict_team_preview(
                poke_num[:, full_perm, :],
                poke_ids[:, full_perm, :],
                poke_mask[:, full_perm],
            )
        expected_perm = base_logits[:, p_perm]
        perm_own_mask = own_mask[:, p_perm]
        self.assertLess(
            float((expected_perm[perm_own_mask] - perm_logits[perm_own_mask]).abs().max().item()),
            1e-5,
        )

    def test_forward_backward_all_parameters_cpu_and_bf16_gpu(self) -> None:
        configs_and_devices: list[tuple[str, bool, bool]] = [
            ("cpu", False, False),
            ("cpu", False, True),
        ]
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            configs_and_devices.append(("cuda", True, False))
            configs_and_devices.append(("cuda", True, True))

        for device_name, use_bf16, use_ckpt in configs_and_devices:
            with self.subTest(device=device_name, bf16=use_bf16, checkpointing=use_ckpt):
                torch.manual_seed(61)
                cfg = _small_config(dropout=0.1, gradient_checkpointing=use_ckpt)
                model = BattleSequencePolicy(cfg).to(device_name).train()
                batch = _make_synthetic_batch(batch_size=2, seq_len=5, seed=71, device=device_name)

                # Make sure every action family and role appears across the batch.
                action_targets = batch["candidate_mask"].float().argmax(dim=-1)
                family_targets = model._action_family_by_id[action_targets]
                support = make_value_support(
                    cfg.num_value_bins, cfg.value_min, cfg.value_max, device=device_name
                )
                g_count = len(cfg.gammas)
                scalar_targets = torch.linspace(-0.8, 0.8, 2 * 5 * g_count, device=device_name).reshape(
                    2, 5, g_count
                )
                two_hot_targets = two_hot_encode(scalar_targets, support)  # [B, T, G, K]

                item_targets = torch.randint(
                    0, cfg.belief_item_buckets, (2, 5, 6), device=device_name
                )
                ability_targets = torch.randint(
                    0, INTERACTION_VOCAB_SIZES["ability"], (2, 5, 6), device=device_name
                )
                tera_targets = torch.randint(
                    0, INTERACTION_VOCAB_SIZES["type"], (2, 5, 6), device=device_name
                )
                move_targets = torch.zeros(
                    2, 5, 6, INTERACTION_VOCAB_SIZES["move"], device=device_name
                )
                move_targets[:, :, :, 1] = 1.0
                preview_targets = torch.zeros(2, dtype=torch.long, device=device_name)

                autocast_ctx = (
                    torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                    if use_bf16
                    else torch.autocast(device_type="cpu", enabled=False)
                )
                with autocast_ctx:
                    out = model(batch)
                    policy_loss = F.nll_loss(
                        out["action_log_probs"].reshape(-1, ACTION_COUNT),
                        action_targets.reshape(-1),
                    )
                    family_loss = F.cross_entropy(
                        out["family_logits"].reshape(-1, 3),
                        family_targets.reshape(-1),
                    )
                    # Gather chosen-action Q1/Q2 distributions for two-hot cross-entropy.
                    gather_idx = (
                        action_targets[:, :, None, None, None]
                        .expand(-1, -1, 1, g_count, cfg.num_value_bins)
                    )
                    q1_chosen = out["q1_logits"].gather(2, gather_idx).squeeze(2)
                    q2_chosen = out["q2_logits"].gather(2, gather_idx).squeeze(2)
                    q1_loss = -(
                        two_hot_targets * F.log_softmax(q1_chosen.float(), dim=-1)
                    ).sum(dim=-1).mean()
                    q2_loss = -(
                        two_hot_targets * F.log_softmax(q2_chosen.float(), dim=-1)
                    ).sum(dim=-1).mean()
                    v_loss = -(
                        two_hot_targets * F.log_softmax(out["v_logits"].float(), dim=-1)
                    ).sum(dim=-1).mean()

                    b_item = F.cross_entropy(
                        out["belief_item_logits"].float().reshape(-1, cfg.belief_item_buckets),
                        item_targets.reshape(-1),
                    )
                    b_abil = F.cross_entropy(
                        out["belief_ability_logits"].float().reshape(-1, INTERACTION_VOCAB_SIZES["ability"]),
                        ability_targets.reshape(-1),
                    )
                    b_tera = F.cross_entropy(
                        out["belief_tera_logits"].float().reshape(-1, INTERACTION_VOCAB_SIZES["type"]),
                        tera_targets.reshape(-1),
                    )
                    b_move = F.binary_cross_entropy_with_logits(
                        out["belief_move_logits"].float(),
                        move_targets,
                    )

                    preview_logits = model.predict_team_preview(
                        batch["pokemon_numeric"][:, 0],
                        batch["pokemon_ids"][:, 0],
                        batch["pokemon_mask"][:, 0],
                    )
                    preview_loss = F.cross_entropy(preview_logits, preview_targets)

                    total_loss = (
                        policy_loss
                        + family_loss
                        + q1_loss
                        + q2_loss
                        + v_loss
                        + b_item
                        + b_abil
                        + b_tera
                        + b_move
                        + preview_loss
                    )

                self.assertTrue(bool(torch.isfinite(total_loss).item()))
                total_loss.backward()

                for name, param in model.named_parameters():
                    self.assertIsNotNone(
                        param.grad, f"Missing gradient on parameter {name}"
                    )
                    assert param.grad is not None
                    self.assertTrue(
                        bool(torch.isfinite(param.grad).all().item()),
                        f"Non-finite gradient on parameter {name}",
                    )

        # Also test direct bf16 weights inference on CUDA (if available).
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            model_bf16 = BattleSequencePolicy(_small_config()).to(
                device="cuda", dtype=torch.bfloat16
            ).eval()
            batch_gpu = _make_synthetic_batch(batch_size=2, seq_len=4, seed=79, device="cuda")
            with torch.no_grad():
                out_bf16 = model_bf16(batch_gpu)
                preview_bf16 = model_bf16.predict_team_preview(
                    batch_gpu["pokemon_numeric"][:, 0],
                    batch_gpu["pokemon_ids"][:, 0],
                    batch_gpu["pokemon_mask"][:, 0],
                )
            self.assertEqual(out_bf16["action_log_probs"].dtype, torch.float32)
            self.assertEqual(out_bf16["v_values"].dtype, torch.float32)
            self.assertTrue(bool(torch.isfinite(out_bf16["v_values"]).all()))
            self.assertTrue(bool(torch.isfinite(preview_bf16).all()))

    def test_save_and_load_safetensors_exact_parity(self) -> None:
        torch.manual_seed(83)
        cfg = _small_config(gammas=DEFAULT_GAMMAS, num_value_bins=DEFAULT_VALUE_BINS)
        model = BattleSequencePolicy(cfg).eval()
        batch = _make_synthetic_batch(batch_size=2, seq_len=4, seed=89)

        with torch.no_grad():
            expected_out = model(batch)
            expected_preview = model.predict_team_preview(
                batch["pokemon_numeric"][:, 0],
                batch["pokemon_ids"][:, 0],
                batch["pokemon_mask"][:, 0],
            )

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp) / "seq_ckpt"
            self.assertFalse(has_sequence_policy(None))
            self.assertFalse(has_sequence_policy(ckpt_dir))

            save_sequence_policy(model, ckpt_dir)
            self.assertTrue(has_sequence_policy(ckpt_dir))
            self.assertTrue((ckpt_dir / SEQUENCE_POLICY_FILENAME).is_file())
            self.assertTrue((ckpt_dir / SEQUENCE_CONFIG_FILENAME).is_file())

            saved_cfg = json.loads((ckpt_dir / SEQUENCE_CONFIG_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(saved_cfg["schema"], SEQUENCE_POLICY_SCHEMA)

            reloaded = load_sequence_policy(ckpt_dir, torch.device("cpu")).eval()
            self.assertEqual(reloaded.config, model.config)

            orig_state = model.state_dict()
            loaded_state = reloaded.state_dict()
            self.assertEqual(set(orig_state.keys()), set(loaded_state.keys()))
            for key in orig_state:
                self.assertTrue(
                    torch.equal(orig_state[key], loaded_state[key]),
                    f"Weight mismatch on {key}",
                )

            with torch.no_grad():
                reloaded_out = reloaded(batch)
                reloaded_preview = reloaded.predict_team_preview(
                    batch["pokemon_numeric"][:, 0],
                    batch["pokemon_ids"][:, 0],
                    batch["pokemon_mask"][:, 0],
                )

            for key, expected in expected_out.items():
                actual = reloaded_out[key]
                self.assertTrue(
                    torch.equal(torch.isfinite(expected), torch.isfinite(actual)),
                    f"Reloaded finiteness mismatch on {key}",
                )
                finite = torch.isfinite(expected)
                self.assertTrue(
                    torch.equal(expected[finite], actual[finite]),
                    f"Reloaded output mismatch on {key}",
                )
            self.assertTrue(torch.equal(expected_preview, reloaded_preview))

    def test_derived_scalars_optional_defaults_and_compact_collation(self) -> None:
        torch.manual_seed(97)
        model = BattleSequencePolicy(_small_config()).eval()

        # 1) Optional previous_actions / previous_rewards / sequence_mask defaults match explicit sentinel/0.
        batch = _make_synthetic_batch(batch_size=2, seq_len=3, seed=101)
        batch["previous_actions"].fill_(PREVIOUS_ACTION_SENTINEL)
        batch["previous_rewards"].zero_()
        minimal = {
            k: v
            for k, v in batch.items()
            if k not in {"previous_actions", "previous_rewards", "sequence_mask"}
        }
        with torch.no_grad():
            out_explicit = model(batch)
            out_minimal = model(minimal)
        self.assertTrue(
            torch.allclose(out_explicit["v_values"], out_minimal["v_values"], atol=1e-6)
        )

        # Negative previous_actions maps to sentinel (13), not move 0.
        neg_prev = {k: v.clone() for k, v in batch.items()}
        neg_prev["previous_actions"].fill_(-1)
        with torch.no_grad():
            out_neg = model(neg_prev)
        self.assertTrue(
            torch.allclose(out_explicit["v_values"], out_neg["v_values"], atol=1e-6)
        )

        # 2) Derived scalar opponent_can_tera ignores masked-out opponent slots.
        partial = _make_synthetic_batch(
            batch_size=1,
            seq_len=2,
            seed=103,
            opp_present_counts=(4,),
        )
        partial["pokemon_numeric"][:, :, 6:, _TERASTALLIZED_IDX] = 0.0
        masked_tera = {k: v.clone() for k, v in partial.items()}
        masked_tera["pokemon_numeric"][:, :, 10, _TERASTALLIZED_IDX] = 1.0  # slot 10 is masked out
        with torch.no_grad():
            out_partial = model(partial)
            out_masked_tera = model(masked_tera)
        self.assertTrue(
            torch.allclose(
                out_partial["turn_summary"], out_masked_tera["turn_summary"], atol=1e-6
            )
        )

        # 3) Variable-length batch collated via collate_compact_sequences runs cleanly with zero NaNs.
        short = {k: v[0, :3] for k, v in _make_synthetic_batch(1, 3, seed=107).items()}
        long = {k: v[0, :6] for k, v in _make_synthetic_batch(1, 6, seed=109).items()}
        for row, length in ((short, 3), (long, 6)):
            row["actions"] = torch.zeros(length, dtype=torch.long)
            row["opponent_final_ids"] = torch.zeros(6, 8, dtype=torch.long)
        collated = collate_compact_sequences([short, long])
        with torch.no_grad():
            out_collated = model(collated)
        self.assertEqual(tuple(out_collated["action_log_probs"].shape), (2, 6, ACTION_COUNT))
        self.assertFalse(bool(torch.isnan(out_collated["action_log_probs"]).any()))
        self.assertTrue(bool(torch.isfinite(out_collated["v_values"]).all()))

    def test_default_production_config_bf16_gpu_forward_backward_and_step(self) -> None:
        if not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
            self.skipTest("CUDA bf16 not available")
        torch.manual_seed(113)
        model = BattleSequencePolicy(BattleSequenceConfig()).to("cuda").train()
        batch = _make_synthetic_batch(batch_size=2, seq_len=8, seed=127, device="cuda")

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(batch)
            preview = model.predict_team_preview(
                batch["pokemon_numeric"][:, 0],
                batch["pokemon_ids"][:, 0],
                batch["pokemon_mask"][:, 0],
            )
            legal_lp = torch.where(
                batch["candidate_mask"],
                out["action_log_probs"],
                torch.zeros_like(out["action_log_probs"]),
            )
            loss = (
                -legal_lp.mean()
                + out["q1_logits"].float().pow(2).mean() * 0.01
                + out["q2_logits"].float().pow(2).mean() * 0.01
                + out["v_logits"].float().pow(2).mean() * 0.01
                + out["belief_item_logits"].float().pow(2).mean() * 0.01
                + out["belief_ability_logits"].float().pow(2).mean() * 0.01
                + out["belief_tera_logits"].float().pow(2).mean() * 0.01
                + out["belief_move_logits"].float().pow(2).mean() * 0.01
                + preview.pow(2).mean() * 0.01
            )
        self.assertTrue(bool(torch.isfinite(loss).item()))
        loss.backward()
        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, f"Missing grad on {name}")
            assert param.grad is not None
            self.assertTrue(bool(torch.isfinite(param.grad).all().item()), f"Non-finite grad on {name}")

        # Verify KV-cached bf16 step() works cleanly on GPU too.
        model.eval()
        kv_cache = None
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for t in range(4):
                step_out = model.step({k: v[:, t] for k, v in batch.items()}, kv_cache=kv_cache)
                kv_cache = step_out["kv_cache"]
                self.assertEqual(tuple(step_out["action_log_probs"].shape), (2, ACTION_COUNT))
                self.assertTrue(bool(torch.isfinite(step_out["v_values"]).all()))


if __name__ == "__main__":
    unittest.main()
