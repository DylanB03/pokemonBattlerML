from __future__ import annotations

import asyncio
import json
import math
import random
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, PropertyMock, patch

import numpy as np
import torch

from pokemon_battler.core.mechanics_v2 import _move_identity, _species_identity
from pokemon_battler.data.compact_cache import (
    COMPACT_CACHE_SCHEMA,
    CompactSequenceDataset,
    CompactShardReader,
    collate_compact_sequence_windows,
)
from pokemon_battler.data.trajectory_prepare import PREVIOUS_ACTION_SENTINEL
from pokemon_battler.evaluation.policy_suite import (
    _checkpoint_preview_enabled,
    _resolve_preview_settings,
)
from pokemon_battler.models.interaction_features import identity
from pokemon_battler.models.sequence_policy import (
    SEQUENCE_CONFIG_FILENAME,
    SEQUENCE_POLICY_FILENAME,
    SEQUENCE_POLICY_SCHEMA,
    BattleSequenceConfig,
    BattleSequencePolicy,
    has_sequence_policy,
    save_sequence_policy,
)
from pokemon_battler.models.team_preview import live_preview_observation
from pokemon_battler.pipelines.sequence_selfplay import (
    CompactSelfPlaySink,
    LazyShuffledTeamPool,
    OpponentEntry,
    PFSPOpponentPool,
    RuntimePool,
    SelfPlayTrajectoryRecorder,
    _play_local_matchup_batch,
    build_opponent_pool,
    build_parser as build_selfplay_parser,
    pfsp_weight,
    resolve_selfplay_teams,
)
from pokemon_battler.showdown.live_eval import _run_battles
from pokemon_battler.showdown.live_policy import (
    InteractionPlayer,
    InteractionPolicyRuntime,
)
from pokemon_battler.showdown.live_state import LiveBattleTracker, _pokemon_to_state
from tests.test_live import Named, fake_battle, fake_move, fake_pokemon


def _save_tiny_sequence_checkpoint(
    directory: Path,
    *,
    seed: int = 7,
) -> tuple[Path, BattleSequencePolicy]:
    torch.manual_seed(seed)
    config = BattleSequenceConfig(
        d_model=64,
        nhead=4,
        spatial_layers=2,
        temporal_layers=2,
        feedforward_size=128,
        dropout=0.0,
        identity_embedding_size=8,
        max_seq_len=32,
    )
    model = BattleSequencePolicy(config)
    save_sequence_policy(model, directory)
    return directory, model


def _make_six_vs_six_battle(tag: str = "battle-gen9ou-seq-1") -> SimpleNamespace:
    p_moves = [
        fake_move("moonblast", power=95),
        fake_move("thunderbolt", power=90),
        fake_move("calmmind", power=0),
        fake_move("psyshock", power=80),
    ]
    p1 = fake_pokemon("ironvaliant", moves=p_moves, active=True, tera_type="fairy")
    p2 = fake_pokemon("corviknight", moves=[fake_move("uturn", power=70)], tera_type="dragon")
    p3 = fake_pokemon("gholdengo", moves=[fake_move("shadowball", power=80)], tera_type="steel")
    p4 = fake_pokemon("greattusk", moves=[fake_move("headlongrush", power=120)], tera_type="steel")
    p5 = fake_pokemon("kingambit", moves=[fake_move("suckerpunch", power=70)], tera_type="dark")
    p6 = fake_pokemon("dragapult", moves=[fake_move("dracometeor", power=130)], tera_type="ghost")

    o1 = fake_pokemon(
        "clefable",
        moves=[fake_move("moonblast", power=95)],
        active=True,
        tera_type="water",
    )
    o1.item = "leftovers"
    o1.ability = "magicguard"
    o2 = fake_pokemon("heatran", moves=[fake_move("magmastorm", power=100)], tera_type="grass")
    o3 = fake_pokemon("gliscor", moves=[fake_move("earthquake", power=100)], tera_type="water")
    o4 = fake_pokemon("zamazenta", moves=[fake_move("bodypress", power=80)], tera_type="fire")
    o5 = fake_pokemon("rillaboom", moves=[fake_move("grassyglide", power=55)], tera_type="grass")
    o6 = fake_pokemon("tinglu", moves=[fake_move("ruination", power=1)], tera_type="poison")

    return SimpleNamespace(
        battle_tag=tag,
        format="gen9ou",
        turn=1,
        last_request={"rqid": 1},
        active_pokemon=p1,
        opponent_active_pokemon=o1,
        team={
            "p1": p1,
            "p2": p2,
            "p3": p3,
            "p4": p4,
            "p5": p5,
            "p6": p6,
        },
        teampreview_team=[p1, p2, p3, p4, p5, p6],
        opponent_team={"o1": o1},
        teampreview_opponent_team=[o1, o2, o3, o4, o5, o6],
        available_moves=[p_moves[0], p_moves[1]],
        available_switches=[p2, p3, p4, p5, p6],
        can_tera=True,
        force_switch=False,
        reviving=False,
        side_conditions={},
        opponent_side_conditions={},
        fields={},
        weather={},
        won=None,
        lost=None,
        opponent_username="MirrorBot",
        rating=None,
        opponent_rating=None,
    )


def _make_unconnected_player(
    runtime: InteractionPolicyRuntime,
    *,
    fail_fast: bool = True,
    team_preview_policy: str = "learned",
    sample_actions: bool = False,
    decision_callback=None,
) -> InteractionPlayer:
    player = object.__new__(InteractionPlayer)
    player.runtime = runtime
    player.trace_writer = None
    player.fail_fast = fail_fast
    player.sample_actions = sample_actions
    player.sampling_temperature = 1.0
    player.team_preview_policy = team_preview_policy
    player.decision_callback = decision_callback
    player.trackers = {}
    player.rating_updates = {}
    player.decision_count = 0
    player.fallback_count = 0
    player.inference_latencies = []
    player.temporal_hidden = {}
    player.sequence_kv_cache = {}
    player.temporal_previous_action = {}
    player.temporal_last_turn = {}
    player.temporal_last_prediction = {}
    player._missing_preview_warning_emitted = False
    return player


class SequenceLiveRuntimeTests(unittest.TestCase):
    def test_runtime_auto_detects_sequence_policy_without_loading_qwen_or_legacy_heads(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            ckpt = Path(temporary) / "seq-ckpt"
            _save_tiny_sequence_checkpoint(ckpt)
            self.assertTrue(has_sequence_policy(ckpt))
            self.assertTrue((ckpt / SEQUENCE_POLICY_FILENAME).is_file())
            self.assertTrue((ckpt / SEQUENCE_CONFIG_FILENAME).is_file())

            with (
                patch(
                    "pokemon_battler.showdown.live_policy.load_policy_model",
                    side_effect=AssertionError("Qwen model must NEVER be loaded"),
                ) as mock_qwen,
                patch(
                    "pokemon_battler.showdown.live_policy.load_interaction_head",
                    side_effect=AssertionError("interaction_head must NEVER be loaded"),
                ) as mock_inter,
                patch(
                    "pokemon_battler.showdown.live_policy.load_structured_head",
                    side_effect=AssertionError("structured_head must NEVER be loaded"),
                ) as mock_struct,
                patch(
                    "pokemon_battler.showdown.live_policy.load_trajectory_head",
                    side_effect=AssertionError("trajectory_head must NEVER be loaded"),
                ) as mock_traj,
                patch(
                    "pokemon_battler.showdown.live_policy.load_residual_head",
                    side_effect=AssertionError("residual_head must NEVER be loaded"),
                ) as mock_resid,
                patch(
                    "pokemon_battler.showdown.live_policy.load_team_preview_head",
                    side_effect=AssertionError("team_preview_head must NEVER be loaded"),
                ) as mock_preview,
            ):
                runtime = InteractionPolicyRuntime(ckpt)

            mock_qwen.assert_not_called()
            mock_inter.assert_not_called()
            mock_struct.assert_not_called()
            mock_traj.assert_not_called()
            mock_resid.assert_not_called()
            mock_preview.assert_not_called()

            self.assertIsNotNone(runtime.sequence_model)
            self.assertTrue(runtime.is_sequence_policy)
            self.assertFalse(runtime.structured_only)
            self.assertEqual(runtime.model_name, SEQUENCE_POLICY_SCHEMA)
            self.assertIsNone(runtime.model)
            self.assertIsNone(runtime.tokenizer)
            self.assertIsNone(runtime.head)
            self.assertIsNone(runtime.collator)
            self.assertIsNone(runtime.logits_parameter)
            self.assertIsNone(runtime.structured_head)
            self.assertIsNone(runtime.trajectory_head)
            self.assertIsNone(runtime.residual_head)
            self.assertIsNone(runtime.preview_head)
            self.assertIsNone(runtime.preview_collator)

    def test_kv_cached_step_matches_full_sequence_forward_and_supports_sampling(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            ckpt = Path(temporary) / "seq-ckpt"
            _save_tiny_sequence_checkpoint(ckpt, seed=11)
            runtime = InteractionPolicyRuntime(ckpt, dtype="float32")
            assert runtime.sequence_model is not None

            battle = fake_battle()
            tracker = LiveBattleTracker(battle.battle_tag)
            rows = []
            prev_actions = [PREVIOUS_ACTION_SENTINEL, 1, 3]
            prev_rewards = [0.0, 0.015, -0.02]

            # Turn 0
            rows.append(tracker.observe(battle))
            # Turn 1
            battle.turn = 2
            battle.last_request = {"rqid": 2}
            battle.opponent_active_pokemon.current_hp_fraction = 0.65
            battle.active_pokemon.last_move = battle.active_pokemon.moves["moonblast"]
            rows.append(tracker.observe(battle))
            # Turn 2
            battle.turn = 3
            battle.last_request = {"rqid": 3}
            battle.active_pokemon.current_hp_fraction = 0.45
            battle.opponent_active_pokemon.last_move = battle.opponent_active_pokemon.moves[
                "tackle"
            ]
            rows.append(tracker.observe(battle))

            kv_cache = None
            predictions = []
            turn_batches = []
            for turn_idx, row in enumerate(rows):
                tb = runtime._sequence_turn_batch(
                    row,
                    previous_action=prev_actions[turn_idx],
                    previous_reward=prev_rewards[turn_idx],
                )
                turn_batches.append(tb)
                pred = runtime.predict(
                    row,
                    sample=False,
                    temperature=1.0,
                    kv_cache=kv_cache,
                    previous_action=prev_actions[turn_idx],
                    previous_reward=prev_rewards[turn_idx],
                )
                predictions.append(pred)
                kv_cache = pred.kv_cache
                legal = row["legal_action_ids"]
                self.assertIn(pred.action_id, legal)
                self.assertEqual(set(pred.preferences), set(legal))
                self.assertEqual(set(pred.log_probabilities), set(legal))
                self.assertEqual(set(pred.action_values), set(legal))
                self.assertAlmostEqual(sum(pred.preferences.values()), 1.0, places=6)
                self.assertTrue(all(0.0 <= v <= 1.0 for v in pred.action_values.values()))
                self.assertTrue(0.0 <= pred.value_probability <= 1.0)
                self.assertIsNotNone(kv_cache)
                self.assertEqual(len(kv_cache), 2)
                self.assertEqual(int(kv_cache[0][0].shape[2]), turn_idx + 1)

            # Verify KV-cached outputs match a single full-sequence forward pass!
            seq_batch = {
                key: torch.stack([tb[key] for tb in turn_batches], dim=1)
                for key in turn_batches[0]
            }
            with torch.inference_mode():
                full_out = runtime.sequence_model.forward(seq_batch)
            for turn_idx, (row, pred) in enumerate(zip(rows, predictions, strict=True)):
                legal = row["legal_action_ids"]
                full_logp = full_out["action_log_probs"][0, turn_idx].float().cpu()
                for action_id in legal:
                    self.assertAlmostEqual(
                        pred.log_probabilities[action_id],
                        float(full_logp[action_id].item()),
                        places=4,
                    )
                full_v = float(
                    ((full_out["v_values"][0, turn_idx, -1] + 1.0) / 2.0)
                    .clamp(0, 1)
                    .item()
                )
                self.assertAlmostEqual(pred.value_probability, full_v, places=4)

            # Verify temperature sampling and action_value_weight blending.
            runtime_q = InteractionPolicyRuntime(
                ckpt, dtype="float32", action_value_weight=0.5
            )
            torch.manual_seed(0)
            sampled = runtime_q.predict(rows[0], sample=True, temperature=0.7)
            self.assertIn(sampled.action_id, rows[0]["legal_action_ids"])
            self.assertAlmostEqual(sum(sampled.preferences.values()), 1.0, places=6)
            for action_id, prob in sampled.preferences.items():
                self.assertAlmostEqual(
                    sampled.log_probabilities[action_id],
                    math.log(prob),
                    places=6,
                )

    def test_interaction_player_multiturn_kv_cache_dedup_fallback_and_cleanup(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            ckpt = Path(temporary) / "seq-ckpt"
            _save_tiny_sequence_checkpoint(ckpt, seed=19)
            runtime = InteractionPolicyRuntime(ckpt, dtype="float32")
            events: list[dict] = []
            player = _make_unconnected_player(
                runtime,
                fail_fast=False,
                decision_callback=events.append,
            )

            battle = fake_battle()
            tag = battle.battle_tag

            # Turn 1 (turn_index=0)
            with patch.object(
                runtime, "predict", wraps=runtime.predict
            ) as spy_predict:
                order1 = player.choose_move(battle)
                self.assertIsNotNone(order1)
                self.assertEqual(spy_predict.call_count, 1)
                self.assertEqual(spy_predict.call_args.kwargs["kv_cache"], None)
                self.assertEqual(
                    spy_predict.call_args.kwargs["previous_action"],
                    PREVIOUS_ACTION_SENTINEL,
                )
                self.assertEqual(int(player.sequence_kv_cache[tag][0][0].shape[2]), 1)
                self.assertEqual(player.temporal_last_turn[tag], 0)
                first_action = player.temporal_previous_action[tag]

                # Resent identical rqid=1 -> must deduplicate without calling predict or advancing KV-cache!
                order1_dup = player.choose_move(battle)
                self.assertEqual(order1_dup.order, order1.order)
                self.assertEqual(order1_dup.terastallize, order1.terastallize)
                self.assertEqual(spy_predict.call_count, 1)
                self.assertEqual(int(player.sequence_kv_cache[tag][0][0].shape[2]), 1)

                # Turn 2 (rqid=2) -> must pass previous KV-cache (len 1) and advance to len 2!
                battle.turn = 2
                battle.last_request = {"rqid": 2}
                battle.opponent_active_pokemon.current_hp_fraction = 0.5
                order2 = player.choose_move(battle)
                self.assertIsNotNone(order2)
                self.assertEqual(spy_predict.call_count, 2)
                passed_cache = spy_predict.call_args.kwargs["kv_cache"]
                self.assertEqual(int(passed_cache[0][0].shape[2]), 1)
                self.assertEqual(
                    spy_predict.call_args.kwargs["previous_action"],
                    first_action,
                )
                self.assertEqual(int(player.sequence_kv_cache[tag][0][0].shape[2]), 2)
                self.assertEqual(player.temporal_last_turn[tag], 1)

            # Turn 3 (rqid=3) where live_action_to_order fails -> fallback MUST NOT corrupt KV-cache!
            battle.turn = 3
            battle.last_request = {"rqid": 3}
            battle.active_pokemon.current_hp_fraction = 0.7
            cached_before_fallback = player.sequence_kv_cache[tag]
            logger = Mock()
            player.choose_random_move = Mock(return_value="random-order")
            with (
                patch(
                    "pokemon_battler.showdown.live_policy.live_action_to_order",
                    return_value=None,
                ),
                patch.object(
                    InteractionPlayer, "logger", new_callable=PropertyMock, return_value=logger
                ),
            ):
                fallback_order = player.choose_move(battle)
            self.assertEqual(fallback_order, "random-order")
            self.assertEqual(player.fallback_count, 1)
            self.assertIs(player.sequence_kv_cache[tag], cached_before_fallback)
            self.assertEqual(int(player.sequence_kv_cache[tag][0][0].shape[2]), 2)
            self.assertEqual(player.temporal_last_turn[tag], 1)

            # Battle finish callback must clean up sequence_kv_cache & all temporal dicts!
            battle.won = True
            battle.lost = False
            battle.opponent_username = "Opponent"
            battle.rating = None
            battle.opponent_rating = None
            player._battle_finished_callback(battle)
            self.assertNotIn(tag, player.sequence_kv_cache)
            self.assertNotIn(tag, player.temporal_hidden)
            self.assertNotIn(tag, player.temporal_previous_action)
            self.assertNotIn(tag, player.temporal_last_turn)
            self.assertNotIn(tag, player.temporal_last_prediction)

    def test_interaction_player_teampreview_uses_unified_sequence_preview_with_zero_leakage(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            ckpt = Path(temporary) / "seq-ckpt"
            _save_tiny_sequence_checkpoint(ckpt, seed=23)
            runtime = InteractionPolicyRuntime(ckpt, dtype="float32")
            player = _make_unconnected_player(runtime, team_preview_policy="learned")
            battle = _make_six_vs_six_battle()
            logger = Mock()

            with (
                patch.object(
                    runtime, "predict_team_preview", wraps=runtime.predict_team_preview
                ) as spy_preview,
                patch.object(
                    InteractionPlayer, "logger", new_callable=PropertyMock, return_value=logger
                ),
            ):
                order_str = player.teampreview(battle)

            spy_preview.assert_called_once()
            logger.warning.assert_not_called()
            self.assertTrue(order_str.startswith("/team "))
            digits = order_str.removeprefix("/team ")
            self.assertEqual(len(digits), 6)
            self.assertEqual(sorted(digits), ["1", "2", "3", "4", "5", "6"])

            # Verify zero-leakage invariance: mutating hidden opponent fields must not affect lead choice.
            row_clean = live_preview_observation(battle)
            row_leaked = json.loads(json.dumps(row_clean))
            for opp in row_leaked["opponent_roster"]:
                opp["item"] = "choicescarf"
                opp["ability"] = "intimidate"
                opp["tera_type"] = "steel"
                opp["moves"] = [{"name": "stealthrock", "base_power": 0}]
            self.assertEqual(
                runtime.predict_team_preview(row_clean),
                runtime.predict_team_preview(row_leaked),
            )

            # Verify 'first' policy bypasses learned preview cleanly.
            player_first = _make_unconnected_player(runtime, team_preview_policy="first")
            self.assertEqual(player_first.teampreview(battle), "/team 123456")

    def test_policy_suite_and_live_eval_recognize_sequence_policy_architecture_and_preview(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ckpt = root / "seq-ckpt"
            _save_tiny_sequence_checkpoint(ckpt, seed=31)
            self.assertTrue(_checkpoint_preview_enabled(ckpt, True))
            self.assertFalse(_checkpoint_preview_enabled(ckpt, False))
            self.assertEqual(
                _resolve_preview_settings(
                    ckpt,
                    requested_policy="learned",
                    allow_learned_preview=True,
                    structured_only=False,
                ),
                (True, "learned"),
            )
            self.assertEqual(
                _resolve_preview_settings(
                    ckpt,
                    requested_policy="first",
                    allow_learned_preview=True,
                    structured_only=False,
                ),
                (False, "first"),
            )

            runtime = InteractionPolicyRuntime(ckpt, dtype="float32")
            team_file = root / "team.txt"
            team_file.write_text(
                "Clefable @ Leftovers\nAbility: Magic Guard\n- Moonblast\n",
                encoding="utf-8",
            )
            eval_out = root / "eval-out"
            eval_out.mkdir()
            args = Namespace(
                checkpoint=ckpt,
                team_file=team_file,
                opponent_team_file=team_file,
                opponent="heuristic",
                games=1,
                battle_format="gen9ou",
                server_port=8000,
                fail_fast=True,
                team_preview_policy="learned",
            )

            fake_finished_battle = SimpleNamespace(
                battle_tag="battle-gen9ou-1",
                won=True,
                lost=False,
                turn=10,
                opponent_username="HeuristicBot",
            )

            class FakePlayer:
                def __init__(self, *_, **__) -> None:
                    self.ps_client = SimpleNamespace()
                    self.battles = {"battle-gen9ou-1": fake_finished_battle}
                    self.decision_count = 5
                    self.fallback_count = 0
                    self.inference_latencies = [0.004] * 5

                async def battle_against(self, opponent, n_battles: int) -> None:
                    self.n_battles = n_battles

            class FakeOpp:
                def __init__(self, *_, **__) -> None:
                    self.ps_client = SimpleNamespace()

            with (
                patch(
                    "pokemon_battler.showdown.live_eval.InteractionPlayer",
                    FakePlayer,
                ),
                patch.dict(
                    "pokemon_battler.showdown.live_eval.OPPONENTS",
                    {"heuristic": FakeOpp},
                ),
                patch(
                    "pokemon_battler.showdown.live_eval.close_poke_env_clients",
                    new_callable=AsyncMock,
                ),
            ):
                summary = asyncio.run(_run_battles(args, eval_out, runtime=runtime))

            self.assertEqual(summary["policy_architecture"], "battle-sequence")
            self.assertEqual(summary["lead_policy"], "learned-sequence-preview")
            self.assertEqual(summary["model"], SEQUENCE_POLICY_SCHEMA)

    def test_default_autocast_step_and_preview_are_finite_across_turns(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            ckpt = Path(temporary) / "seq-ckpt"
            _save_tiny_sequence_checkpoint(ckpt, seed=41)
            runtime = InteractionPolicyRuntime(ckpt)  # default dtype -> bf16 autocast on CUDA
            battle = _make_six_vs_six_battle("battle-gen9ou-autocast")
            preview_row = live_preview_observation(battle)
            lead = runtime.predict_team_preview(preview_row)
            self.assertIn(lead, range(6))

            tracker = LiveBattleTracker(battle.battle_tag)
            kv_cache = None
            prev_action = PREVIOUS_ACTION_SENTINEL
            for step_idx in range(3):
                battle.turn = step_idx + 1
                battle.last_request = {"rqid": step_idx + 1}
                battle.opponent_active_pokemon.current_hp_fraction = max(
                    0.1, 1.0 - 0.25 * step_idx
                )
                row = tracker.observe(battle)
                pred = runtime.predict(
                    row,
                    kv_cache=kv_cache,
                    previous_action=prev_action,
                    previous_reward=0.01 * step_idx,
                )
                self.assertIn(pred.action_id, row["legal_action_ids"])
                self.assertTrue(math.isfinite(pred.value_probability))
                self.assertTrue(math.isfinite(pred.entropy))
                self.assertEqual(int(pred.kv_cache[0][0].shape[2]), step_idx + 1)
                kv_cache = pred.kv_cache
                prev_action = pred.action_id


class SequenceSelfPlayTests(unittest.TestCase):
    def test_pfsp_weighting_runtime_reuse_and_team_pool_resolution(self) -> None:
        # PFSP f(p) = (1 - p)^2 favors harder opponents and respects floor / uniform mode.
        self.assertAlmostEqual(pfsp_weight(0.0, mode="hard"), 1.0)
        self.assertAlmostEqual(pfsp_weight(0.5, mode="hard"), 0.25)
        self.assertAlmostEqual(pfsp_weight(0.95, mode="hard", floor=0.02), 0.02)
        self.assertAlmostEqual(pfsp_weight(0.95, mode="uniform"), 1.0)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ckpt_a = root / "ckpt-a"
            ckpt_b = root / "ckpt-b"
            _save_tiny_sequence_checkpoint(ckpt_a, seed=1)
            _save_tiny_sequence_checkpoint(ckpt_b, seed=2)

            pool = build_opponent_pool(
                actor_checkpoint=ckpt_a,
                opponent_checkpoints=[ckpt_a, ckpt_b],  # ckpt_a deduped against self
                include_self=True,
                include_heuristic=True,
                pfsp_mode="hard",
            )
            self.assertEqual(len(pool.entries), 3)  # self, ckpt_b, heuristic
            pool.record_results("self", wins=20, losses=0, ties=0)
            pool.record_results(pool.entries[1].opponent_id, wins=0, losses=20, ties=0)
            weights = pool.weights()
            # Losing opponent (index 1) must have much higher PFSP weight than beaten self (index 0).
            self.assertGreater(weights[1], weights[0] * 10.0)

            # Save & reload PFSP stats across rounds.
            stats_path = root / "pfsp_pool.json"
            stats_path.write_text(json.dumps(pool.to_dict()), encoding="utf-8")
            reloaded = build_opponent_pool(
                actor_checkpoint=ckpt_a,
                opponent_checkpoints=[ckpt_b],
                include_self=True,
                include_heuristic=True,
                pfsp_stats_path=stats_path,
            )
            self.assertEqual(reloaded.entries[0].wins, 20)
            self.assertEqual(reloaded.entries[1].losses, 20)

            # RuntimePool reuses actor_runtime for mirror checkpoint -> zero duplicate loads!
            actor_rt = InteractionPolicyRuntime(ckpt_a, dtype="float32")
            with patch(
                "pokemon_battler.pipelines.sequence_selfplay.InteractionPolicyRuntime",
                wraps=InteractionPolicyRuntime,
            ) as spy_rt:
                rt_pool = RuntimePool(
                    actor_checkpoint=ckpt_a,
                    actor_runtime=actor_rt,
                    dtype="float32",
                )
                self.assertIs(rt_pool.get(ckpt_a), actor_rt)
                spy_rt.assert_not_called()
                opp_rt = rt_pool.get(ckpt_b)
                self.assertIsNot(opp_rt, actor_rt)
                self.assertIs(rt_pool.get(ckpt_b), opp_rt)
                self.assertEqual(spy_rt.call_count, 1)
                self.assertEqual(rt_pool.loaded_count, 2)

            # Nested team directory + manifest + corrupt file handling.
            nested = root / "teams" / "gl_05_26" / "gen9ou"
            nested.mkdir(parents=True)
            t1 = nested / "team_1.gen9ou_team"
            t2 = nested / "team_2.gen9ou_team"
            t_bad = nested / "team_bad.gen9ou_team"
            t1.write_text("Clefable @ Leftovers\nAbility: Magic Guard\n- Moonblast\n")
            t2.write_text("Heatran @ Leftovers\nAbility: Flash Fire\n- Magma Storm\n")
            t_bad.write_text("   \n")
            hidden_dir = root / "teams" / ".cache"
            hidden_dir.mkdir()
            (hidden_dir / "ignored.txt").write_text("Clefable\n- Moonblast\n")

            resolved = resolve_selfplay_teams(team_dirs=[root / "teams"])
            self.assertEqual(len(resolved), 3)  # excludes .cache/ignored.txt
            capped = resolve_selfplay_teams(team_dirs=[root / "teams"], max_teams=2, seed=5)
            self.assertEqual(len(capped), 2)

            manifest = root / "manifest.txt"
            manifest.write_text(f"# header\n{t1}\n{t2}\n{t_bad}\n", encoding="utf-8")
            manifest_teams = resolve_selfplay_teams(team_manifests=[manifest])
            self.assertEqual(len(manifest_teams), 3)

            tb = LazyShuffledTeamPool(manifest_teams, seed=42)
            yielded = [tb.yield_team() for _ in range(4)]
            self.assertEqual(len(yielded), 4)
            self.assertTrue(all(isinstance(item, str) and item for item in yielded))

            # CLI parser defaults match requirements.
            args = build_selfplay_parser().parse_args(
                ["--checkpoint", str(ckpt_a), "--output-dir", str(root / "sp-out")]
            )
            self.assertEqual(args.concurrent_games, 8)
            self.assertAlmostEqual(args.temperature, 1.0)

    def test_selfplay_trajectory_packing_writes_valid_compact_shards_with_exact_belief_labels(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            out_dir = root / "selfplay-compact"
            sink = CompactSelfPlaySink(
                out_dir,
                shard_trajectories=2,
                validation_fraction=0.25,
                reward_gamma=0.99,
            )

            expected_lengths: list[int] = []
            for game_idx in range(4):
                recorder = SelfPlayTrajectoryRecorder()
                battle = _make_six_vs_six_battle(tag=f"battle-gen9ou-sp-{game_idx}")
                # Opponent active starts with Booster Energy (will be consumed on turn 2!)
                battle.opponent_active_pokemon.item = "unknownitem"
                battle.opponent_active_pokemon.ability = "unknownability"
                battle.opponent_active_pokemon.tera_type = None
                battle.opponent_active_pokemon.moves = {
                    "moonblast": fake_move("moonblast", power=95)
                }

                tracker = LiveBattleTracker(battle.battle_tag)

                # Turn 0
                obs0 = tracker.observe(battle)
                legal0 = obs0["legal_action_ids"]
                recorder.record_decision(battle.battle_tag, obs0, action_id=legal0[0])
                # Duplicate rqid=1 must be deduplicated cleanly!
                obs0_dup = tracker.observe(battle)
                recorder.record_decision(battle.battle_tag, obs0_dup, action_id=legal0[0])

                # Turn 1
                battle.turn = 2
                battle.last_request = {"rqid": 2}
                battle.opponent_active_pokemon.current_hp_fraction = 0.4
                battle.active_pokemon.last_move = battle.active_pokemon.moves["moonblast"]
                obs1 = tracker.observe(battle)
                legal1 = obs1["legal_action_ids"]
                recorder.record_decision(battle.battle_tag, obs1, action_id=legal1[-1])

                # Turn 2 (optional extra turn on odd games for variable trajectory lengths)
                if game_idx % 2 == 1:
                    battle.turn = 3
                    battle.last_request = {"rqid": 3}
                    battle.active_pokemon.current_hp_fraction = 0.6
                    obs2 = tracker.observe(battle)
                    legal2 = obs2["legal_action_ids"]
                    recorder.record_decision(battle.battle_tag, obs2, action_id=legal2[0])
                    expected_lengths.append(3)
                else:
                    expected_lengths.append(2)

                # Opponent's true battle object (final team has consumed item on Clefable,
                # plus completely unrevealed bench Heatran with exact item/ability/tera/4 moves!).
                opp_clef_final = fake_pokemon(
                    "clefable",
                    moves=[
                        fake_move("moonblast", power=95),
                        fake_move("softboiled", power=0),
                        fake_move("stealthrock", power=0),
                        fake_move("thunderwave", power=0),
                    ],
                    active=True,
                    tera_type="water",
                )
                opp_clef_final.item = None  # consumed / Knocked Off mid-battle!
                opp_clef_final.ability = "magicguard"

                opp_clef_initial = fake_pokemon(
                    "clefable",
                    moves=[
                        fake_move("moonblast", power=95),
                        fake_move("softboiled", power=0),
                        fake_move("stealthrock", power=0),
                        fake_move("thunderwave", power=0),
                    ],
                    tera_type="water",
                )
                opp_clef_initial.item = "boosterenergy"
                opp_clef_initial.ability = "magicguard"

                opp_heatran_true = fake_pokemon(
                    "heatran",
                    moves=[
                        fake_move("earthpower", power=90),
                        fake_move("flashcannon", power=80),
                        fake_move("magmastorm", power=100),
                        fake_move("taunt", power=0),
                    ],
                    tera_type="grass",
                )
                opp_heatran_true.item = "airballoon"
                opp_heatran_true.ability = "flashfire"

                opponent_battle = SimpleNamespace(
                    team={"clef": opp_clef_final, "heatran": opp_heatran_true}
                )
                opponent_initial_team = [
                    _pokemon_to_state(opp_clef_initial),
                    _pokemon_to_state(opp_heatran_true),
                ]

                won = game_idx % 2 == 0
                battle.won = won
                battle.lost = not won
                battle.opponent_active_pokemon.current_hp_fraction = 0.0 if won else 0.4

                chunk = recorder.pop_and_pack_battle(
                    battle.battle_tag,
                    won=won,
                    lost=not won,
                    battle=battle,
                    opponent_battle=opponent_battle,
                    opponent_initial_team=opponent_initial_team,
                    rating=1850,
                    reward_gamma=0.99,
                    verify_invariance=True,
                )
                assert chunk is not None
                self.assertEqual(
                    int(chunk["actions"].shape[0]),
                    expected_lengths[-1],
                )
                sink.add_chunk(chunk)

            manifest = sink.finalize(selfplay_metadata={"games": 4})
            self.assertEqual(manifest["schema"], COMPACT_CACHE_SCHEMA)
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(manifest["summary"]["total_trajectories"], 4)
            self.assertEqual(manifest["summary"]["total_rows"], sum(expected_lengths))
            self.assertEqual(manifest["summary"]["trajectories_per_split"]["train"], 3)
            self.assertEqual(manifest["summary"]["trajectories_per_split"]["validation"], 1)

            # Verify shards are directly readable by CompactSequenceDataset!
            train_ds = CompactSequenceDataset(out_dir, split="train", sequence_length=16, burn_in=4)
            val_ds = CompactSequenceDataset(
                out_dir, split="validation", sequence_length=16, burn_in=4
            )
            self.assertEqual(len(train_ds), 3)
            self.assertEqual(len(val_ds), 1)

            # Verify exact trajectory_spans inside shard files.
            shard0_path = out_dir / manifest["shards"][0]["files"]["train"]
            reader = CompactShardReader(shard0_path)
            spans = reader.read_arrays()["trajectory_spans"].tolist()
            self.assertEqual(spans[0][0], 0)
            self.assertEqual(spans[-1][1], reader.rows)

            # Verify turn targets & exact opponent_final_ids hidden-set belief labels!
            sample0 = train_ds[0]
            self.assertEqual(int(sample0["previous_actions"][0].item()), PREVIOUS_ACTION_SENTINEL)
            self.assertFalse(bool(sample0["dones"][0].item()))
            self.assertTrue(bool(sample0["dones"][-1].item()))
            self.assertGreater(float(sample0["rewards"][-1].item()), 0.5)  # WIN terminal +1.0
            self.assertEqual(int(sample0["ratings"][0].item()), 1850)

            opp_final = sample0["opponent_final_ids"]
            self.assertEqual(tuple(opp_final.shape), (6, 8))
            # Slot 0 is Clefable: starting Booster Energy restored even after mid-battle consumption!
            self.assertEqual(int(opp_final[0, 0].item()), _species_identity({"name": "clefable"}))
            self.assertEqual(int(opp_final[0, 1].item()), identity("item", "boosterenergy"))
            self.assertEqual(int(opp_final[0, 2].item()), identity("ability", "magicguard"))
            self.assertEqual(int(opp_final[0, 3].item()), identity("type", "water"))
            self.assertEqual(
                [int(opp_final[0, 4 + i].item()) for i in range(4)],
                [
                    _move_identity(name)
                    for name in ("moonblast", "softboiled", "stealthrock", "thunderwave")
                ],
            )
            # Find Heatran's slot in opponent_final_ids: unrevealed bench mon STILL has exact labels!
            heatran_species_id = _species_identity({"name": "heatran"})
            heatran_slots = [
                slot
                for slot in range(6)
                if int(opp_final[slot, 0].item()) == heatran_species_id
            ]
            self.assertEqual(len(heatran_slots), 1)
            h_slot = heatran_slots[0]
            self.assertEqual(int(opp_final[h_slot, 1].item()), identity("item", "airballoon"))
            self.assertEqual(int(opp_final[h_slot, 2].item()), identity("ability", "flashfire"))
            self.assertEqual(int(opp_final[h_slot, 3].item()), identity("type", "grass"))
            self.assertEqual(
                [int(opp_final[h_slot, 4 + i].item()) for i in range(4)],
                [
                    _move_identity(name)
                    for name in ("earthpower", "flashcannon", "magmastorm", "taunt")
                ],
            )
            # Zero leakage check: unrevealed Heatran's turn-level pokemon_ids MUST have 0 for
            # item (col 1), ability (col 2), tera_type (col 5), and moves (cols 7..10)!
            turn0_heatran_ids = sample0["pokemon_ids"][0, 6 + h_slot]
            self.assertEqual(int(turn0_heatran_ids[1].item()), 0)
            self.assertEqual(int(turn0_heatran_ids[2].item()), 0)
            self.assertEqual(int(turn0_heatran_ids[5].item()), 0)
            self.assertEqual([int(turn0_heatran_ids[7 + i].item()) for i in range(4)], [0, 0, 0, 0])

            # Verify collated self-play batch runs straight through BattleSequencePolicy.forward!
            batch = collate_compact_sequence_windows([train_ds[0], train_ds[1], val_ds[0]])
            ckpt = root / "model-ckpt"
            _, model = _save_tiny_sequence_checkpoint(ckpt, seed=99)
            model.eval()
            with torch.inference_mode():
                out = model.forward(batch)
            self.assertTrue(torch.isfinite(out["v_values"]).all())
            self.assertTrue(torch.isfinite(out["belief_item_logits"]).all())
            self.assertEqual(tuple(out["action_log_probs"].shape[:2]), (3, 3))

    def test_play_local_matchup_batch_mirror_collects_both_sides_and_clears_state(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            ckpt = Path(temporary) / "seq-ckpt"
            _save_tiny_sequence_checkpoint(ckpt, seed=53)
            runtime = InteractionPolicyRuntime(ckpt, dtype="float32")
            opponent_entry = OpponentEntry(
                opponent_id="self",
                kind="checkpoint",
                checkpoint=ckpt.resolve(),
                is_self=True,
            )

            created_players: list[object] = []

            class FakeMirrorPlayer:
                def __init__(
                    self,
                    rt,
                    *,
                    decision_callback=None,
                    **__,
                ) -> None:
                    self.runtime = rt
                    self.decision_callback = decision_callback
                    self.ps_client = SimpleNamespace()
                    self.trackers: dict[str, LiveBattleTracker] = {}
                    self.initial_team_snapshots: dict[str, list[dict]] = {}
                    self.battles: dict[str, SimpleNamespace] = {}
                    self.decision_count = 0
                    self.fallback_count = 0
                    self.inference_latencies = [0.003, 0.004]
                    created_players.append(self)

                async def battle_against(self, opponent, n_battles: int) -> None:
                    for idx in range(n_battles):
                        tag = f"battle-gen9ou-mirror-{idx}"
                        actor_battle = _make_six_vs_six_battle(tag)
                        opp_battle = _make_six_vs_six_battle(tag)
                        actor_tracker = LiveBattleTracker(tag)
                        opp_tracker = LiveBattleTracker(tag)
                        self.trackers[tag] = actor_tracker
                        opponent.trackers[tag] = opp_tracker
                        self.initial_team_snapshots[tag] = [
                            _pokemon_to_state(p) for p in actor_battle.team.values()
                        ]
                        opponent.initial_team_snapshots[tag] = [
                            _pokemon_to_state(p) for p in opp_battle.team.values()
                        ]
                        for turn in (1, 2):
                            actor_battle.turn = turn
                            actor_battle.last_request = {"rqid": turn}
                            opp_battle.turn = turn
                            opp_battle.last_request = {"rqid": turn}
                            a_obs = actor_tracker.observe(actor_battle)
                            o_obs = opp_tracker.observe(opp_battle)
                            self.decision_count += 1
                            opponent.decision_count += 1
                            if self.decision_callback is not None:
                                self.decision_callback(
                                    {
                                        "event": "decision",
                                        "battle_id": tag,
                                        "observation": a_obs,
                                        "action_id": a_obs["legal_action_ids"][0],
                                    }
                                )
                            if opponent.decision_callback is not None:
                                opponent.decision_callback(
                                    {
                                        "event": "decision",
                                        "battle_id": tag,
                                        "observation": o_obs,
                                        "action_id": o_obs["legal_action_ids"][0],
                                    }
                                )
                        actor_battle.won = True
                        actor_battle.lost = False
                        opp_battle.won = False
                        opp_battle.lost = True
                        self.battles[tag] = actor_battle
                        opponent.battles[tag] = opp_battle

            with (
                patch(
                    "pokemon_battler.pipelines.sequence_selfplay._SelfPlayInteractionPlayer",
                    FakeMirrorPlayer,
                ),
                patch(
                    "pokemon_battler.pipelines.sequence_selfplay.close_poke_env_clients",
                    new_callable=AsyncMock,
                ) as mock_close,
            ):
                stats, chunks = asyncio.run(
                    _play_local_matchup_batch(
                        actor_runtime=runtime,
                        opponent_entry=opponent_entry,
                        opponent_runtime=runtime,
                        actor_team="team-a",
                        opponent_team="team-b",
                        games=2,
                        concurrent_games=2,
                        battle_format="gen9ou",
                        server_port=8000,
                        temperature=1.0,
                        opponent_temperature=1.0,
                        sample_actor=True,
                        sample_opponent=True,
                        team_preview_policy="learned",
                        collect_both_sides=True,
                        fail_fast=True,
                        round_index=0,
                        rating=1800,
                        reward_gamma=0.99,
                    )
                )

            self.assertEqual(stats["games"], 2)
            self.assertEqual(stats["wins"], 2)
            self.assertEqual(stats["trajectories_packed"], 4)  # 2 games x 2 mirror POVs
            self.assertEqual(len(chunks), 4)
            # Both players' trackers and initial_team_snapshots must be cleared on exit!
            self.assertEqual(len(created_players), 2)
            for p in created_players:
                self.assertEqual(p.trackers, {})
                self.assertEqual(p.initial_team_snapshots, {})
            mock_close.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
