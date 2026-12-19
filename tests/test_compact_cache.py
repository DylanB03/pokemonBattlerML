from __future__ import annotations

import io
import json
import pickle
import tarfile
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import lz4.frame
import numpy as np
import torch
from safetensors.torch import save_file as save_safetensors
from torch.utils.data import ConcatDataset, DataLoader, Subset

from pokemon_battler.data.compact_cache import (
    ACTION_SPECIFIC_IDENTITY_COUNT,
    ACTION_SPECIFIC_NUMERIC_COUNT,
    COMPACT_CACHE_SCHEMA,
    INTERACTION_V1_BYTES_PER_ROW,
    STATE_SHARED_IDENTITY_COUNT,
    STATE_SHARED_NUMERIC_COUNT,
    CompactSequenceDataset,
    CompactShardReader,
    CompactTurnDataset,
    MultiSourceCompactSequenceDataset,
    ShardGroupedBatchSampler,
    ShardGroupedSequenceSampler,
    collate_compact_sequence_windows,
    collate_compact_sequences,
    concatenate_compact_chunks,
    extract_compact_turn,
    is_compact_cache_dir,
    pack_trajectory_rows,
    reconstruct_interaction_batch,
    reconstruct_interaction_row,
    write_compact_shard,
)
from pokemon_battler.data.metamon_assets import (
    METAMON_HUMAN_REPLAYS_REPO,
    download_human_replays,
)
from pokemon_battler.data.compact_prepare import prepare_compact_dataset
from pokemon_battler.data.interaction_cache import ARRAY_SPECS as INTERACTION_V1_SPECS
from pokemon_battler.data.prepare import ReplayMetadata, SplitConfig
from pokemon_battler.data.trajectory_prepare import (
    PREVIOUS_ACTION_SENTINEL,
    _trajectory_is_selected,
    trajectory_rows,
)
from pokemon_battler.models.interaction_features import (
    INTERACTION_VOCAB_SIZES,
    POKEMON_ID_FIELDS,
    build_interaction_features,
    identity,
)
from pokemon_battler.models.interaction_modeling import InteractionPolicyHead
from pokemon_battler.models.structured_modeling import STRUCTURED_POLICY_SCHEMA
from pokemon_battler.training.structured_train import (
    StructuredPolicyCollator,
    train_structured_policy,
)
from pokemon_battler.core.mechanics_v2 import _move_identity, _species_identity
from tests.helpers import move, pokemon, state, terminal_state


def _rich_multiturn_trajectory(*, battle_won: bool = True) -> dict[str, object]:
    """Build a multi-turn trajectory exercising moves, status, Tera, switches, and late reveals."""
    turn0 = state(forced_switch=False, can_tera=True)
    turn0["weather"] = "raindance"
    turn0["battle_field"] = "electricterrain"
    turn0["player_conditions"] = "stealthrock spikes2"
    turn0["opponent_conditions"] = "toxicspikes reflect"
    turn0["player_active_pokemon"] = pokemon(
        "gholdengo",
        [
            move("makeitrain", "steel"),
            move("shadowball", "ghost"),
            move("recover", "normal"),
            move("nastyplot", "dark"),
        ],
    )
    turn0["player_active_pokemon"]["types"] = "steel ghost"
    turn0["player_active_pokemon"]["tera_type"] = "fighting"
    turn0["player_active_pokemon"]["ability"] = "goodasgold"
    turn0["player_active_pokemon"]["item"] = "choicescarf"
    turn0["player_active_pokemon"]["spa_boost"] = 2
    turn0["available_switches"] = [
        pokemon(
            "greattusk",
            [
                move("headlongrush", "ground"),
                move("rapidspin", "normal"),
                move("stealthrock", "rock"),
                move("closecombat", "fighting"),
            ],
        ),
        pokemon(
            "corviknight",
            [
                move("bodypress", "fighting"),
                move("defog", "flying"),
                move("roost", "flying"),
                move("uturn", "bug"),
            ],
        ),
    ]
    turn0["available_switches"][0]["types"] = "ground fighting"
    turn0["available_switches"][0]["status"] = "brn"
    turn0["available_switches"][1]["types"] = "flying steel"
    turn0["available_switches"][1]["item"] = "heavydutyboots"
    turn0["opponent_active_pokemon"] = pokemon("garganacl", [move("saltcure", "rock")])
    turn0["opponent_active_pokemon"]["types"] = "rock notype"
    turn0["opponent_active_pokemon"]["item"] = "unknownitem"
    turn0["opponent_active_pokemon"]["ability"] = "unknownability"
    turn0["opponent_active_pokemon"]["tera_type"] = "notype"
    turn0["opponent_teampreview"] = ["garganacl", "dragapult", "kingambit"]

    # Turn 1: garganacl reveals item/ability/second move, player has forced_switch=True.
    turn1 = deepcopy(turn0)
    turn1["forced_switch"] = True
    turn1["can_tera"] = False
    turn1["player_active_pokemon"]["hp_pct"] = 0.0
    turn1["player_active_pokemon"]["status"] = "fnt"
    turn1["opponent_active_pokemon"]["hp_pct"] = 0.65
    turn1["opponent_active_pokemon"]["item"] = "leftovers"
    turn1["opponent_active_pokemon"]["ability"] = "purifyingsalt"
    turn1["opponent_active_pokemon"]["moves"] = [
        move("saltcure", "rock"),
        move("recover", "normal"),
    ]
    turn1["player_prev_move"] = move("shadowball", "ghost")
    turn1["opponent_prev_move"] = move("saltcure", "rock")

    # Turn 2: player switched to corviknight; opponent switches to dragapult & reveals tera/item/move.
    turn2 = deepcopy(turn1)
    turn2["forced_switch"] = False
    turn2["can_tera"] = True
    turn2["battle_field"] = "trickroom"
    turn2["player_active_pokemon"] = deepcopy(turn0["available_switches"][1])
    turn2["available_switches"] = [deepcopy(turn0["available_switches"][0])]
    turn2["opponent_active_pokemon"] = pokemon(
        "dragapult",
        [move("shadowball", "ghost")],
    )
    turn2["opponent_active_pokemon"]["types"] = "dragon ghost"
    turn2["opponent_active_pokemon"]["item"] = "choicespecs"
    turn2["opponent_active_pokemon"]["ability"] = "infiltrator"
    turn2["opponent_active_pokemon"]["tera_type"] = "ghost"
    turn2["opponent_active_pokemon"]["terastallized"] = True
    turn2["player_prev_move"] = move("nomove")
    turn2["opponent_prev_move"] = move("nomove")

    # Turn 3 (terminal): dragapult reveals dracometeor and kingambit is revealed on final state.
    term = deepcopy(turn2)
    term["opponent_active_pokemon"]["moves"] = [
        move("shadowball", "ghost"),
        move("dracometeor", "dragon"),
    ]
    term["battle_won"] = battle_won
    term["battle_lost"] = not battle_won

    # Extra terminal state revealing kingambit after dragapult faints.
    turn3 = deepcopy(turn2)
    turn3["player_active_pokemon"]["hp_pct"] = 0.45
    turn3["opponent_active_pokemon"]["moves"] = [
        move("shadowball", "ghost"),
        move("dracometeor", "dragon"),
    ]
    term_final = deepcopy(turn3)
    term_final["opponents_remaining"] = 2
    term_final["opponent_active_pokemon"] = pokemon(
        "kingambit",
        [move("suckerpunch", "dark"), move("kowtowcleave", "dark")],
    )
    term_final["opponent_active_pokemon"]["types"] = "dark steel"
    term_final["opponent_active_pokemon"]["item"] = "blackglasses"
    term_final["opponent_active_pokemon"]["ability"] = "supremeoverlord"
    term_final["opponent_active_pokemon"]["tera_type"] = "fairy"
    term_final["battle_won"] = battle_won
    term_final["battle_lost"] = not battle_won

    return {
        "states": [turn0, turn1, turn2, turn3, term_final],
        # Turn 0: Tera move A9; Turn 1: forced switch A4; Turn 2: move A0; Turn 3: move A3; terminal: -1
        "actions": [9, 4, 0, 3, -1],
    }


def _make_source_checkpoint(root: Path) -> Path:
    source = root / "source-checkpoint"
    source.mkdir(parents=True, exist_ok=True)
    metadata = {
        "qwen_mode": "lora",
        "interaction_d_model": 32,
        "interaction_attention_heads": 4,
        "interaction_layers": 1,
        "interaction_feedforward_size": 64,
        "interaction_dropout": 0.0,
        "interaction_identity_embedding_size": 8,
    }
    head = InteractionPolicyHead(
        16,
        d_model=32,
        attention_heads=4,
        layers=1,
        feedforward_size=64,
        dropout=0.0,
        identity_embedding_size=8,
        qwen_mode="lora",
    )
    save_safetensors(
        {key: value.detach().contiguous() for key, value in head.state_dict().items()},
        source / "interaction_head.safetensors",
    )
    (source / "training_config.json").write_text(json.dumps(metadata), encoding="utf-8")
    return source


def _write_tar_lz4(archive_path: Path, members: list[tuple[str, bytes]]) -> None:
    raw_tar = io.BytesIO()
    with tarfile.open(fileobj=raw_tar, mode="w") as stream:
        for member_name, payload in members:
            info = tarfile.TarInfo(member_name)
            info.size = len(payload)
            stream.addfile(info, io.BytesIO(payload))
    archive_path.write_bytes(lz4.frame.compress(raw_tar.getvalue()))


class CompactCacheTests(unittest.TestCase):
    def test_vocab_fits_uint16_and_column_partition_is_exact(self) -> None:
        self.assertLessEqual(max(INTERACTION_VOCAB_SIZES.values()), np.iinfo(np.uint16).max)
        self.assertEqual(STATE_SHARED_NUMERIC_COUNT + ACTION_SPECIFIC_NUMERIC_COUNT, 207)
        self.assertEqual(STATE_SHARED_IDENTITY_COUNT + ACTION_SPECIFIC_IDENTITY_COUNT, 32)
        self.assertEqual(STATE_SHARED_NUMERIC_COUNT, 55)
        self.assertEqual(ACTION_SPECIFIC_NUMERIC_COUNT, 152)
        self.assertEqual(STATE_SHARED_IDENTITY_COUNT, 15)
        self.assertEqual(ACTION_SPECIFIC_IDENTITY_COUNT, 17)

    def test_bit_for_bit_lossless_reconstruction_across_diverse_turns(self) -> None:
        trajectory = _rich_multiturn_trajectory(battle_won=True)
        counters: Counter[str] = Counter()
        metadata = ReplayMetadata("battle-rich-1", 1850, None, "WIN")
        rows = trajectory_rows(
            "gen9ou/battle-rich-1_1850_a_vs_b_01-02-2025_WIN.json",
            trajectory,
            metadata,
            "train",
            counters,
        )
        self.assertEqual(len(rows), 4)

        packed = pack_trajectory_rows(
            rows,
            raw_states=trajectory["states"],  # type: ignore[arg-type]
            verify_invariance=True,
        )
        reconstructed_batch = reconstruct_interaction_batch(packed)

        for idx, row in enumerate(rows):
            expected = build_interaction_features(row)
            compact_turn = extract_compact_turn(row, verify_invariance=True)
            reconstructed_row = reconstruct_interaction_row(compact_turn)

            for name, (expected_dtype, expected_tail) in INTERACTION_V1_SPECS.items():
                expected_arr = np.asarray(expected[name], dtype=expected_dtype)
                row_arr = reconstructed_row[name]
                batch_arr = reconstructed_batch[name][idx]

                self.assertEqual(row_arr.dtype, np.dtype(expected_dtype), name)
                self.assertEqual(row_arr.shape, expected_tail, name)
                self.assertEqual(batch_arr.dtype, np.dtype(expected_dtype), name)
                self.assertEqual(batch_arr.shape, expected_tail, name)

                if np.dtype(expected_dtype) == np.float16:
                    self.assertTrue(
                        np.array_equal(
                            row_arr.view(np.uint16), expected_arr.view(np.uint16)
                        ),
                        f"Bit mismatch in row reconstruction for {name} at turn {idx}",
                    )
                    self.assertTrue(
                        np.array_equal(
                            batch_arr.view(np.uint16), expected_arr.view(np.uint16)
                        ),
                        f"Bit mismatch in batch reconstruction for {name} at turn {idx}",
                    )
                else:
                    self.assertTrue(
                        np.array_equal(row_arr, expected_arr),
                        f"Mismatch in row reconstruction for {name} at turn {idx}",
                    )
                    self.assertTrue(
                        np.array_equal(batch_arr, expected_arr),
                        f"Mismatch in batch reconstruction for {name} at turn {idx}",
                    )

            # Confirm illegal action rows are exact zero bits.
            illegal = reconstructed_row["candidate_mask"] == 0
            if bool(illegal.any()):
                self.assertTrue(
                    np.all(
                        reconstructed_row["candidate_numeric"][illegal].view(np.uint16) == 0
                    )
                )
                self.assertTrue(np.all(reconstructed_row["candidate_ids"][illegal] == 0))

        # Confirm StructuredPolicyCollator produces bit-identical PyTorch tensors for both paths.
        with tempfile.TemporaryDirectory() as tmp:
            shard_path = Path(tmp) / "part-000000.ptc.lz4"
            write_compact_shard(shard_path, packed)
            ds_reconstructed = CompactTurnDataset(shard_paths=[shard_path], reconstruct=True)
            ds_compact = CompactTurnDataset(shard_paths=[shard_path], reconstruct=False)
            collator = StructuredPolicyCollator()
            batch_from_reconstructed = collator([ds_reconstructed[i] for i in range(len(rows))])
            batch_from_compact = collator([ds_compact[i] for i in range(len(rows))])
            self.assertEqual(set(batch_from_reconstructed), set(batch_from_compact))
            for key in batch_from_reconstructed:
                self.assertTrue(
                    torch.equal(batch_from_reconstructed[key], batch_from_compact[key]),
                    f"Collator tensor mismatch on {key}",
                )

    def test_opponent_final_ids_captures_future_reveals_without_decision_time_leakage(
        self,
    ) -> None:
        trajectory = _rich_multiturn_trajectory(battle_won=True)
        counters: Counter[str] = Counter()
        metadata = ReplayMetadata("battle-belief-1", 1900, None, "WIN")
        rows = trajectory_rows(
            "gen9ou/battle-belief-1_1900_a_vs_b_01-02-2025_WIN.json",
            trajectory,
            metadata,
            "train",
            counters,
        )
        packed = pack_trajectory_rows(
            rows,
            raw_states=trajectory["states"],  # type: ignore[arg-type]
        )

        # Field indices in POKEMON_ID_FIELDS: species=0, item=1, ability=2, tera_type=5, move_1=7..10
        id_names = [name for name, _ in POKEMON_ID_FIELDS]
        item_idx = id_names.index("item")
        ability_idx = id_names.index("ability")
        tera_idx = id_names.index("tera_type")
        move1_idx = id_names.index("move_1")

        # Turn 0 opponent slots are indices 6, 7, 8 (garganacl, dragapult, kingambit).
        turn0_opp = packed["pokemon_ids"][0, 6:12]
        # Turn 0 garganacl has unknown item/ability and only saltcure (no Turn 1 reveals leaked).
        self.assertEqual(int(turn0_opp[0, 0]), _species_identity({"name": "garganacl"}))
        self.assertEqual(int(turn0_opp[0, item_idx]), 0)
        self.assertNotEqual(int(turn0_opp[0, ability_idx]), identity("ability", "purifyingsalt"))
        self.assertEqual(int(turn0_opp[0, ability_idx]), identity("ability", None))
        self.assertEqual(int(turn0_opp[0, move1_idx]), _move_identity("saltcure"))
        self.assertEqual(int(turn0_opp[0, move1_idx + 1]), 0)
        # Turn 0 dragapult & kingambit are unrevealed preview slots -> zero item/ability/tera/moves.
        for slot in (1, 2):
            self.assertGreater(int(turn0_opp[slot, 0]), 0)
            self.assertEqual(int(turn0_opp[slot, item_idx]), 0)
            self.assertEqual(int(turn0_opp[slot, ability_idx]), 0)
            self.assertEqual(int(turn0_opp[slot, tera_idx]), 0)
            self.assertEqual(int(turn0_opp[slot, move1_idx]), 0)

        # End-of-trajectory opponent_final_ids [1, 6, 8] captures ALL later reveals,
        # including kingambit revealed only on the terminal state!
        final_ids = packed["opponent_final_ids"][0]
        self.assertEqual(final_ids.shape, (6, 8))
        # Slot 0: garganacl -> leftovers, purifyingsalt, no tera revealed (0), recover + saltcure
        self.assertEqual(int(final_ids[0, 0]), _species_identity({"name": "garganacl"}))
        self.assertEqual(int(final_ids[0, 1]), identity("item", "leftovers"))
        self.assertEqual(int(final_ids[0, 2]), identity("ability", "purifyingsalt"))
        self.assertEqual(int(final_ids[0, 3]), 0)
        self.assertEqual(int(final_ids[0, 4]), _move_identity("recover"))
        self.assertEqual(int(final_ids[0, 5]), _move_identity("saltcure"))
        # Slot 1: dragapult -> choicespecs, infiltrator, ghost tera, dracometeor + shadowball
        self.assertEqual(int(final_ids[1, 0]), _species_identity({"name": "dragapult"}))
        self.assertEqual(int(final_ids[1, 1]), identity("item", "choicespecs"))
        self.assertEqual(int(final_ids[1, 2]), identity("ability", "infiltrator"))
        self.assertEqual(int(final_ids[1, 3]), identity("type", "ghost"))
        self.assertEqual(int(final_ids[1, 4]), _move_identity("dracometeor"))
        self.assertEqual(int(final_ids[1, 5]), _move_identity("shadowball"))
        # Slot 2: kingambit (revealed ONLY on terminal state) -> blackglasses, supremeoverlord, fairy
        self.assertEqual(int(final_ids[2, 0]), _species_identity({"name": "kingambit"}))
        self.assertEqual(int(final_ids[2, 1]), identity("item", "blackglasses"))
        self.assertEqual(int(final_ids[2, 2]), identity("ability", "supremeoverlord"))
        self.assertEqual(int(final_ids[2, 3]), identity("type", "fairy"))
        self.assertEqual(int(final_ids[2, 4]), _move_identity("kowtowcleave"))
        self.assertEqual(int(final_ids[2, 5]), _move_identity("suckerpunch"))
        # Slots 3..5 unused -> all zero
        self.assertTrue(np.all(final_ids[3:] == 0))

        # Verify an opponent revealed without ever showing its ability gets exact 0 (unknown) in final_ids.
        unknown_traj = {
            "states": [deepcopy(trajectory["states"][0]), deepcopy(trajectory["states"][0])],
            "actions": [0, -1],
        }
        unknown_rows = trajectory_rows(
            "gen9ou/battle-unk_1800_a_vs_b_01-02-2025_WIN.json",
            unknown_traj,
            ReplayMetadata("battle-unk", 1800, None, "WIN"),
            "train",
            Counter(),
        )
        unknown_packed = pack_trajectory_rows(unknown_rows, raw_states=unknown_traj["states"])
        self.assertEqual(int(unknown_packed["opponent_final_ids"][0, 0, 1]), 0)
        self.assertEqual(int(unknown_packed["opponent_final_ids"][0, 0, 2]), 0)

    def test_single_pass_tar_lz4_prepare_resume_gates_and_zero_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "gen9ou.tar.lz4"
            members: list[tuple[str, bytes]] = []
            # Build 20 battles with 2 POVs each for battle-0..battle-1 to verify battle-level split.
            for index in range(24):
                traj = _rich_multiturn_trajectory(battle_won=(index % 2 == 0))
                encoded = lz4.frame.compress(json.dumps(traj).encode("utf-8"))
                outcome = "WIN" if index % 2 == 0 else "LOSS"
                members.append(
                    (
                        f"gen9ou/battle-{index}_1800_p1_vs_p2_01-02-2025_{outcome}.json.lz4",
                        encoded,
                    )
                )
            _write_tar_lz4(archive, members)

            output_dir = root / "compact"
            settings = {
                "split_config": SplitConfig(
                    seed=42, train_fraction=0.6, validation_fraction=0.2
                ),
                "workers": 2,
                "shard_trajectories": 6,
                "progress_every": 0,
                "require_outcome": True,
            }

            # 1. Trigger storage guard after shard 0 -> interrupted manifest.
            with (
                redirect_stdout(io.StringIO()),
                self.assertRaisesRegex(RuntimeError, "exceeded its storage limit"),
            ):
                prepare_compact_dataset(
                    [archive],
                    output_dir,
                    maximum_output_bytes=1,
                    **settings,
                )
            interrupted = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(interrupted["status"], "interrupted")
            self.assertEqual(len(interrupted["shards"]), 1)

            # 2. Resume without storage limit -> completes seamlessly without duplicating shard 0.
            with redirect_stdout(io.StringIO()):
                manifest = prepare_compact_dataset([archive], output_dir, **settings)
                idempotent = prepare_compact_dataset([archive], output_dir, **settings)

            self.assertEqual(manifest["schema"], COMPACT_CACHE_SCHEMA)
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(idempotent["status"], "complete")
            self.assertTrue(is_compact_cache_dir(output_dir))
            # Zero intermediate JSONL files anywhere!
            self.assertEqual(list(output_dir.rglob("*.jsonl")), [])
            self.assertGreater(len(list(output_dir.rglob("*.ptc.lz4"))), 0)

            summary = manifest["summary"]
            self.assertEqual(summary["source_items"], 24)
            self.assertEqual(summary["total_trajectories"], 24)
            self.assertEqual(summary["total_rows"], 24 * 4)
            self.assertEqual(summary["action_parity"]["unmapped_actions"], 0)
            self.assertGreater(summary["compressed_bytes"], 0)
            self.assertGreater(summary["uncompressed_compact_bytes"], summary["compressed_bytes"])
            self.assertEqual(
                summary["interaction_v1_equivalent_bytes"],
                summary["total_rows"] * INTERACTION_V1_BYTES_PER_ROW,
            )
            self.assertGreater(summary["bytes_per_row"], 0.0)
            self.assertGreater(summary["compression_vs_interaction_v1"], 2.0)

            # 3. Verify action parity gate fails when an unmapped action is present.
            bad_archive = root / "bad.tar.lz4"
            bad_traj = {
                "states": [state(forced_switch=True), terminal_state()],
                # Action 0 (move) is illegal on a forced_switch turn!
                "actions": [0, -1],
            }
            _write_tar_lz4(
                bad_archive,
                [
                    (
                        "gen9ou/bad-1_1800_p1_vs_p2_01-02-2025_WIN.json.lz4",
                        lz4.frame.compress(json.dumps(bad_traj).encode("utf-8")),
                    )
                ],
            )
            with (
                redirect_stdout(io.StringIO()),
                self.assertRaisesRegex(ValueError, "Metamon action parity failed"),
            ):
                prepare_compact_dataset(
                    [bad_archive],
                    root / "bad-out",
                    split_config=SplitConfig(seed=42),
                    workers=1,
                    shard_trajectories=1,
                    progress_every=0,
                    maximum_unmapped_fraction=0.0,
                )

            # 4. Verify sampled-out members are skipped pre-decode.
            skip_idx = 0
            while _trajectory_is_selected(f"skip-{skip_idx}", seed=42, sample_rate=0.05):
                skip_idx += 1
            skip_archive = root / "skip.tar.lz4"
            _write_tar_lz4(
                skip_archive,
                [
                    (
                        f"gen9ou/skip-{skip_idx}_1800_p1_vs_p2_01-02-2025_WIN.json",
                        b"deliberately invalid json that must not be decoded",
                    )
                ],
            )
            with redirect_stdout(io.StringIO()):
                skip_report = prepare_compact_dataset(
                    [skip_archive],
                    root / "skip-out",
                    split_config=SplitConfig(seed=42),
                    trajectory_sample_rate=0.05,
                    workers=1,
                    shard_trajectories=1,
                    progress_every=0,
                )
            self.assertEqual(skip_report["summary"]["counters"]["trajectories_sampled_out"], 1)
            self.assertNotIn("decode_errors", skip_report["summary"]["counters"])

    def test_turn_dataset_lru_bound_and_shard_grouped_sampler_no_thrashing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            traj = _rich_multiturn_trajectory(battle_won=True)
            rows = trajectory_rows(
                "gen9ou/battle-lru_1800_a_vs_b_01-02-2025_WIN.json",
                traj,
                ReplayMetadata("battle-lru", 1800, None, "WIN"),
                "train",
                Counter(),
            )
            single_chunk = pack_trajectory_rows(
                rows, raw_states=traj["states"]  # type: ignore[arg-type]
            )
            # Create 6 shards, each with 3 trajectories (12 rows/shard -> 72 total rows).
            shard_paths: list[Path] = []
            for shard_idx in range(6):
                combined = concatenate_compact_chunks([single_chunk, single_chunk, single_chunk])
                shard_path = root / f"part-{shard_idx:06d}.ptc.lz4"
                write_compact_shard(shard_path, combined)
                shard_paths.append(shard_path)

            # Verify header read does not decompress payload.
            with patch("lz4.frame.decompress", side_effect=AssertionError("must not decompress")):
                reader = CompactShardReader(shard_paths[0])
                self.assertEqual(reader.rows, 12)
                self.assertEqual(reader.trajectories, 3)

            # Verify bounded LRU cache and zero thrashing with ShardGroupedBatchSampler.
            dataset = CompactTurnDataset(
                shard_paths=shard_paths, max_cached_shards=2, reconstruct=False
            )
            self.assertEqual(len(dataset), 72)

            # Pickling clears the LRU cache (safe for spawn DataLoader workers).
            _ = dataset[0]
            self.assertEqual(len(dataset._cache), 1)
            unpickled = pickle.loads(pickle.dumps(dataset))
            self.assertEqual(len(unpickled._cache), 0)

            sampler = ShardGroupedBatchSampler(
                dataset, batch_size=5, shuffle=True, shard_window=1, seed=123
            )
            self.assertEqual(len(sampler), (72 + 5 - 1) // 5)

            decompress_calls = 0
            original_read = CompactShardReader.read_arrays

            def counted_read(reader_self: CompactShardReader) -> dict[str, np.ndarray]:
                nonlocal decompress_calls
                decompress_calls += 1
                return original_read(reader_self)

            epoch0_indices: list[int] = []
            dataset._cache.clear()
            with patch.object(CompactShardReader, "read_arrays", autospec=True, side_effect=counted_read):
                for batch_indices in sampler:
                    for index in batch_indices:
                        _ = dataset[index]
                        self.assertLessEqual(len(dataset._cache), 2)
                        epoch0_indices.append(index)

            # Every index visited exactly once and each shard decompressed at most ONCE!
            self.assertEqual(sorted(epoch0_indices), list(range(72)))
            self.assertEqual(decompress_calls, 6)

            epoch1_indices = [idx for batch in sampler for idx in batch]
            self.assertEqual(sorted(epoch1_indices), list(range(72)))
            self.assertNotEqual(epoch0_indices, epoch1_indices)

            # Also verify sampler works cleanly over ConcatDataset + Subset (rehearsal mixing).
            mixed = ConcatDataset([dataset, Subset(dataset, [0, 15, 30, 45, 60])])
            mixed_sampler = ShardGroupedBatchSampler(mixed, batch_size=8, shuffle=True, seed=7)
            mixed_indices = [idx for batch in mixed_sampler for idx in batch]
            self.assertEqual(sorted(mixed_indices), list(range(len(mixed))))

    def test_sequence_dataset_windows_burn_in_lookahead_and_collation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Build a long 10-turn trajectory and a short 3-turn trajectory in 2 shards.
            base_state = state()
            long_states = [deepcopy(base_state) for _ in range(10)]
            for turn_idx, st in enumerate(long_states):
                st["player_active_pokemon"]["hp_pct"] = max(0.1, 1.0 - 0.05 * turn_idx)
            long_states.append(terminal_state())
            long_traj = {
                "states": long_states,
                "actions": [0, 1, 2, 0, 4, 0, 1, 2, 0, 1, -1],
            }
            # Fix turn 5 switch legality: keep action 0 on all turns so all 10 decisions are valid.
            long_traj["actions"] = [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, -1]
            long_rows = trajectory_rows(
                "gen9ou/long-1_1800_a_vs_b_01-02-2025_WIN.json",
                long_traj,
                ReplayMetadata("long-1", 1800, None, "WIN"),
                "train",
                Counter(),
            )
            self.assertEqual(len(long_rows), 10)

            short_traj = _rich_multiturn_trajectory(battle_won=False)
            short_rows = trajectory_rows(
                "gen9ou/short-1_1750_a_vs_b_01-02-2025_LOSS.json",
                short_traj,
                ReplayMetadata("short-1", 1750, None, "LOSS"),
                "train",
                Counter(),
            )
            self.assertEqual(len(short_rows), 4)

            shard0 = root / "part-000000.ptc.lz4"
            shard1 = root / "part-000001.ptc.lz4"
            write_compact_shard(
                shard0,
                pack_trajectory_rows(long_rows, raw_states=long_states),
            )
            write_compact_shard(
                shard1,
                pack_trajectory_rows(
                    short_rows, raw_states=short_traj["states"]  # type: ignore[arg-type]
                ),
            )

            seq_ds = CompactSequenceDataset(
                shard_paths=[shard0, shard1],
                sequence_length=4,
                burn_in=2,
                max_cached_shards=2,
            )
            # 10 turns with seq_len=4 -> 3 windows: [0..4), [4..8), [8..10)
            # 4 turns with seq_len=4 -> 1 window: [0..4)
            self.assertEqual(len(seq_ds), 4)

            # Check every turn in long_traj has loss_mask==True in exact 1 window.
            w0, w1, w2, w3 = seq_ds[0], seq_ds[1], seq_ds[2], seq_ds[3]
            # w0: train=[0,4), window_start=0, fetch_end=5 -> len=5 (4 train + 1 lookahead)
            self.assertEqual(int(w0["actions"].shape[0]), 5)
            self.assertEqual(w0["loss_mask"].tolist(), [True, True, True, True, False])
            self.assertEqual(w0["has_next"].tolist(), [True, True, True, True, True])
            self.assertEqual(int(w0["previous_actions"][0].item()), PREVIOUS_ACTION_SENTINEL)
            # w1: train=[4,8), burn_in=2 -> window_start=2, fetch_end=9 -> len=7 (2 burnin + 4 train + 1 lookahead)
            self.assertEqual(int(w1["actions"].shape[0]), 7)
            self.assertEqual(
                w1["loss_mask"].tolist(), [False, False, True, True, True, True, False]
            )
            # w2: train=[8,10), burn_in=2 -> window_start=6, fetch_end=10 -> len=4 (2 burnin + 2 train)
            self.assertEqual(int(w2["actions"].shape[0]), 4)
            self.assertEqual(w2["loss_mask"].tolist(), [False, False, True, True])
            self.assertEqual(w2["has_next"].tolist(), [True, True, True, False])
            self.assertEqual(w2["dones"].tolist(), [False, False, False, True])
            # Total loss_mask turns across long_traj windows == 10
            total_long_loss = sum(int(w["loss_mask"].sum().item()) for w in (w0, w1, w2))
            self.assertEqual(total_long_loss, 10)
            # w3: short_traj has 4 turns -> len=4, all loss_mask=True, opponent_final_ids shape (6, 8)
            self.assertEqual(tuple(w3["opponent_final_ids"].shape), (6, 8))
            self.assertEqual(w3["dones"].tolist(), [False, False, False, True])

            # Collate variable-length windows into a single padded batch.
            batch = collate_compact_sequences([w0, w1, w2, w3])
            self.assertEqual(tuple(batch["actions"].shape), (4, 7))
            self.assertEqual(tuple(batch["state_candidate_numeric"].shape), (4, 7, 55))
            self.assertEqual(tuple(batch["action_candidate_numeric"].shape), (4, 7, 13, 152))
            self.assertEqual(tuple(batch["opponent_final_ids"].shape), (4, 6, 8))
            # Padded positions get sequence_mask=False, loss_mask=False, and harmless A0 legal mask.
            padded = ~batch["sequence_mask"]
            self.assertTrue(bool(padded.any()))
            self.assertFalse(bool(batch["loss_mask"][padded].any()))
            self.assertTrue(bool(batch["candidate_mask"][..., 0][padded].all()))

    def test_sequence_sampler_multi_source_weights_limits_and_padding_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Build 1 long (10-turn -> 3 windows at seq_len=4, burn_in=2) and 1 short (4-turn -> 1 window).
            base_state = state()
            long_states = [deepcopy(base_state) for _ in range(10)]
            for turn_idx, st in enumerate(long_states):
                st["player_active_pokemon"]["hp_pct"] = max(0.1, 1.0 - 0.05 * turn_idx)
            long_states.append(terminal_state())
            long_traj = {
                "states": long_states,
                "actions": [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, -1],
            }
            long_rows = trajectory_rows(
                "gen9ou/long-seq_1800_a_vs_b_01-02-2025_WIN.json",
                long_traj,
                ReplayMetadata("long-seq", 1800, None, "WIN"),
                "train",
                Counter(),
            )
            short_traj = _rich_multiturn_trajectory(battle_won=False)
            short_rows = trajectory_rows(
                "gen9ou/short-seq_1750_a_vs_b_01-02-2025_LOSS.json",
                short_traj,
                ReplayMetadata("short-seq", 1750, None, "LOSS"),
                "train",
                Counter(),
            )
            long_chunk = pack_trajectory_rows(long_rows, raw_states=long_states)
            short_chunk = pack_trajectory_rows(
                short_rows, raw_states=short_traj["states"]  # type: ignore[arg-type]
            )
            shard_payload = concatenate_compact_chunks([long_chunk, short_chunk])

            # Create two distinct sources with 3 shards each (4 windows/shard -> 12 windows/source).
            source_a_shards: list[Path] = []
            source_b_shards: list[Path] = []
            for idx in range(3):
                path_a = root / "pac-base" / f"part-{idx:06d}.ptc.lz4"
                path_b = root / "human" / f"part-{idx:06d}.ptc.lz4"
                write_compact_shard(path_a, shard_payload)
                write_compact_shard(path_b, shard_payload)
                source_a_shards.append(path_a)
                source_b_shards.append(path_b)

            ds_base = CompactSequenceDataset(
                shard_paths=source_a_shards,
                sequence_length=4,
                burn_in=2,
                max_cached_shards=2,
                actor_weight=1.0,
                source_name="pac-base",
            )
            ds_human = CompactSequenceDataset(
                shard_paths=source_b_shards,
                sequence_length=4,
                burn_in=2,
                max_cached_shards=2,
                actor_weight=1.5,
                source_name="human-1600",
            )
            self.assertEqual(len(ds_base), 12)
            self.assertEqual(ds_base.trajectory_count, 6)

            # Check compact keys (no bloated 207-float candidate_numeric), is_trajectory_start,
            # actor_weight, and opponent_final_ids on individual windows.
            w0, w1, w2, w3 = ds_base[0], ds_base[1], ds_base[2], ds_base[3]
            self.assertNotIn("candidate_numeric", w0)
            self.assertNotIn("candidate_ids", w0)
            self.assertEqual(bool(w0["is_trajectory_start"].item()), True)
            self.assertEqual(bool(w1["is_trajectory_start"].item()), False)
            self.assertEqual(bool(w2["is_trajectory_start"].item()), False)
            self.assertEqual(bool(w3["is_trajectory_start"].item()), True)
            self.assertEqual(w0["is_trajectory_start"].dtype, torch.bool)
            self.assertEqual(w0["actor_weight"].dtype, torch.float32)
            self.assertAlmostEqual(float(w0["actor_weight"].item()), 1.0)
            self.assertAlmostEqual(float(ds_human[0]["actor_weight"].item()), 1.5)
            self.assertEqual(tuple(w0["opponent_final_ids"].shape), (6, 8))

            # Check max_trajectories and max_windows caps (and unused shards stay unopened).
            capped_traj = CompactSequenceDataset(
                shard_paths=source_a_shards,
                sequence_length=4,
                burn_in=2,
                max_trajectories=2,
            )
            self.assertEqual(capped_traj.trajectory_count, 2)
            self.assertEqual(len(capped_traj), 4)
            capped_win = CompactSequenceDataset(
                shard_paths=source_a_shards,
                sequence_length=4,
                burn_in=2,
                max_windows=5,
            )
            self.assertEqual(len(capped_win), 5)

            # MultiSourceCompactSequenceDataset + ShardGroupedSequenceSampler:
            # 6 total shards across 2 sources, shared max_cached_shards=2, shard_window=2.
            multi = MultiSourceCompactSequenceDataset(
                [ds_base, ds_human],
                max_cached_shards=2,
            )
            self.assertEqual(len(multi), 24)
            ds_base._cache.clear()
            ds_human._cache.clear()

            seq_sampler = ShardGroupedSequenceSampler(
                multi,
                shuffle=True,
                shard_window=2,
                seed=77,
            )
            self.assertEqual(
                seq_sampler.shard_keys,
                [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)],
            )
            self.assertEqual(len(seq_sampler), 24)

            decompress_calls = 0
            original_read = CompactShardReader.read_arrays

            def counted_read(reader_self: CompactShardReader) -> dict[str, np.ndarray]:
                nonlocal decompress_calls
                decompress_calls += 1
                return original_read(reader_self)

            loader = DataLoader(
                multi,
                batch_size=5,
                sampler=seq_sampler,
                collate_fn=collate_compact_sequence_windows,
                num_workers=0,
            )
            seen_weights: list[float] = []
            seen_starts: list[bool] = []
            with patch.object(
                CompactShardReader, "read_arrays", autospec=True, side_effect=counted_read
            ):
                for batch in loader:
                    self.assertLessEqual(len(multi._cache), 2)
                    self.assertEqual(len(ds_base._cache), 0)
                    self.assertEqual(len(ds_human._cache), 0)
                    self.assertEqual(batch["opponent_final_ids"].shape[1:], (6, 8))
                    self.assertEqual(batch["is_trajectory_start"].dtype, torch.bool)
                    self.assertEqual(batch["actor_weight"].dtype, torch.float32)
                    seen_weights.extend(batch["actor_weight"].tolist())
                    seen_starts.extend(batch["is_trajectory_start"].tolist())

                    # Verify softmax over masked candidate logits never produces NaN on padded turns.
                    padded = ~batch["sequence_mask"]
                    self.assertFalse(bool(batch["loss_mask"][padded].any()))
                    self.assertTrue(bool(batch["candidate_mask"][..., 0][padded].all()))
                    dummy_logits = torch.zeros_like(
                        batch["candidate_mask"], dtype=torch.float32
                    ).masked_fill(~batch["candidate_mask"], float("-inf"))
                    probs = torch.softmax(dummy_logits, dim=-1)
                    self.assertTrue(bool(torch.isfinite(probs).all()))

            # Every shard across both sources decompressed at most ONCE!
            self.assertEqual(decompress_calls, 6)
            self.assertEqual(seen_weights.count(1.0), 12)
            self.assertEqual(seen_weights.count(1.5), 12)
            # 2 trajectories/shard * 6 shards = 12 true Turn-0 starts out of 24 windows.
            self.assertEqual(sum(seen_starts), 12)

            # Also verify ConcatDataset + ShardGroupedSequenceSampler in batch_sampler mode!
            concat_ds = ConcatDataset([ds_base, ds_human])
            batch_sampler = ShardGroupedSequenceSampler(
                concat_ds,
                batch_size=5,
                shuffle=True,
                shard_window=2,
                seed=99,
            )
            self.assertEqual(len(batch_sampler), (24 + 5 - 1) // 5)
            ds_base._cache.clear()
            ds_human._cache.clear()
            decompress_calls = 0
            epoch0_order: list[int] = []
            with patch.object(
                CompactShardReader, "read_arrays", autospec=True, side_effect=counted_read
            ):
                for batch_indices in batch_sampler:
                    for idx in batch_indices:
                        _ = concat_ds[idx]
                        epoch0_order.append(idx)
            self.assertEqual(sorted(epoch0_order), list(range(24)))
            self.assertEqual(decompress_calls, 6)

            epoch1_order = [idx for batch_indices in batch_sampler for idx in batch_indices]
            self.assertEqual(sorted(epoch1_order), list(range(24)))
            self.assertNotEqual(epoch0_order, epoch1_order)

            # Pickling MultiSourceCompactSequenceDataset clears its shared cache cleanly.
            unpickled_multi = pickle.loads(pickle.dumps(multi))
            self.assertEqual(len(unpickled_multi._cache), 0)

    def test_download_human_replays_local_fallback_and_listing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            downloaded_gz = root / "human-replays" / "gen9ou.tar.gz"
            downloaded_gz.parent.mkdir(parents=True, exist_ok=True)
            downloaded_gz.write_bytes(b"gz fixture")

            # 1. Existing local file is returned immediately without remote download.
            with patch(
                "pokemon_battler.data.metamon_assets._download_file",
                side_effect=AssertionError("must not download when already cached locally"),
            ):
                self.assertEqual(download_human_replays(root), downloaded_gz)

            # 2. Fallback from gen9ou.tar.gz -> gen9ou.tar.lz4 when .tar.gz is missing.
            downloaded_gz.unlink()
            downloaded_lz4 = root / "human-replays" / "gen9ou.tar.lz4"
            calls: list[tuple[str, str]] = []

            def fake_download(
                *, repo_id: str, filename: str, root: Path, revision: str
            ) -> Path:
                calls.append((repo_id, filename))
                if filename.endswith(".tar.gz"):
                    raise FileNotFoundError(filename)
                downloaded_lz4.write_bytes(b"lz4 fixture")
                return downloaded_lz4

            with patch(
                "pokemon_battler.data.metamon_assets._download_file",
                side_effect=fake_download,
            ):
                result = download_human_replays(root, battle_format="gen9ou")
            self.assertEqual(result, downloaded_lz4)
            self.assertEqual(
                calls,
                [
                    (METAMON_HUMAN_REPLAYS_REPO, "gen9ou.tar.gz"),
                    (METAMON_HUMAN_REPLAYS_REPO, "gen9ou.tar.lz4"),
                ],
            )

            # 3. Fallback to repo file listing when archive lives in a subdirectory.
            downloaded_lz4.unlink()
            nested_path = root / "human-replays" / "parsed" / "gen9ou.tar.lz4"

            def fake_nested_download(
                *, repo_id: str, filename: str, root: Path, revision: str
            ) -> Path:
                if filename == "parsed/gen9ou.tar.lz4":
                    nested_path.parent.mkdir(parents=True, exist_ok=True)
                    nested_path.write_bytes(b"nested fixture")
                    return nested_path
                raise FileNotFoundError(filename)

            with (
                patch(
                    "pokemon_battler.data.metamon_assets._download_file",
                    side_effect=fake_nested_download,
                ),
                patch(
                    "pokemon_battler.data.metamon_assets._list_repo_files",
                    return_value=["README.md", "parsed/gen9ou.tar.lz4"],
                ),
            ):
                nested_result = download_human_replays(root, battle_format="gen9ou")
            self.assertEqual(nested_result, nested_path)

    def test_structured_train_end_to_end_on_compact_shards_and_rehearsal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "gen9ou.tar.lz4"
            members: list[tuple[str, bytes]] = []
            for index in range(30):
                traj = _rich_multiturn_trajectory(battle_won=(index % 2 == 0))
                encoded = lz4.frame.compress(json.dumps(traj).encode("utf-8"))
                outcome = "WIN" if index % 2 == 0 else "LOSS"
                members.append(
                    (
                        f"gen9ou/train-battle-{index}_1800_a_vs_b_01-02-2025_{outcome}.json.lz4",
                        encoded,
                    )
                )
            _write_tar_lz4(archive, members)

            compact_dir = root / "compact"
            with redirect_stdout(io.StringIO()):
                prepare_compact_dataset(
                    [archive],
                    compact_dir,
                    split_config=SplitConfig(
                        seed=42, train_fraction=0.6, validation_fraction=0.25
                    ),
                    workers=2,
                    shard_trajectories=5,
                    progress_every=0,
                    require_outcome=True,
                )

            source = _make_source_checkpoint(root)
            # Smoke run 1: auto-detect compact cache via cache_dir with prepared_dir=None!
            with redirect_stdout(io.StringIO()):
                report = train_structured_policy(
                    source_checkpoint=source,
                    prepared_dir=None,
                    cache_dir=compact_dir,
                    output_dir=root / "candidate-1",
                    epochs=1,
                    batch_size=16,
                    eval_batch_size=16,
                    num_workers=0,
                    device_name="cpu",
                    log_steps=100,
                )
            self.assertEqual(report["cache_schema"], COMPACT_CACHE_SCHEMA)
            self.assertIsNone(report["prepared_dir"])
            self.assertGreater(report["updates"], 0)
            self.assertGreater(report["train_examples"], 0)
            self.assertGreater(report["validation_examples"], 0)
            cfg = json.loads(
                (root / "candidate-1" / "training_config.json").read_text(encoding="utf-8")
            )
            self.assertEqual(cfg["structured_policy_schema"], STRUCTURED_POLICY_SCHEMA)

            # Smoke run 2: explicit compact_cache_dir + compact rehearsal + spawn DataLoader workers!
            with redirect_stdout(io.StringIO()):
                continued = train_structured_policy(
                    source_checkpoint=root / "candidate-1",
                    compact_cache_dir=compact_dir,
                    rehearsal_compact_cache_dir=compact_dir,
                    rehearsal_ratio=0.25,
                    output_dir=root / "candidate-2",
                    epochs=1,
                    batch_size=16,
                    eval_batch_size=16,
                    num_workers=2,
                    device_name="cpu",
                    log_steps=100,
                )
            self.assertTrue(continued["continued_from_structured_head"])
            self.assertEqual(continued["cache_schema"], COMPACT_CACHE_SCHEMA)
            self.assertGreater(continued["rehearsal_examples"], 0)
            self.assertAlmostEqual(continued["rehearsal_ratio"], 0.25, delta=0.08)


if __name__ == "__main__":
    unittest.main()
