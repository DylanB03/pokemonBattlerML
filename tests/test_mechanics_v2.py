from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pokemon_battler.core.actions import ACTION_COUNT
from pokemon_battler.core.mechanics_v2 import (
    MECHANICS_FEATURE_COUNT,
    MECHANICS_FEATURE_NAMES,
    MECHANICS_IDENTITY_COUNT,
    MECHANICS_IDENTITY_NAMES,
    candidate_feature_matrix,
    candidate_identity_matrix,
)
from pokemon_battler.data.mechanics_cache import build_feature_cache, cache_is_current
from pokemon_battler.core.prompting import render_prompt
from pokemon_battler.data.training_data import JsonlOffsetDataset, MechanicsCacheDataset
from tests.helpers import move, pokemon, state


def feature(matrix: list[list[float]], action_id: int, name: str) -> float:
    return matrix[action_id][MECHANICS_FEATURE_NAMES.index(name)]


def identity(matrix: list[list[int]], action_id: int, name: str) -> int:
    return matrix[action_id][MECHANICS_IDENTITY_NAMES.index(name)]


class MechanicsV2Tests(unittest.TestCase):
    def test_schema_has_numeric_and_categorical_candidate_inputs(self) -> None:
        battle_state = state(forced_switch=True)
        features = candidate_feature_matrix(battle_state)
        identities = candidate_identity_matrix(battle_state)

        self.assertEqual(MECHANICS_FEATURE_COUNT, 207)
        self.assertEqual(MECHANICS_IDENTITY_COUNT, 32)
        self.assertEqual(len(features), ACTION_COUNT)
        self.assertTrue(all(len(row) == MECHANICS_FEATURE_COUNT for row in features))
        self.assertTrue(all(len(row) == MECHANICS_IDENTITY_COUNT for row in identities))
        self.assertTrue(all(value == 0 for value in identities[0]))
        self.assertNotEqual(
            identity(identities, 4, "actor_species"),
            identity(identities, 5, "actor_species"),
        )

    def test_compact_prompt_retains_names_without_move_stat_prose(self) -> None:
        prompt = render_prompt(state(), "mechanics-v2").lower()

        self.assertIn("zoroark", prompt)
        self.assertIn("a0:ironhead", prompt)
        self.assertIn("saltcure", prompt)
        self.assertNotIn("base_power", prompt)
        self.assertNotIn("current_pp", prompt)

    def test_special_status_moves_are_not_collapsed(self) -> None:
        battle_state = state(can_tera=False)
        reflect = move("reflect") | {"category": "status", "base_power": 0}
        light_screen = move("lightscreen") | {"category": "status", "base_power": 0}
        battle_state["player_active_pokemon"]["moves"] = [reflect, light_screen]
        features = candidate_feature_matrix(battle_state)
        identities = candidate_identity_matrix(battle_state)

        # Alphabetical order is Light Screen, Reflect.
        self.assertEqual(feature(features, 0, "sets_light_screen"), 1.0)
        self.assertEqual(feature(features, 1, "sets_reflect"), 1.0)
        self.assertNotEqual(
            identity(identities, 0, "candidate_move"),
            identity(identities, 1, "candidate_move"),
        )

    def test_distinct_abilities_have_distinct_exact_ids(self) -> None:
        first = state(can_tera=False)
        second = state(can_tera=False)
        first["player_active_pokemon"]["ability"] = "longreach"
        second["player_active_pokemon"]["ability"] = "technician"

        first_id = identity(candidate_identity_matrix(first), 0, "actor_ability")
        second_id = identity(candidate_identity_matrix(second), 0, "actor_ability")

        self.assertNotEqual(first_id, second_id)

    def test_side_conditions_and_original_tera_stab_remain_explicit(self) -> None:
        battle_state = state()
        battle_state["player_conditions"] = "stealthrock spikes3 reflect"
        battle_state["opponent_conditions"] = "toxicspikes2 lightscreen"
        battle_state["player_active_pokemon"]["moves"] = [move("tackle")]
        battle_state["player_active_pokemon"]["tera_type"] = "fire"
        features = candidate_feature_matrix(battle_state)

        self.assertEqual(feature(features, 0, "player_side_stealth_rock"), 1.0)
        self.assertEqual(feature(features, 0, "player_side_spikes_layers"), 1.0)
        self.assertEqual(feature(features, 0, "player_side_reflect"), 1.0)
        self.assertEqual(feature(features, 0, "opponent_side_toxic_spikes_layers"), 1.0)
        self.assertEqual(feature(features, 0, "opponent_side_light_screen"), 1.0)
        self.assertEqual(feature(features, 0, "stab_scaled"), 0.75)
        self.assertEqual(feature(features, 9, "stab_scaled"), 0.75)

    def test_supreme_overlord_scales_damage_with_fainted_allies(self) -> None:
        def damage_for_remaining(remaining: int) -> tuple[float, float]:
            battle_state = state(can_tera=False)
            battle_state["player_remaining"] = remaining
            kingambit = pokemon("kingambit", [move("kowtowcleave", "dark")])
            kingambit["types"] = "dark steel"
            kingambit["ability"] = "supremeoverlord"
            kingambit["base_atk"] = 135
            kingambit["item"] = "leftovers"
            tank = pokemon("dondozo")
            tank["types"] = "water notype"
            tank["base_hp"] = 200
            tank["base_def"] = 150
            tank["hp_pct"] = 1.0
            battle_state["player_active_pokemon"] = kingambit
            battle_state["opponent_active_pokemon"] = tank
            matrix = candidate_feature_matrix(battle_state)
            return (
                feature(matrix, 0, "damage_max_target_hp"),
                feature(matrix, 0, "damage_accounts_for_ability"),
            )

        dmg_0, flag_0 = damage_for_remaining(6)
        dmg_2, flag_2 = damage_for_remaining(4)
        dmg_5, flag_5 = damage_for_remaining(1)
        dmg_clamped, flag_clamped = damage_for_remaining(0)

        self.assertGreater(dmg_0, 0.0)
        self.assertEqual(flag_0, 0.0)
        self.assertEqual(flag_2, 1.0)
        self.assertEqual(flag_5, 1.0)
        self.assertEqual(flag_clamped, 1.0)
        self.assertAlmostEqual(dmg_2 / dmg_0, 1.2, places=6)
        self.assertAlmostEqual(dmg_5 / dmg_0, 1.5, places=6)
        self.assertAlmostEqual(dmg_clamped, dmg_5, places=6)

    def test_air_balloon_ground_immunity_in_v2_damage_and_defense(self) -> None:
        battle_state = state(can_tera=False)
        battle_state["player_active_pokemon"]["ability"] = "moldbreaker"
        battle_state["player_active_pokemon"]["item"] = "airballoon"
        battle_state["player_active_pokemon"]["types"] = "fire steel"
        battle_state["player_active_pokemon"]["moves"] = [move("earthquake", "ground")]

        heatran = pokemon("heatran", [move("earthquake", "ground")])
        heatran["types"] = "fire steel"
        heatran["item"] = "airballoon"
        battle_state["opponent_active_pokemon"] = heatran

        matrix = candidate_feature_matrix(battle_state)
        self.assertEqual(feature(matrix, 0, "effectiveness_immune"), 1.0)
        self.assertEqual(feature(matrix, 0, "ability_immunity_applied"), 0.0)
        self.assertEqual(feature(matrix, 0, "damage_max_target_hp"), 0.0)
        self.assertEqual(feature(matrix, 0, "ko_possible"), 0.0)
        # Defender's own Air Balloon makes it immune to opponent's known Earthquake.
        self.assertEqual(feature(matrix, 0, "candidate_known_defensive_worst"), 0.0)
        self.assertEqual(feature(matrix, 0, "candidate_known_move_immunity_fraction"), 1.0)

    def test_v2_cache_is_isolated_from_v1(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            data_file = Path(temp_dir) / "tiny.jsonl"
            data_file.write_text(
                json.dumps({"state": state(forced_switch=True), "action_id": 4}) + "\n",
                encoding="utf-8",
            )
            metadata = build_feature_cache(data_file, progress_every=0)
            cache = Path(metadata["cache_file"])
            dataset = MechanicsCacheDataset(JsonlOffsetDataset(data_file), cache)

            self.assertTrue(cache.name.endswith(".mechanics-v2.npy"))
            self.assertTrue(cache_is_current(data_file, cache))
            self.assertEqual(metadata["schema"], "mechanics-v2")
            self.assertEqual(
                dataset[0]["_mechanics_features"].shape,
                (ACTION_COUNT, MECHANICS_FEATURE_COUNT),
            )


if __name__ == "__main__":
    unittest.main()
