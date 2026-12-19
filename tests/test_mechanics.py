from __future__ import annotations

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from pokemon_battler.core.actions import ACTION_COUNT
from pokemon_battler.core.mechanics import (
    MECHANICS_FEATURE_COUNT,
    MECHANICS_FEATURE_NAMES,
    candidate_feature_matrix,
)
from pokemon_battler.data.mechanics_cache import build_feature_cache, cache_is_current
from pokemon_battler.core.prompting import render_prompt
from pokemon_battler.data.training_data import JsonlOffsetDataset, MechanicsCacheDataset
from pokemon_battler.models.interaction_features import _matchup_features
from tests.helpers import move, pokemon, state


def feature(matrix: list[list[float]], action_id: int, name: str) -> float:
    return matrix[action_id][MECHANICS_FEATURE_NAMES.index(name)]


class MechanicsTests(unittest.TestCase):
    def test_matrix_is_dense_mask_compatible_and_name_free(self) -> None:
        battle_state = state(forced_switch=True)
        matrix = candidate_feature_matrix(battle_state)
        prompt = render_prompt(battle_state, "mechanics-v1").lower()

        self.assertEqual(len(matrix), ACTION_COUNT)
        self.assertTrue(all(len(row) == MECHANICS_FEATURE_COUNT for row in matrix))
        self.assertTrue(all(value == 0 for value in matrix[0]))
        self.assertEqual(feature(matrix, 4, "action_switch"), 1.0)
        self.assertNotIn("thunderbolt", prompt)
        self.assertNotIn("saltcure", prompt)

    def test_type_immunity_and_status_boosts_are_explicit(self) -> None:
        immune_state = state(can_tera=False)
        immune_state["opponent_active_pokemon"]["types"] = "ground notype"
        matrix = candidate_feature_matrix(immune_state)
        # Alphabetical order is ironhead, protect, quickattack, thunderbolt.
        self.assertEqual(feature(matrix, 3, "effectiveness_immune"), 1.0)
        self.assertEqual(feature(matrix, 3, "damage_max_target_hp"), 0.0)

        boost_state = state(can_tera=False)
        setup = move("swordsdance")
        setup.update({"category": "status", "base_power": 0})
        boost_state["player_active_pokemon"]["moves"] = [setup]
        matrix = candidate_feature_matrix(boost_state)
        self.assertAlmostEqual(feature(matrix, 0, "self_atk_delta"), 2 / 6)
        self.assertEqual(feature(matrix, 0, "move_status"), 1.0)

    def test_switch_hazard_cost_respects_heavy_duty_boots(self) -> None:
        battle_state = state(forced_switch=True)
        without_boots = candidate_feature_matrix(battle_state)
        self.assertGreater(feature(without_boots, 4, "switch_entry_damage_fraction"), 0)

        with_boots_state = deepcopy(battle_state)
        # A4 is Alakazam after alphabetical sorting.
        with_boots_state["available_switches"][1]["item"] = "heavydutyboots"
        with_boots = candidate_feature_matrix(with_boots_state)
        self.assertEqual(feature(with_boots, 4, "switch_entry_damage_fraction"), 0.0)

    def test_toxic_spikes_are_not_counted_as_spikes_damage(self) -> None:
        battle_state = state(forced_switch=True)
        battle_state["player_conditions"] = "toxicspikes"
        matrix = candidate_feature_matrix(battle_state)

        self.assertEqual(feature(matrix, 4, "switch_entry_damage_fraction"), 0.0)
        self.assertEqual(feature(matrix, 4, "switch_hazard_toxic_spikes"), 1.0)

    def test_side_screen_is_not_labeled_as_a_hazard(self) -> None:
        battle_state = state(can_tera=False)
        screen = move("reflect")
        screen.update({"category": "status", "base_power": 0})
        battle_state["player_active_pokemon"]["moves"] = [screen]
        matrix = candidate_feature_matrix(battle_state)

        self.assertEqual(feature(matrix, 0, "sets_hazard"), 0.0)

    def test_air_balloon_grants_ground_immunity_and_avoids_grounded_hazards(self) -> None:
        # Heatran (Fire/Steel, 4x weak to Ground) holding Air Balloon is immune to Earthquake,
        # even when the attacker has Mold Breaker (Air Balloon is an item, not an ability).
        balloon_state = state(can_tera=False)
        balloon_state["player_active_pokemon"]["ability"] = "moldbreaker"
        balloon_state["player_active_pokemon"]["moves"] = [
            move("closecombat", "fighting"),
            move("earthquake", "ground"),
        ]
        heatran = pokemon("heatran")
        heatran["types"] = "fire steel"
        heatran["item"] = "airballoon"
        balloon_state["opponent_active_pokemon"] = heatran
        matrix = candidate_feature_matrix(balloon_state)

        # Alphabetical order: A0=closecombat, A1=earthquake.
        self.assertEqual(feature(matrix, 1, "effectiveness_immune"), 1.0)
        self.assertEqual(feature(matrix, 1, "effectiveness_scaled"), 0.0)
        self.assertEqual(feature(matrix, 1, "ability_immunity_applied"), 0.0)
        self.assertEqual(feature(matrix, 1, "damage_max_target_hp"), 0.0)
        # Non-Ground move still hits Heatran super-effectively (2x).
        self.assertEqual(feature(matrix, 0, "effectiveness_double"), 1.0)

        # Sanity check: Mold Breaker still bypasses Levitate when defender has no Air Balloon.
        levitate_state = deepcopy(balloon_state)
        levitate_state["opponent_active_pokemon"]["item"] = "leftovers"
        levitate_state["opponent_active_pokemon"]["ability"] = "levitate"
        levitate_matrix = candidate_feature_matrix(levitate_state)
        self.assertEqual(feature(levitate_matrix, 1, "effectiveness_quadruple"), 1.0)
        self.assertEqual(feature(levitate_matrix, 1, "ability_immunity_applied"), 0.0)

        # Hazard entry: Air Balloon avoids Spikes, Toxic Spikes, and Sticky Web,
        # while still taking Stealth Rock damage.
        hazard_state = state(forced_switch=True)
        hazard_state["player_conditions"] = "stealthrock spikes3 toxicspikes stickyweb"
        grounded_heatran = pokemon("heatran")
        grounded_heatran["types"] = "fire steel"
        grounded_heatran["item"] = "leftovers"
        balloon_heatran = deepcopy(grounded_heatran)
        balloon_heatran["item"] = "airballoon"

        hazard_state["available_switches"] = [grounded_heatran]
        grounded_matrix = candidate_feature_matrix(hazard_state)
        self.assertAlmostEqual(
            feature(grounded_matrix, 4, "switch_entry_damage_fraction"), 0.375
        )
        self.assertEqual(feature(grounded_matrix, 4, "switch_hazard_toxic_spikes"), 1.0)
        self.assertEqual(feature(grounded_matrix, 4, "switch_hazard_sticky_web"), 1.0)

        hazard_state["available_switches"] = [balloon_heatran]
        balloon_hazard_matrix = candidate_feature_matrix(hazard_state)
        self.assertAlmostEqual(
            feature(balloon_hazard_matrix, 4, "switch_entry_damage_fraction"), 0.125
        )
        self.assertEqual(feature(balloon_hazard_matrix, 4, "switch_hazard_toxic_spikes"), 0.0)
        self.assertEqual(feature(balloon_hazard_matrix, 4, "switch_hazard_sticky_web"), 0.0)

    def test_status_moves_do_not_pollute_switch_or_matchup_features(self) -> None:
        charizard = pokemon(
            "charizard",
            [
                move("roost", "flying") | {"category": "status", "base_power": 0},
                move("willowisp", "fire") | {"category": "status", "base_power": 0},
            ],
        )
        charizard["types"] = "fire flying"

        opponent = pokemon(
            "chesnaught",
            [
                move("stealthrock", "rock") | {"category": "status", "base_power": 0},
                move("thunderwave", "electric") | {"category": "status", "base_power": 0},
                move("willowisp", "fire") | {"category": "status", "base_power": 0},
                move("flamethrower", "fire") | {"category": "special", "base_power": 90},
            ],
        )
        opponent["types"] = "grass fighting"

        battle_state = state(forced_switch=True)
        battle_state["available_switches"] = [charizard]
        battle_state["opponent_active_pokemon"] = opponent
        matrix = candidate_feature_matrix(battle_state)

        # Only Flamethrower (0.5x vs Fire/Flying) is a damaging opponent move;
        # Stealth Rock (4x Rock) and Thunder Wave (2x Electric) must be ignored.
        self.assertAlmostEqual(feature(matrix, 4, "switch_known_defensive_worst"), 0.5 / 4.0)
        self.assertEqual(feature(matrix, 4, "switch_known_move_weakness_fraction"), 0.0)
        self.assertEqual(feature(matrix, 4, "switch_known_move_resistance_fraction"), 1.0)
        self.assertAlmostEqual(feature(matrix, 4, "switch_opponent_moves_known_fraction"), 0.25)
        # Charizard only knows status moves (Roost, Will-O-Wisp) -> no offensive pressure.
        self.assertEqual(feature(matrix, 4, "switch_best_offensive_effectiveness"), 0.0)
        self.assertEqual(feature(matrix, 4, "switch_best_damage_pressure"), 0.0)

        matchup = _matchup_features(charizard, opponent, generation=9)
        self.assertAlmostEqual(matchup["known_defensive_worst"], 0.5 / 4.0)
        self.assertEqual(matchup["known_move_weakness_fraction"], 0.0)
        self.assertEqual(matchup["known_move_resistance_fraction"], 1.0)
        self.assertAlmostEqual(matchup["opponent_moves_known_fraction"], 0.25)
        self.assertAlmostEqual(matchup["best_offensive_effectiveness"], 1.0 / 4.0)
        self.assertEqual(matchup["best_damage_pressure"], 0.0)

        # When opponent only knows status moves, defensive worst stays at neutral default (0.25)
        # in _matchup_features and 0.0 in _switch_features.
        status_only_opponent = deepcopy(opponent)
        status_only_opponent["moves"] = [
            move("stealthrock", "rock"),
            move("thunderwave", "electric"),
            move("roost", "flying"),
        ]
        status_only_matchup = _matchup_features(charizard, status_only_opponent, generation=9)
        self.assertAlmostEqual(status_only_matchup["known_defensive_worst"], 1.0 / 4.0)
        self.assertEqual(status_only_matchup["known_move_weakness_fraction"], 0.0)
        self.assertEqual(status_only_matchup["opponent_moves_known_fraction"], 0.0)

        battle_state["opponent_active_pokemon"] = status_only_opponent
        status_only_matrix = candidate_feature_matrix(battle_state)
        self.assertEqual(feature(status_only_matrix, 4, "switch_known_defensive_worst"), 0.0)
        self.assertEqual(feature(status_only_matrix, 4, "switch_known_move_weakness_fraction"), 0.0)

    def test_cache_round_trip_is_memory_mapped_and_versioned(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            data_file = root / "tiny.jsonl"
            rows = [
                {"state": state(forced_switch=True), "action_id": 4, "legal_action_ids": [4, 5]},
                {"state": state(can_tera=False), "action_id": 0},
            ]
            data_file.write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            cache = root / "tiny.mechanics-v1.npy"
            metadata = build_feature_cache(
                data_file,
                cache,
                schema="mechanics-v1",
                progress_every=0,
            )
            dataset = MechanicsCacheDataset(
                JsonlOffsetDataset(data_file),
                cache,
                mechanics_schema="mechanics-v1",
            )

            self.assertTrue(cache_is_current(data_file, cache, schema="mechanics-v1"))
            self.assertEqual(metadata["rows"], 2)
            self.assertEqual(dataset[0]["_mechanics_features"].shape, (13, MECHANICS_FEATURE_COUNT))
            self.assertEqual(np.load(cache, mmap_mode="r").dtype, np.float16)


if __name__ == "__main__":
    unittest.main()
