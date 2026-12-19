from __future__ import annotations

import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import Mock, patch

from pokemon_battler.evaluation.policy_suite import (
    _indexed_results,
    _per_player_team_breakdown,
    _player_team_chunks,
    _read_team_manifest,
    _resolve_enemy_teams,
    _resolve_player_teams,
    _resolve_preview_settings,
    _run_policy,
    build_parser,
)
from pokemon_battler.evaluation.structured_blend_sweep import (
    _sweep_configurations,
    build_parser as build_sweep_parser,
)
from pokemon_battler.showdown.live_eval import summarize_decision_trace


def _write_team(path: Path, species: str) -> Path:
    path.write_text(
        f"{species} @ Leftovers\nAbility: Pressure\n- Protect\n",
        encoding="utf-8",
    )
    return path


class PolicySuiteTests(unittest.TestCase):
    def test_manifest_resolution_and_max_player_teams(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            player_paths = [
                _write_team(root / f"p{index}.txt", f"PlayerMon{index}")
                for index in range(4)
            ]
            enemy_paths = [
                _write_team(root / f"e{index}.txt", f"EnemyMon{index}")
                for index in range(4)
            ]
            player_manifest = root / "players.txt"
            player_manifest.write_text(
                "# comment line\n"
                + "\n".join(str(path) for path in player_paths)
                + "\n",
                encoding="utf-8",
            )
            enemy_manifest = root / "enemies.txt"
            enemy_manifest.write_text(
                "\n".join(path.name for path in enemy_paths) + "\n",
                encoding="utf-8",
            )

            self.assertEqual(len(_read_team_manifest(player_manifest)), 4)
            args = build_parser().parse_args(
                [
                    "--candidate",
                    "cand",
                    "--champion",
                    "champ",
                    "--output-dir",
                    "out",
                    "--player-team-manifest",
                    str(player_manifest),
                    "--max-player-teams",
                    "2",
                    "--enemy-team-manifest",
                    str(enemy_manifest),
                    "--candidate-structured-only",
                    "--team-preview-policy",
                    "random",
                ]
            )
            self.assertTrue(args.candidate_structured_only)
            self.assertFalse(args.champion_structured_only)
            self.assertEqual(args.team_preview_policy, "random")

            resolved_players = _resolve_player_teams(args)
            self.assertEqual(resolved_players, [path.resolve() for path in player_paths[:2]])
            resolved_enemies = _resolve_enemy_teams(args)
            self.assertEqual(resolved_enemies, [path.resolve() for path in enemy_paths])

    def test_player_team_chunks_distribute_games_evenly_and_skip_zero_chunks(self) -> None:
        players = [Path(f"p{index}.txt") for index in range(3)]
        enemies = [Path(f"e{index}.txt") for index in range(10)]
        chunks = _player_team_chunks(players, enemies)
        self.assertEqual([len(chunk_enemies) for _, chunk_enemies in chunks], [4, 3, 3])
        self.assertEqual(
            [enemy for _, chunk_enemies in chunks for enemy in chunk_enemies],
            enemies,
        )

        short_chunks = _player_team_chunks(players, enemies[:2])
        self.assertEqual([team for team, _ in short_chunks], players[:2])
        self.assertEqual([len(chunk_enemies) for _, chunk_enemies in short_chunks], [1, 1])

    def test_preview_settings_respect_random_first_and_structured_only(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            ckpt = Path(temporary)
            (ckpt / "team_preview_head.safetensors").touch()
            self.assertEqual(
                _resolve_preview_settings(
                    ckpt,
                    requested_policy="random",
                    allow_learned_preview=True,
                    structured_only=False,
                ),
                (False, "random"),
            )
            self.assertEqual(
                _resolve_preview_settings(
                    ckpt,
                    requested_policy="random",
                    allow_learned_preview=True,
                    structured_only=True,
                ),
                (False, "random"),
            )
            self.assertEqual(
                _resolve_preview_settings(
                    ckpt,
                    requested_policy="learned",
                    allow_learned_preview=True,
                    structured_only=True,
                ),
                (False, "first"),
            )
            self.assertEqual(
                _resolve_preview_settings(
                    ckpt,
                    requested_policy="learned",
                    allow_learned_preview=True,
                    structured_only=False,
                ),
                (True, "learned"),
            )

    def test_indexed_results_uses_4_tuple_for_multiteam_and_3_tuple_for_single_team(
        self,
    ) -> None:
        single_team = {
            "battles": [
                {
                    "opponent": "PBFoulEvalW00",
                    "opponent_game_index": 0,
                    "scheduled_player_team_file": "p0.txt",
                    "scheduled_enemy_team_file": "e0.txt",
                    "won": True,
                },
                {
                    "opponent": "PBFoulEvalW01",
                    "opponent_game_index": 0,
                    "scheduled_player_team_file": "p0.txt",
                    "scheduled_enemy_team_file": "e1.txt",
                    "won": False,
                },
            ]
        }
        self.assertEqual(
            _indexed_results(single_team),
            {
                ("pbfoulevalw00", 0, "e0.txt"): 1,
                ("pbfoulevalw01", 0, "e1.txt"): 0,
            },
        )

        multi_team = {
            "battles": [
                {
                    "opponent": "PBFoulEvalW00",
                    "opponent_game_index": 0,
                    "scheduled_player_team_file": "p0.txt",
                    "scheduled_enemy_team_file": "e0.txt",
                    "won": True,
                },
                {
                    "opponent": "PBFoulEvalW00",
                    "opponent_game_index": 1,
                    "scheduled_player_team_file": "p1.txt",
                    "scheduled_enemy_team_file": "e1.txt",
                    "won": False,
                },
            ]
        }
        self.assertEqual(
            _indexed_results(multi_team),
            {
                ("pbfoulevalw00", 0, "p0.txt", "e0.txt"): 1,
                ("pbfoulevalw00", 1, "p1.txt", "e1.txt"): 0,
            },
        )

    def test_run_policy_reuses_single_runtime_and_aligns_out_of_order_workers(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            player_teams = [Path(f"player-{index}.txt") for index in range(3)]
            schedule = [Path(f"enemy-{index}.txt") for index in range(12)]
            args = Namespace(
                team_file=player_teams[0],
                opponents_dir=root / "opponents",
                server_port=8000,
                no_bootstrap_opponents=True,
                foul_play_search_time_ms=100,
                foul_play_parallelism=1,
                foul_play_search_threads=1,
                concurrent_games=2,
            )

            class FakeManager:
                def __init__(self, *_, username: str, foul_play_team_files, **__) -> None:
                    self.username = username
                    self.foul_play_team_files = list(foul_play_team_files)

                def prepare(self) -> None:
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    return False

            def make_fake_run_battles(*, reverse_worker_order: bool, win_pattern: list[bool]):
                seen_runtimes: list[object] = []
                battle_counter = 0

                async def fake_run_battles(
                    run_args,
                    _output_dir,
                    *,
                    external_opponent,
                    runtime=None,
                    trace_writer=None,
                ):
                    nonlocal battle_counter
                    seen_runtimes.append(runtime)
                    managers = list(external_opponent)
                    if reverse_worker_order:
                        managers = list(reversed(managers))
                    battles = []
                    for manager in managers:
                        for game_idx, enemy_team in enumerate(manager.foul_play_team_files):
                            won = win_pattern[battle_counter % len(win_pattern)]
                            battle_counter += 1
                            battles.append(
                                {
                                    "battle_id": f"battle-{battle_counter}",
                                    "won": won,
                                    "lost": not won,
                                    "turns": 10,
                                    "opponent": manager.username,
                                    "opponent_game_index": game_idx,
                                    "scheduled_player_team_file": str(run_args.team_file),
                                    "scheduled_enemy_team_file": str(enemy_team),
                                }
                            )
                    wins = sum(row["won"] for row in battles)
                    return {
                        "schema": "local-showdown-eval-v1",
                        "checkpoint": str(run_args.checkpoint),
                        "model": "structured-only" if run_args.structured_only else "qwen",
                        "policy_architecture": (
                            "structured-only" if run_args.structured_only else "interaction"
                        ),
                        "structured_only": bool(run_args.structured_only),
                        "requested_games": run_args.games,
                        "finished_games": len(battles),
                        "wins": wins,
                        "losses": len(battles) - wins,
                        "ties": 0,
                        "win_rate": wins / len(battles),
                        "decisions": len(battles) * 5,
                        "fallbacks": 0,
                        "fallback_rate": 0.0,
                        "inference_latency_seconds": {
                            "mean": 0.01,
                            "median": 0.01,
                            "p95": 0.02,
                            "max": 0.02,
                        },
                        "concurrent_games": len(managers),
                        "battles": battles,
                    }

                return fake_run_battles, seen_runtimes

            cand_runtime = object()
            champ_runtime = object()
            cand_run, cand_seen = make_fake_run_battles(
                reverse_worker_order=False,
                win_pattern=[True, False, True, True],
            )
            champ_run, champ_seen = make_fake_run_battles(
                reverse_worker_order=True,
                win_pattern=[False, False, True, False],
            )

            with (
                patch(
                    "pokemon_battler.evaluation.policy_suite.ExternalOpponentProcess",
                    side_effect=FakeManager,
                ),
                patch(
                    "pokemon_battler.evaluation.policy_suite.load_policy_runtime",
                    return_value=cand_runtime,
                ) as mock_load_cand,
                patch(
                    "pokemon_battler.evaluation.policy_suite._run_battles",
                    side_effect=cand_run,
                ),
            ):
                candidate_summary = _run_policy(
                    args,
                    Path("cand-ckpt"),
                    schedule,
                    root / "candidate",
                    player_teams=player_teams,
                    structured_only=True,
                    load_preview_head=False,
                    team_preview_policy="random",
                )

            with (
                patch(
                    "pokemon_battler.evaluation.policy_suite.ExternalOpponentProcess",
                    side_effect=FakeManager,
                ),
                patch(
                    "pokemon_battler.evaluation.policy_suite.load_policy_runtime",
                    return_value=champ_runtime,
                ) as mock_load_champ,
                patch(
                    "pokemon_battler.evaluation.policy_suite._run_battles",
                    side_effect=champ_run,
                ),
            ):
                champion_summary = _run_policy(
                    args,
                    Path("champ-ckpt"),
                    schedule,
                    root / "champion",
                    player_teams=player_teams,
                    structured_only=False,
                    load_preview_head=False,
                    team_preview_policy="random",
                )

            mock_load_cand.assert_called_once()
            mock_load_champ.assert_called_once()
            self.assertEqual(len(cand_seen), 3)
            self.assertTrue(all(rt is cand_runtime for rt in cand_seen))
            self.assertEqual(len(champ_seen), 3)
            self.assertTrue(all(rt is champ_runtime for rt in champ_seen))

            cand_index = _indexed_results(candidate_summary)
            champ_index = _indexed_results(champion_summary)
            self.assertEqual(len(cand_index), 12)
            self.assertEqual(cand_index.keys(), champ_index.keys())
            breakdown = _per_player_team_breakdown(
                cand_index, champ_index, player_teams=player_teams
            )
            self.assertEqual(len(breakdown), 3)
            self.assertTrue(all(row["games"] == 4 for row in breakdown))

    def test_summarize_decision_trace_reports_action_mix_tera_and_observations(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            trace = Path(temporary) / "decisions.jsonl"
            records = [
                {
                    "event": "decision",
                    "battle_id": "b1",
                    "fallback_reason": None,
                    "observation": {
                        "legal_action_ids": [0, 4, 9],
                        "state": {
                            "forced_switch": False,
                            "player_active_pokemon": {"terastallized": False},
                            "opponent_active_pokemon": {"terastallized": False},
                        },
                        "player_roster": [{"terastallized": False}],
                        "opponent_roster": [{"terastallized": False}],
                    },
                    "prediction": {"action_id": 9, "latency_seconds": 0.01},
                },
                {
                    "event": "decision",
                    "battle_id": "b1",
                    "fallback_reason": None,
                    "observation": {
                        "legal_action_ids": [0, 1, 4],
                        "state": {
                            "forced_switch": False,
                            "player_active_pokemon": {"terastallized": True},
                            "opponent_active_pokemon": {"terastallized": True},
                        },
                        "player_roster": [{"terastallized": True}],
                        "opponent_roster": [{"terastallized": True}],
                    },
                    "prediction": {"action_id": 4, "latency_seconds": 0.03},
                },
                {
                    "event": "decision",
                    "battle_id": "b2",
                    "fallback_reason": None,
                    "observation": {
                        "legal_action_ids": [4, 5],
                        "state": {
                            "forced_switch": True,
                            "player_active_pokemon": {"terastallized": False},
                            "opponent_active_pokemon": {"terastallized": False},
                        },
                        "player_roster": [{"terastallized": False}],
                        "opponent_roster": [{"terastallized": False}],
                    },
                    "prediction": {"action_id": 4, "latency_seconds": 0.02},
                },
            ]
            trace.write_text(
                "\n".join(json.dumps(record) for record in records) + "\n",
                encoding="utf-8",
            )
            metrics = summarize_decision_trace(trace)
            assert metrics is not None
            self.assertEqual(metrics["decisions"], 3)
            self.assertEqual(metrics["fallbacks"], 0)
            self.assertEqual(metrics["action_family_mix"]["all"]["switch_count"], 2)
            self.assertEqual(metrics["action_family_mix"]["all"]["tera_count"], 1)
            self.assertEqual(metrics["action_family_mix"]["non_forced"]["decisions"], 2)
            self.assertEqual(metrics["action_family_mix"]["non_forced"]["switch_count"], 1)
            self.assertEqual(metrics["action_family_mix"]["non_forced"]["tera_count"], 1)
            self.assertEqual(metrics["tera_usage"]["battles_seen"], 2)
            self.assertEqual(metrics["tera_usage"]["battles_with_tera_used"], 1)
            self.assertAlmostEqual(metrics["tera_usage"]["tera_used_battle_rate"], 0.5)
            self.assertEqual(
                metrics["terastallized_observations"]["player_active_terastallized"], 1
            )
            self.assertEqual(
                metrics["terastallized_observations"]["opponent_active_terastallized"], 1
            )
            self.assertAlmostEqual(metrics["inference_latency_seconds"]["mean"], 0.02)

    def test_structured_blend_sweep_supports_include_structured_only(self) -> None:
        args = build_sweep_parser().parse_args(
            [
                "--candidate",
                "cand",
                "--champion",
                "champ",
                "--output-dir",
                "out",
                "--blend-weight",
                "0.5",
                "--blend-weight",
                "0.75",
                "--include-structured-only",
            ]
        )
        self.assertTrue(args.include_structured_only)
        configs = _sweep_configurations(
            [0.5, 0.75], include_structured_only=args.include_structured_only
        )
        self.assertEqual(
            [
                (row["structured_blend_weight"], row["structured_only"])
                for row in configs
            ],
            [(0.5, False), (0.75, False), (None, True)],
        )


if __name__ == "__main__":
    unittest.main()
