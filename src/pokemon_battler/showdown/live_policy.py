from __future__ import annotations

from contextlib import nullcontext
import json
import math
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from html import unescape
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from poke_env.battle.abstract_battle import AbstractBattle
from poke_env.player.battle_order import BattleOrder
from poke_env.player.player import Player

from pokemon_battler.core.actions import action_label, describe_action
from pokemon_battler.core.observations import canonicalize_observation
from pokemon_battler.data.compact_cache import extract_compact_turn
from pokemon_battler.models.interaction_features import (
    build_interaction_observation_features,
    pokemon_features,
)
from pokemon_battler.models.sequence_policy import (
    SEQUENCE_POLICY_SCHEMA,
    BattleSequencePolicy,
    has_sequence_policy,
    load_sequence_policy,
)
from pokemon_battler.showdown.live_state import (
    LiveBattleTracker,
    live_action_to_order,
)
from pokemon_battler.models.modeling import (
    has_interaction_head,
    indexed_logits_parameter,
    interaction_outputs,
    load_interaction_head,
    load_policy_model,
    load_training_metadata,
)
from pokemon_battler.models.residual_modeling import (
    has_residual_head,
    load_residual_head,
)
from pokemon_battler.models.structured_modeling import (
    has_structured_head,
    load_structured_head,
)
from pokemon_battler.models.team_preview import (
    TeamPreviewCollator,
    has_team_preview_head,
    live_preview_observation,
    load_team_preview_head,
)
from pokemon_battler.data.training_data import InteractionInferenceCollator
from pokemon_battler.models.trajectory_modeling import (
    has_trajectory_head,
    load_trajectory_head,
)
from pokemon_battler.data.trajectory_prepare import PREVIOUS_ACTION_SENTINEL
from pokemon_battler.training.trajectory_rewards import shaped_reward_from_event

_HTML_TAG = re.compile(r"<[^>]*>")
_RATING_UPDATE = re.compile(
    r"^(?P<username>.+?)'s rating:\s*(?P<before>\d+)\s*"
    r"(?:→|->)\s*(?P<after>\d+)\s*"
    r"\((?P<change>[+-]\d+)\s+for\s+"
    r"(?P<result>winning|losing|tying)\)\s*$"
)


def _showdown_id(value: str) -> str:
    return "".join(character for character in value.lower() if character.isalnum())


def parse_showdown_rating_update(
    raw_message: str,
    *,
    username: str,
) -> dict[str, Any] | None:
    """Parse this player's exact old-to-new ELO transition from a ladder result."""
    plain_text = _HTML_TAG.sub("", unescape(raw_message)).strip()
    match = _RATING_UPDATE.fullmatch(plain_text)
    if match is None or _showdown_id(match.group("username")) != _showdown_id(username):
        return None
    before = int(match.group("before"))
    after = int(match.group("after"))
    # Derive the delta from the two authoritative displayed ratings. This also
    # protects the summary if Showdown ever changes the explanatory text.
    return {
        "before": before,
        "after": after,
        "change": after - before,
        "result": match.group("result"),
    }


@dataclass(frozen=True)
class InteractionPrediction:
    action_id: int
    log_probabilities: dict[int, float]
    preferences: dict[int, float]
    action_values: dict[int, float]
    entropy: float
    value_probability: float
    latency_seconds: float
    hidden_state: torch.Tensor | None = None
    kv_cache: Any = None


class InteractionPolicyRuntime:
    """Load one frozen checkpoint and score unlabelled live decisions."""

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        model_name: str | None = None,
        max_length: int | None = None,
        prompt_format: str | None = None,
        dtype: str | None = None,
        load_in_4bit: bool | None = None,
        local_files_only: bool | None = None,
        attn_implementation: str | None = None,
        action_value_weight: float | None = None,
        structured_blend_weight: float | None = None,
        structured_only: bool = False,
        load_preview_head: bool = True,
    ) -> None:
        self.checkpoint = Path(checkpoint)
        self.structured_only = bool(structured_only)
        metadata = load_training_metadata(self.checkpoint)
        self.metadata = metadata
        self.sequence_model: BattleSequencePolicy | None = None
        self.is_sequence_policy = False
        self._sequence_autocast_dtype: torch.dtype | None = None
        if has_sequence_policy(self.checkpoint):
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.sequence_model = load_sequence_policy(self.checkpoint, self.device)
            self.sequence_model.eval()
            resolved_dtype = dtype or str(metadata.get("dtype", "auto"))
            if self.device.type == "cuda":
                if resolved_dtype == "float32":
                    self._sequence_autocast_dtype = None
                elif resolved_dtype == "float16":
                    self._sequence_autocast_dtype = torch.float16
                elif torch.cuda.is_bf16_supported():
                    self._sequence_autocast_dtype = torch.bfloat16
            self.model = None
            self.tokenizer = None
            self.head = None
            self.collator = None
            self.logits_parameter = None
            self.structured_head = None
            self.structured_blend_weight: float | None = None
            self.trajectory_head = None
            self.residual_head = None
            self.preview_head = None
            self.preview_collator = None
            self.structured_only = False
            self.is_sequence_policy = True
            self.model_name = SEQUENCE_POLICY_SCHEMA
            self.max_length = max_length or int(metadata.get("max_length", 4096))
            self.prompt_format = prompt_format or str(
                metadata.get("prompt_format", "mechanics-v2")
            )
            configured_action_value_weight = float(
                metadata.get("deployment_action_value_weight", 0.0) or 0.0
            )
            self.action_value_weight = (
                configured_action_value_weight
                if action_value_weight is None
                else float(action_value_weight)
            )
            return
        if self.structured_only:
            if not has_structured_head(self.checkpoint):
                raise FileNotFoundError(
                    "Structured-only checkpoint is missing "
                    f"structured_policy_head.safetensors: {self.checkpoint}"
                )
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model = None
            self.tokenizer = None
            self.head = None
            self.collator = None
            self.logits_parameter = None
            self.trajectory_head = None
            self.residual_head = None
            self.preview_head = None
            self.preview_collator = None
            self.model_name = "structured-only"
            self.max_length = max_length or int(metadata.get("max_length", 4096))
            self.prompt_format = prompt_format or str(
                metadata.get("prompt_format", "mechanics-v2")
            )
            self.structured_head = load_structured_head(self.checkpoint, self.device)
            self.structured_head.eval()
            self.structured_blend_weight: float | None = None
            configured_action_value_weight = float(
                metadata.get("deployment_action_value_weight", 0.0) or 0.0
            )
            self.action_value_weight = (
                configured_action_value_weight
                if action_value_weight is None
                else float(action_value_weight)
            )
            return
        if not has_interaction_head(self.checkpoint):
            raise FileNotFoundError(
                f"Interaction checkpoint is missing interaction_head.safetensors: "
                f"{self.checkpoint}"
            )
        self.model_name = model_name or str(metadata.get("model", "Qwen/Qwen2.5-0.5B"))
        self.max_length = max_length or int(metadata.get("max_length", 4096))
        self.prompt_format = prompt_format or str(
            metadata.get("prompt_format", "mechanics-v2")
        )
        resolved_dtype = dtype or str(metadata.get("dtype", "auto"))
        resolved_4bit = (
            bool(metadata.get("load_in_4bit", False))
            if load_in_4bit is None
            else load_in_4bit
        )
        resolved_local = (
            bool(metadata.get("local_files_only", False))
            if local_files_only is None
            else local_files_only
        )
        resolved_attention = attn_implementation or str(
            metadata.get("attn_implementation", "auto")
        )
        adapter_path = (
            str(self.checkpoint)
            if (self.checkpoint / "adapter_config.json").is_file()
            else None
        )
        self.model, self.tokenizer, self.device = load_policy_model(
            self.model_name,
            adapter_path=adapter_path,
            dtype=resolved_dtype,
            load_in_4bit=resolved_4bit,
            local_files_only=resolved_local,
            attn_implementation=resolved_attention,
        )
        self.model.eval()
        self.head = load_interaction_head(self.model, self.checkpoint, self.device)
        self.head.eval()
        self.structured_head = None
        if has_structured_head(self.checkpoint):
            self.structured_head = load_structured_head(self.checkpoint, self.device)
        configured_structured_weight = float(
            metadata.get("structured_policy_blend_weight", 0.0) or 0.0
        )
        self.structured_blend_weight = (
            configured_structured_weight
            if structured_blend_weight is None
            else float(structured_blend_weight)
        )
        if self.structured_blend_weight < 0:
            raise ValueError("structured_blend_weight cannot be negative")
        self.trajectory_head = None
        if has_trajectory_head(self.checkpoint):
            self.trajectory_head = load_trajectory_head(self.checkpoint, self.device)
            self.trajectory_head.eval()
        self.residual_head = None
        if has_residual_head(self.checkpoint):
            if self.trajectory_head is not None:
                raise ValueError(
                    "A checkpoint cannot deploy trajectory and residual heads together"
                )
            self.residual_head = load_residual_head(self.checkpoint, self.device)
            self.residual_head.eval()
        self.collator = InteractionInferenceCollator(
            self.tokenizer,
            max_length=self.max_length,
            truncation="error",
            prompt_format=self.prompt_format,
        )
        self.logits_parameter = indexed_logits_parameter(self.model)
        configured_action_value_weight = float(
            metadata.get("deployment_action_value_weight", 0.0) or 0.0
        )
        if (
            self.trajectory_head is not None or self.residual_head is not None
        ) and action_value_weight is None:
            # The auxiliary actor already defines the deployed distribution.
            # Do not inherit a Q-blend coefficient tuned for the old head.
            configured_action_value_weight = 0.0
        self.action_value_weight = (
            configured_action_value_weight
            if action_value_weight is None
            else float(action_value_weight)
        )
        self.preview_head = None
        self.preview_collator = None
        if load_preview_head and has_team_preview_head(self.checkpoint):
            self.preview_head = load_team_preview_head(
                int(self.model.config.hidden_size), self.checkpoint, self.device
            )
            self.preview_head.eval()
            self.preview_collator = TeamPreviewCollator(
                self.tokenizer, max_length=self.max_length
            )

    def _sequence_autocast(self):
        if self.device.type == "cuda" and self._sequence_autocast_dtype is not None:
            return torch.amp.autocast(
                device_type="cuda",
                dtype=self._sequence_autocast_dtype,
            )
        return nullcontext()

    def _sequence_preview_tensors(
        self, row: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        player_raw = sorted(
            row.get("player_roster") or [],
            key=lambda pokemon: int(pokemon.get("slot", 99)),
        )
        opponent_raw = sorted(
            row.get("opponent_roster") or [],
            key=lambda pokemon: int(pokemon.get("slot", 99)),
        )
        if not 1 <= len(player_raw) <= 6:
            raise ValueError(
                f"Team preview requires 1..6 player Pokémon; got {len(player_raw)}"
            )
        player_roster = [
            {**pokemon, "side": "player", "slot": index}
            for index, pokemon in enumerate(player_raw)
        ]
        opponent_roster = [
            {**pokemon, "side": "opponent", "slot": index}
            for index, pokemon in enumerate(opponent_raw[:6])
        ]
        state = dict(row.get("state") or {})
        state.setdefault("format", "gen9ou")
        state.setdefault("player_active_pokemon", player_roster[0])
        state.setdefault(
            "opponent_active_pokemon",
            opponent_roster[0] if opponent_roster else {},
        )
        preview_row = {
            **row,
            "state": state,
            "player_roster": player_roster,
            "opponent_roster": opponent_roster,
        }
        numeric, ids, mask = pokemon_features(preview_row)
        return (
            torch.tensor([numeric], dtype=torch.float32, device=self.device),
            torch.tensor([ids], dtype=torch.long, device=self.device),
            torch.tensor([mask], dtype=torch.bool, device=self.device),
        )

    def _sequence_turn_batch(
        self,
        row: dict[str, Any],
        *,
        previous_action: int,
        previous_reward: float,
    ) -> dict[str, torch.Tensor]:
        canonical = canonicalize_observation(row)
        legal_ids = [int(value) for value in canonical["legal_action_ids"]]
        if not legal_ids:
            raise ValueError("Live observation has no legal_action_ids")
        compact_row = (
            canonical
            if "action_id" in canonical
            else {**canonical, "action_id": legal_ids[0]}
        )
        compact = extract_compact_turn(compact_row, verify_invariance=False)
        return {
            "global_numeric": torch.as_tensor(
                compact["global_numeric"], dtype=torch.float32, device=self.device
            ).unsqueeze(0),
            "global_ids": torch.as_tensor(
                np.asarray(compact["global_ids"], dtype=np.int64),
                dtype=torch.long,
                device=self.device,
            ).unsqueeze(0),
            "pokemon_numeric": torch.as_tensor(
                compact["pokemon_numeric"], dtype=torch.float32, device=self.device
            ).unsqueeze(0),
            "pokemon_ids": torch.as_tensor(
                np.asarray(compact["pokemon_ids"], dtype=np.int64),
                dtype=torch.long,
                device=self.device,
            ).unsqueeze(0),
            "pokemon_mask": torch.as_tensor(
                compact["pokemon_mask"], dtype=torch.bool, device=self.device
            ).unsqueeze(0),
            "state_candidate_numeric": torch.as_tensor(
                compact["state_candidate_numeric"],
                dtype=torch.float32,
                device=self.device,
            ).unsqueeze(0),
            "state_candidate_ids": torch.as_tensor(
                np.asarray(compact["state_candidate_ids"], dtype=np.int64),
                dtype=torch.long,
                device=self.device,
            ).unsqueeze(0),
            "action_candidate_numeric": torch.as_tensor(
                compact["action_candidate_numeric"],
                dtype=torch.float32,
                device=self.device,
            ).unsqueeze(0),
            "action_candidate_ids": torch.as_tensor(
                np.asarray(compact["action_candidate_ids"], dtype=np.int64),
                dtype=torch.long,
                device=self.device,
            ).unsqueeze(0),
            "candidate_mask": torch.as_tensor(
                compact["candidate_mask"], dtype=torch.bool, device=self.device
            ).unsqueeze(0),
            "candidate_actor_slot": torch.as_tensor(
                np.asarray(compact["candidate_actor_slot"], dtype=np.int64),
                dtype=torch.long,
                device=self.device,
            ).unsqueeze(0),
            "history_numeric": torch.as_tensor(
                compact["history_numeric"], dtype=torch.float32, device=self.device
            ).unsqueeze(0),
            "history_ids": torch.as_tensor(
                np.asarray(compact["history_ids"], dtype=np.int64),
                dtype=torch.long,
                device=self.device,
            ).unsqueeze(0),
            "history_mask": torch.as_tensor(
                compact["history_mask"], dtype=torch.bool, device=self.device
            ).unsqueeze(0),
            "previous_actions": torch.tensor(
                [int(previous_action)], dtype=torch.long, device=self.device
            ),
            "previous_rewards": torch.tensor(
                [float(previous_reward)], dtype=torch.float32, device=self.device
            ),
            "sequence_mask": torch.ones((1,), dtype=torch.bool, device=self.device),
        }

    def predict_team_preview(self, row: dict[str, Any]) -> int:
        if self.sequence_model is not None:
            pokemon_numeric, pokemon_ids, pokemon_mask = self._sequence_preview_tensors(
                row
            )
            with torch.inference_mode(), self._sequence_autocast():
                logits = self.sequence_model.predict_team_preview(
                    pokemon_numeric, pokemon_ids, pokemon_mask
                )
            return int(logits[0].argmax().item())
        if self.preview_head is None or self.preview_collator is None:
            raise FileNotFoundError(
                f"Checkpoint has no learned team-preview head: {self.checkpoint}"
            )
        from pokemon_battler.models.modeling import _last_hidden_states

        batch = {
            key: value.to(self.device) for key, value in self.preview_collator([row]).items()
        }
        with torch.inference_mode():
            hidden = _last_hidden_states(
                self.model, batch, logits_parameter=self.logits_parameter
            )
            position = batch["attention_mask"].sum(1) - 1
            state_hidden = hidden[torch.arange(hidden.shape[0], device=self.device), position]
            logits = self.preview_head(state_hidden, batch)
        return int(logits[0].argmax().item())

    def _structured_batch(self, row: dict[str, Any]) -> dict[str, torch.Tensor]:
        canonical = canonicalize_observation(row)
        features = build_interaction_observation_features(canonical)
        return {
            "interaction_global_numeric": torch.tensor(
                [features["global_numeric"]], dtype=torch.float32, device=self.device
            ),
            "interaction_global_ids": torch.tensor(
                [features["global_ids"]], dtype=torch.long, device=self.device
            ),
            "interaction_pokemon_numeric": torch.tensor(
                [features["pokemon_numeric"]], dtype=torch.float32, device=self.device
            ),
            "interaction_pokemon_ids": torch.tensor(
                [features["pokemon_ids"]], dtype=torch.long, device=self.device
            ),
            "interaction_pokemon_mask": torch.tensor(
                [features["pokemon_mask"]], dtype=torch.bool, device=self.device
            ),
            "interaction_candidate_numeric": torch.tensor(
                [features["candidate_numeric"]], dtype=torch.float32, device=self.device
            ),
            "interaction_candidate_ids": torch.tensor(
                [features["candidate_ids"]], dtype=torch.long, device=self.device
            ),
            "legal_action_mask": torch.tensor(
                [features["candidate_mask"]], dtype=torch.bool, device=self.device
            ),
            "interaction_candidate_actor_slot": torch.tensor(
                [features["candidate_actor_slot"]], dtype=torch.long, device=self.device
            ),
            "interaction_history_numeric": torch.tensor(
                [features["history_numeric"]], dtype=torch.float32, device=self.device
            ),
            "interaction_history_ids": torch.tensor(
                [features["history_ids"]], dtype=torch.long, device=self.device
            ),
            "interaction_history_mask": torch.tensor(
                [features["history_mask"]], dtype=torch.bool, device=self.device
            ),
        }

    def predict(
        self,
        row: dict[str, Any],
        *,
        sample: bool = False,
        temperature: float = 1.0,
        hidden_state: torch.Tensor | None = None,
        kv_cache: Any = None,
        previous_action: int = PREVIOUS_ACTION_SENTINEL,
        previous_reward: float = 0.0,
    ) -> InteractionPrediction:
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        started = perf_counter()
        next_hidden: torch.Tensor | None = None
        next_kv_cache: Any = None
        if self.sequence_model is not None:
            turn_batch = self._sequence_turn_batch(
                row,
                previous_action=previous_action,
                previous_reward=previous_reward,
            )
            with torch.inference_mode(), self._sequence_autocast():
                seq_outputs = self.sequence_model.step(turn_batch, kv_cache=kv_cache)
            action_log_probs = seq_outputs["action_log_probs"][0].float().cpu()
            raw_action_values = (
                torch.minimum(seq_outputs["q1_values"], seq_outputs["q2_values"])[0]
                .mean(dim=-1)
                .float()
                .cpu()
            )
            raw_value = seq_outputs["v_values"][0, -1].float().cpu()
            next_kv_cache = [
                (key.detach(), value.detach())
                for key, value in seq_outputs["kv_cache"]
            ]
        else:
            if self.structured_only:
                assert self.structured_head is not None
                batch = self._structured_batch(row)
                with torch.inference_mode():
                    structured_hidden = torch.zeros(
                        (1, self.structured_head.qwen_hidden_size),
                        dtype=torch.float32,
                        device=self.device,
                    )
                    outputs = self.structured_head(structured_hidden, batch)
            else:
                assert self.collator is not None
                assert self.model is not None
                assert self.head is not None
                batch = {
                    key: value.to(self.device)
                    for key, value in self.collator([row]).items()
                }
                with torch.inference_mode():
                    outputs = interaction_outputs(
                        self.model,
                        self.head,
                        batch,
                        logits_parameter=self.logits_parameter,
                    )
                    if self.structured_head is not None and self.structured_blend_weight:
                        structured_hidden = torch.zeros(
                            (1, self.structured_head.qwen_hidden_size),
                            dtype=torch.float32,
                            device=self.device,
                        )
                        structured_outputs = self.structured_head(
                            structured_hidden, batch
                        )
                        legal_mask = batch["legal_action_mask"]
                        combined_logits = outputs["action_log_probs"].float() + (
                            self.structured_blend_weight
                            * structured_outputs["action_log_probs"].float()
                        )
                        combined_logits = combined_logits.masked_fill(
                            ~legal_mask, float("-inf")
                        )
                        outputs["action_log_probs"] = torch.log_softmax(
                            combined_logits, dim=-1
                        )
            if self.trajectory_head is not None:
                with torch.inference_mode():
                    trajectory_outputs = self.trajectory_head.step(
                        outputs["global_embedding"],
                        outputs["candidate_embeddings"],
                        batch["legal_action_mask"],
                        torch.tensor([previous_action], device=self.device),
                        torch.tensor([previous_reward], device=self.device),
                        hidden_state=hidden_state,
                    )
                action_log_probs = (
                    trajectory_outputs["action_log_probs"][0, 0].float().cpu()
                )
                raw_action_values = (
                    torch.minimum(trajectory_outputs["q1"], trajectory_outputs["q2"])[
                        0, 0
                    ]
                    .float()
                    .cpu()
                )
                raw_value = trajectory_outputs["values"][0, 0].float().cpu()
                returned_hidden = trajectory_outputs["hidden_state"]
                if isinstance(returned_hidden, torch.Tensor):
                    next_hidden = returned_hidden.detach()
            elif self.residual_head is not None:
                with torch.inference_mode():
                    residual_outputs = self.residual_head(
                        outputs["global_embedding"],
                        outputs["candidate_embeddings"],
                        batch["legal_action_mask"],
                        outputs["action_log_probs"],
                    )
                action_log_probs = residual_outputs["action_log_probs"][0].float().cpu()
                raw_action_values = outputs["action_value_logits"][0].float().cpu()
                raw_value = outputs["value_logits"][0].float().cpu()
            else:
                action_log_probs = outputs["action_log_probs"][0].float().cpu()
                raw_action_values = outputs["action_value_logits"][0].float().cpu()
                raw_value = outputs["value_logits"][0].float().cpu()
        legal = [int(value) for value in row["legal_action_ids"]]
        uses_signed_values = (
            self.trajectory_head is not None or self.sequence_model is not None
        )
        if uses_signed_values:
            action_values = {
                action_id: float(((raw_action_values[action_id] + 1.0) / 2.0).clamp(0, 1))
                for action_id in legal
            }
        else:
            action_values = {
                action_id: float(torch.sigmoid(raw_action_values[action_id]).item())
                for action_id in legal
            }
        log_probabilities = {
            action_id: float(action_log_probs[action_id].item()) for action_id in legal
        }
        if not all(math.isfinite(value) for value in log_probabilities.values()):
            raise ValueError("Interaction policy returned a non-finite legal-action score")
        sampling_log_probabilities = {
            action_id: (
                log_probability
                + self.action_value_weight * float(raw_action_values[action_id].item())
            )
            / temperature
            for action_id, log_probability in log_probabilities.items()
        }
        maximum = max(sampling_log_probabilities.values())
        preferences = {
            action_id: math.exp(log_probability - maximum)
            for action_id, log_probability in sampling_log_probabilities.items()
        }
        total = sum(preferences.values())
        if not math.isfinite(total) or total <= 0:
            raise ValueError("Interaction policy returned an invalid preference distribution")
        preferences = {
            action_id: probability / total
            for action_id, probability in preferences.items()
        }
        # PPO must retain the probability distribution that actually sampled
        # the action, including any rollout temperature.
        log_probabilities = {
            action_id: math.log(probability)
            for action_id, probability in preferences.items()
        }
        if sample:
            legal_ids = list(preferences)
            sampled_index = int(
                torch.multinomial(
                    torch.tensor(
                        [preferences[action_id] for action_id in legal_ids],
                        dtype=torch.float32,
                    ),
                    1,
                ).item()
            )
            action_id = legal_ids[sampled_index]
        else:
            action_id = max(preferences, key=preferences.get)
        entropy = -sum(
            probability * math.log(probability)
            for probability in preferences.values()
            if probability > 0
        )
        value_probability = (
            float(((raw_value + 1.0) / 2.0).clamp(0, 1).item())
            if uses_signed_values
            else float(torch.sigmoid(raw_value).item())
        )
        return InteractionPrediction(
            action_id=action_id,
            log_probabilities=log_probabilities,
            preferences=preferences,
            action_values=action_values,
            entropy=entropy,
            value_probability=value_probability,
            latency_seconds=perf_counter() - started,
            hidden_state=next_hidden,
            kv_cache=next_kv_cache,
        )


class DecisionTraceWriter:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, record: dict[str, Any]) -> None:
        payload = json.dumps(record, separators=(",", ":"), sort_keys=True)
        with self._lock, self.path.open("a", encoding="utf-8") as stream:
            stream.write(payload)
            stream.write("\n")


def deterministic_teampreview(battle: AbstractBattle) -> str:
    """Keep the submitted team order and lead with slot one for reproducible tests."""
    members = list(range(1, len(battle.team) + 1))
    for pokemon in battle.team.values():
        pokemon._selected_in_teampreview = True
    return "/team " + "".join(str(member) for member in members)


class DeterministicPreviewMixin:
    def teampreview(self, battle: AbstractBattle) -> str:
        return deterministic_teampreview(battle)


class InteractionPlayer(Player):
    def __init__(
        self,
        runtime: InteractionPolicyRuntime,
        *,
        trace_writer: DecisionTraceWriter | None = None,
        fail_fast: bool = False,
        sample_actions: bool = False,
        sampling_temperature: float = 1.0,
        team_preview_policy: str = "learned",
        decision_callback: Callable[[dict[str, Any]], None] | None = None,
        **player_kwargs: Any,
    ) -> None:
        self.runtime = runtime
        self.trace_writer = trace_writer
        self.fail_fast = fail_fast
        self.sample_actions = sample_actions
        self.sampling_temperature = sampling_temperature
        if team_preview_policy not in {"learned", "first", "random"}:
            raise ValueError("team_preview_policy must be 'learned', 'first', or 'random'")
        self.team_preview_policy = team_preview_policy
        self.decision_callback = decision_callback
        self.trackers: dict[str, LiveBattleTracker] = {}
        self.rating_updates: dict[str, dict[str, Any]] = {}
        self.decision_count = 0
        self.fallback_count = 0
        self.inference_latencies: list[float] = []
        self.temporal_hidden: dict[str, torch.Tensor | None] = {}
        self.sequence_kv_cache: dict[str, Any] = {}
        self.temporal_previous_action: dict[str, int] = {}
        self.temporal_last_turn: dict[str, int] = {}
        self.temporal_last_prediction: dict[str, InteractionPrediction] = {}
        self.last_activity_at: float = perf_counter()
        self._missing_preview_warning_emitted = False
        super().__init__(**player_kwargs)

    def teampreview(self, battle: AbstractBattle) -> str:
        self.last_activity_at = perf_counter()
        if self.team_preview_policy == "random":
            return self.random_teampreview(battle)
        if self.team_preview_policy == "learned":
            if (
                self.runtime.preview_head is None
                and getattr(self.runtime, "sequence_model", None) is None
            ):
                if not self._missing_preview_warning_emitted:
                    self.logger.warning(
                        "Checkpoint has no team-preview head; using submitted slot one"
                    )
                    self._missing_preview_warning_emitted = True
                return deterministic_teampreview(battle)
            row = live_preview_observation(battle)
            lead = self.runtime.predict_team_preview(row)
            members = list(range(1, len(row["player_roster"]) + 1))
            lead_slot = members.pop(lead)
            for pokemon in battle.team.values():
                pokemon._selected_in_teampreview = True
            return "/team " + "".join(str(member) for member in [lead_slot, *members])
        return deterministic_teampreview(battle)

    def _capture_rating_updates(self, split_messages: list[list[str]]) -> None:
        if not split_messages or not split_messages[0]:
            return
        battle_id = split_messages[0][0].removeprefix(">")
        for split_message in split_messages[1:]:
            if len(split_message) < 3 or split_message[1] != "raw":
                continue
            update = parse_showdown_rating_update(
                "|".join(split_message[2:]),
                username=self.username,
            )
            if update is not None:
                self.rating_updates[battle_id] = update

    def _filter_battle_room_renames(
        self, split_messages: list[list[str]]
    ) -> list[list[str]]:
        """Handle Showdown room renames that poke-env 0.15 cannot parse."""
        if not split_messages or not split_messages[0]:
            return split_messages

        old_battle_id = split_messages[0][0].removeprefix(">")
        battle = self._battles.get(old_battle_id)
        forwarded = [split_messages[0]]
        for split_message in split_messages[1:]:
            is_room_rename = (
                len(split_message) >= 3
                and split_message[1] == "noinit"
                and split_message[2] == "rename"
            )
            if not is_room_rename:
                forwarded.append(split_message)
                continue

            # Public Showdown can replace a battle room with an opaque room id,
            # usually as the room is expiring. AbstractBattle.parse_message has
            # no handler for this client-only event. Keep an alias so any later
            # messages using the replacement id still resolve to the same battle,
            # then omit the unsupported row before delegating to poke-env.
            if battle is not None and len(split_message) >= 4:
                new_battle_id = split_message[3].removeprefix(">")
                if new_battle_id:
                    self._battles.setdefault(new_battle_id, battle)

        return forwarded

    async def _handle_battle_message(self, split_messages: list[list[str]]) -> None:
        self.last_activity_at = perf_counter()
        # poke-env marks the game complete as soon as it reads |win|/|tie|, but
        # Showdown's exact old -> new rating line follows later in the same
        # message. Capture the whole message first so closing a finished batch
        # cannot race and lose the final game's ELO update.
        self._capture_rating_updates(split_messages)
        await super()._handle_battle_message(
            self._filter_battle_room_renames(split_messages)
        )

    def _write_decision(
        self,
        *,
        battle: AbstractBattle,
        row: dict[str, Any] | None,
        prediction: InteractionPrediction | None,
        order: BattleOrder,
        fallback_reason: str | None,
    ) -> None:
        if self.trace_writer is None:
            return
        record: dict[str, Any] = {
            "event": "decision",
            "battle_id": battle.battle_tag,
            "showdown_turn": int(getattr(battle, "turn", 0) or 0),
            "request_id": (getattr(battle, "last_request", None) or {}).get("rqid"),
            "order": str(order),
            "fallback_reason": fallback_reason,
        }
        if row is not None:
            record["observation"] = row
        if prediction is not None:
            record["prediction"] = {
                "action_id": prediction.action_id,
                "action_label": action_label(prediction.action_id),
                "action": describe_action(row["state"], prediction.action_id),
                "log_probabilities": {
                    action_label(key): value
                    for key, value in prediction.log_probabilities.items()
                },
                "preferences": {
                    action_label(key): value
                    for key, value in prediction.preferences.items()
                },
                "action_values": {
                    action_label(key): value
                    for key, value in prediction.action_values.items()
                },
                "entropy": prediction.entropy,
                "value_probability": prediction.value_probability,
                "latency_seconds": prediction.latency_seconds,
            }
        self.trace_writer.write(record)

    def choose_move(self, battle: AbstractBattle) -> BattleOrder:
        self.last_activity_at = perf_counter()
        tracker = self.trackers.setdefault(
            battle.battle_tag,
            LiveBattleTracker(battle_id=battle.battle_tag),
        )
        row: dict[str, Any] | None = None
        prediction: InteractionPrediction | None = None
        fallback_reason: str | None = None
        is_sequence = getattr(self.runtime, "sequence_model", None) is not None
        is_temporal = (
            getattr(self.runtime, "trajectory_head", None) is not None or is_sequence
        )
        try:
            row = tracker.observe(battle)
            turn_index = int(row["turn_index"])
            new_temporal_turn = not (
                is_temporal
                and self.temporal_last_turn.get(battle.battle_tag) == turn_index
            )
            if not new_temporal_turn:
                # Showdown can resend an identical request. Reuse both the sampled
                # action and post-turn memory state instead of advancing memory twice.
                prediction = self.temporal_last_prediction[battle.battle_tag]
            else:
                history = row.get("history_events") or []
                previous_reward = (
                    shaped_reward_from_event(history[-1]) if history else 0.0
                )
                predict_kwargs: dict[str, Any] = {
                    "sample": self.sample_actions,
                    "temperature": self.sampling_temperature,
                    "hidden_state": self.temporal_hidden.get(battle.battle_tag),
                    "previous_action": self.temporal_previous_action.get(
                        battle.battle_tag, PREVIOUS_ACTION_SENTINEL
                    ),
                    "previous_reward": previous_reward,
                }
                if is_sequence:
                    predict_kwargs["kv_cache"] = self.sequence_kv_cache.get(
                        battle.battle_tag
                    )
                prediction = self.runtime.predict(row, **predict_kwargs)
            order = live_action_to_order(battle, prediction.action_id)
            if order is None:
                raise ValueError(
                    f"Predicted {action_label(prediction.action_id)} could not be mapped "
                    "back to the current Showdown request"
                )
            if is_temporal and new_temporal_turn:
                # Commit temporal state only after the action has mapped to a
                # valid Showdown order. A fallback must not enter model memory.
                if is_sequence:
                    self.sequence_kv_cache[battle.battle_tag] = prediction.kv_cache
                else:
                    self.temporal_hidden[battle.battle_tag] = prediction.hidden_state
                self.temporal_previous_action[battle.battle_tag] = prediction.action_id
                self.temporal_last_turn[battle.battle_tag] = turn_index
                self.temporal_last_prediction[battle.battle_tag] = prediction
            self.inference_latencies.append(prediction.latency_seconds)
            if self.decision_callback is not None:
                self.decision_callback(
                    {
                        "event": "decision",
                        "battle_id": battle.battle_tag,
                        "observation": row,
                        "action_id": prediction.action_id,
                        "old_log_probability": prediction.log_probabilities[
                            prediction.action_id
                        ],
                        "value_probability": prediction.value_probability,
                    }
                )
        except Exception as exc:
            if self.fail_fast:
                raise
            fallback_reason = f"{type(exc).__name__}: {exc}"
            self.logger.exception("Live policy fallback in %s", battle.battle_tag)
            order = self.choose_random_move(battle)
            self.fallback_count += 1
        self.decision_count += 1
        self._write_decision(
            battle=battle,
            row=row,
            prediction=prediction,
            order=order,
            fallback_reason=fallback_reason,
        )
        return order

    def _battle_finished_callback(self, battle: AbstractBattle) -> None:
        self.last_activity_at = perf_counter()
        rating_update = getattr(self, "rating_updates", {}).get(battle.battle_tag)
        if self.decision_callback is not None:
            self.decision_callback(
                {
                    "event": "battle_finished",
                    "battle_id": battle.battle_tag,
                    "won": battle.won is True,
                    "lost": battle.lost is True,
                    "opponent": battle.opponent_username,
                    "turns": battle.turn,
                    "rating": battle.rating,
                    "opponent_rating": battle.opponent_rating,
                    "rating_update": rating_update,
                }
            )
        if self.trace_writer is not None:
            self.trace_writer.write(
                {
                    "event": "battle_finished",
                    "battle_id": battle.battle_tag,
                    "won": battle.won,
                    "lost": battle.lost,
                    "opponent": battle.opponent_username,
                    "turns": battle.turn,
                    "rating": battle.rating,
                    "opponent_rating": battle.opponent_rating,
                    "rating_update": rating_update,
                }
            )
        for name in (
            "trackers",
            "temporal_hidden",
            "sequence_kv_cache",
            "temporal_previous_action",
            "temporal_last_turn",
            "temporal_last_prediction",
        ):
            getattr(self, name, {}).pop(battle.battle_tag, None)
