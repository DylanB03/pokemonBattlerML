from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from pokemon_battler.core.actions import ACTION_COUNT
from pokemon_battler.data.compact_cache import (
    OPPONENT_FINAL_ID_FIELDS,
    CompactSequenceDataset,
    MultiSourceCompactSequenceDataset,
    ShardGroupedSequenceSampler,
    collate_compact_sequence_windows,
)
from pokemon_battler.models.interaction_features import (
    GLOBAL_NUMERIC_NAMES,
    POKEMON_ID_FIELDS,
    POKEMON_NUMERIC_NAMES,
)
from pokemon_battler.models.interaction_modeling import ACTION_FAMILY_BY_ID
from pokemon_battler.models.sequence_policy import (
    BELIEF_ITEM_BUCKETS,
    DEFAULT_GAMMAS,
    DEFAULT_VALUE_BINS,
    DEFAULT_VALUE_MAX,
    DEFAULT_VALUE_MIN,
    BattleSequenceConfig,
    BattleSequencePolicy,
    belief_item_bucket,
    load_sequence_policy,
    save_sequence_policy,
    two_hot_encode,
)
from pokemon_battler.training.train import set_seed

SEQUENCE_TRAIN_REPORT_SCHEMA = "sequence-offline-rl-training-v1"
SEQUENCE_TRAINER_STATE_SCHEMA = "sequence-trainer-state-v1"
TRAINER_STATE_FILENAME = "trainer_state.pt"
REPORT_FILENAME = "sequence_training_report.json"
METRICS_JSONL_FILENAME = "metrics.jsonl"

_SIDE_SLOTS = 6

# Programmatically resolve feature column indices so column order is never hardcoded.
_FORCED_SWITCH_IDX = GLOBAL_NUMERIC_NAMES.index("forced_switch")
_ACTIVE_IDX = POKEMON_NUMERIC_NAMES.index("active")

_POKEMON_ID_NAMES = tuple(name for name, _ in POKEMON_ID_FIELDS)
_OPP_ITEM_IDX = _POKEMON_ID_NAMES.index("item")
_OPP_ABILITY_IDX = _POKEMON_ID_NAMES.index("ability")
_OPP_TERA_IDX = _POKEMON_ID_NAMES.index("tera_type")
_OPP_MOVE_START_IDX = _POKEMON_ID_NAMES.index("move_1")
_OPP_MOVE_END_IDX = _POKEMON_ID_NAMES.index("move_4") + 1
assert _OPP_MOVE_END_IDX - _OPP_MOVE_START_IDX == 4

_FINAL_ID_NAMES = tuple(name for name, _ in OPPONENT_FINAL_ID_FIELDS)
_FINAL_ITEM_IDX = _FINAL_ID_NAMES.index("item")
_FINAL_ABILITY_IDX = _FINAL_ID_NAMES.index("ability")
_FINAL_TERA_IDX = _FINAL_ID_NAMES.index("tera_type")
_FINAL_MOVE_START_IDX = _FINAL_ID_NAMES.index("move_1")
_FINAL_MOVE_END_IDX = _FINAL_ID_NAMES.index("move_4") + 1
assert _FINAL_MOVE_END_IDX - _FINAL_MOVE_START_IDX == 4


@dataclass(frozen=True)
class SourceSpec:
    """Compact dataset source path and per-source actor gradient weight."""

    path: Path
    actor_weight: float = 1.0
    name: str = ""

    def __post_init__(self) -> None:
        if self.actor_weight < 0.0:
            raise ValueError(
                f"Source actor_weight must be non-negative; got {self.actor_weight}"
            )


def parse_source_spec(spec: str) -> SourceSpec:
    """Parse ``PATH`` or ``PATH:ACTOR_WEIGHT`` into a ``SourceSpec``."""
    raw = spec.strip()
    if not raw:
        raise ValueError("Empty source specification")
    candidate = Path(raw)
    if ":" in raw and not candidate.exists():
        left, right = raw.rsplit(":", 1)
        if left:
            try:
                weight = float(right)
            except ValueError:
                pass
            else:
                if not math.isfinite(weight) or weight < 0.0:
                    raise ValueError(
                        f"Invalid actor weight in source spec {spec!r}: {weight}"
                    )
                path = Path(left)
                return SourceSpec(path=path, actor_weight=weight, name=path.name or left)
    return SourceSpec(path=candidate, actor_weight=1.0, name=candidate.name or raw)


@dataclass
class SequenceLossConfig:
    """Hyperparameters for ``sequence_offline_rl_loss``."""

    td_lambda: float = 0.8
    expectile: float = 0.7
    advantage_temperature: float = 0.5
    filter_mode: str = "sigmoid"
    maximum_advantage_weight: float = 20.0
    bc_weight: float = 0.2
    q_policy_weight: float = 0.05
    family_aux_weight: float = 0.1
    family_class_weights: tuple[float, float, float] = (1.0, 1.5, 2.5)
    q_loss_weight: float = 1.0
    v_loss_weight: float = 1.0
    belief_loss_weight: float = 0.25
    preview_loss_weight: float = 0.2
    preview_win_weight: float = 1.25
    preview_loss_outcome_weight: float = 0.5

    def __post_init__(self) -> None:
        self.family_class_weights = tuple(float(w) for w in self.family_class_weights)  # type: ignore[assignment]
        if not 0.0 <= self.td_lambda <= 1.0:
            raise ValueError(f"td_lambda must be in [0, 1]; got {self.td_lambda}")
        if not 0.0 < self.expectile < 1.0:
            raise ValueError(f"expectile must be in (0, 1); got {self.expectile}")
        if self.advantage_temperature <= 0.0:
            raise ValueError(
                f"advantage_temperature must be positive; got {self.advantage_temperature}"
            )
        if self.filter_mode not in {"sigmoid", "binary", "exp"}:
            raise ValueError(
                f"filter_mode must be 'sigmoid', 'binary', or 'exp'; got {self.filter_mode!r}"
            )
        if self.maximum_advantage_weight <= 0.0:
            raise ValueError("maximum_advantage_weight must be positive")
        if len(self.family_class_weights) != 3 or any(
            w <= 0.0 for w in self.family_class_weights
        ):
            raise ValueError(
                f"family_class_weights must contain 3 positive floats; got {self.family_class_weights}"
            )
        for field_name in (
            "bc_weight",
            "q_policy_weight",
            "family_aux_weight",
            "q_loss_weight",
            "v_loss_weight",
            "belief_loss_weight",
            "preview_loss_weight",
            "preview_win_weight",
            "preview_loss_outcome_weight",
        ):
            if float(getattr(self, field_name)) < 0.0:
                raise ValueError(f"{field_name} must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["family_class_weights"] = list(self.family_class_weights)
        return payload


def compute_td_lambda_returns(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    has_next: torch.Tensor,
    transition_steps: torch.Tensor,
    target_v: torch.Tensor,
    gammas: Sequence[float],
    *,
    td_lambda: float = 0.8,
    sequence_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute multi-gamma TD(lambda) return targets ``[B, T, G]`` and valid TD mask ``[B, T]``.

    At each turn ``t``:
    - If ``dones[t]`` is True: ``G_t = r_t``.
    - Else if ``t + 1`` exists inside the window (``has_next[t]`` and ``sequence_mask[t + 1]``):
      ``G_t = r_t + (gamma ** transition_steps[t]) * ((1 - lam) * target_v[t + 1] + lam * G_{t + 1})``.
    - Otherwise (last step of a truncated/lookahead window, or padded turn):
      excluded from TD mask, and ``G_t`` is initialized to ``target_v[t]`` so step ``t - 1``
      bootstraps cleanly from ``target_v[t]``.
    """
    if target_v.ndim != 3:
        raise ValueError(f"target_v must have shape [B, T, G]; got {tuple(target_v.shape)}")
    batch_size, seq_len, num_gammas = target_v.shape
    if len(gammas) != num_gammas:
        raise ValueError(
            f"gammas length ({len(gammas)}) does not match target_v dim -1 ({num_gammas})"
        )
    if not 0.0 <= td_lambda <= 1.0:
        raise ValueError(f"td_lambda must be in [0, 1]; got {td_lambda}")

    device = target_v.device
    dones_b = dones.bool()
    has_next_b = has_next.bool()
    if sequence_mask is not None:
        seq_b = sequence_mask.bool()
        next_seq_valid = torch.cat(
            (seq_b[:, 1:], torch.zeros((batch_size, 1), dtype=torch.bool, device=device)),
            dim=1,
        )
        dones_valid = seq_b & dones_b
        has_next_valid = seq_b & has_next_b & next_seq_valid
    else:
        next_in_bounds = torch.ones((batch_size, seq_len), dtype=torch.bool, device=device)
        next_in_bounds[:, -1] = False
        dones_valid = dones_b
        has_next_valid = has_next_b & next_in_bounds

    gamma_vec = torch.tensor(
        [float(g) for g in gammas], device=device, dtype=torch.float32
    ).view(1, 1, num_gammas)
    steps = transition_steps.float().clamp_min(0.0).unsqueeze(-1)
    discounts = torch.pow(gamma_vec, steps)
    rewards_g = rewards.float().unsqueeze(-1).expand(batch_size, seq_len, num_gammas)
    target_v_f = target_v.float().detach()

    returns = torch.empty((batch_size, seq_len, num_gammas), device=device, dtype=torch.float32)
    next_g = torch.zeros((batch_size, num_gammas), device=device, dtype=torch.float32)

    for t in range(seq_len - 1, -1, -1):
        done_t = dones_valid[:, t].unsqueeze(-1)
        has_next_t = has_next_valid[:, t].unsqueeze(-1)
        if t == seq_len - 1:
            g_t = torch.where(done_t, rewards_g[:, t], target_v_f[:, t])
        else:
            next_v = target_v_f[:, t + 1]
            cont = rewards_g[:, t] + discounts[:, t] * (
                (1.0 - td_lambda) * next_v + td_lambda * next_g
            )
            g_t = torch.where(
                done_t,
                rewards_g[:, t],
                torch.where(has_next_t, cont, target_v_f[:, t]),
            )
        returns[:, t, :] = g_t
        next_g = g_t

    has_td_target = dones_valid | has_next_valid
    return returns, has_td_target


def compute_masked_belief_loss(
    outputs: Mapping[str, torch.Tensor],
    batch: Mapping[str, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute strictly masked auxiliary hidden-set belief loss on UNREVEALED opponent fields.

    Already-revealed opponent fields at turn ``t`` receive zero supervision and zero credit.
    Returns ``(belief_loss, metrics)``.
    """
    loss_mask = batch["loss_mask"].bool()
    opp_present = batch["pokemon_mask"][:, :, _SIDE_SLOTS : 2 * _SIDE_SLOTS].bool()
    slot_valid = loss_mask.unsqueeze(-1) & opp_present  # [B, T, 6]

    opp_ids = batch["pokemon_ids"][:, :, _SIDE_SLOTS : 2 * _SIDE_SLOTS, :].long()  # [B, T, 6, 11]
    batch_size, seq_len = loss_mask.shape
    final_ids = (
        batch["opponent_final_ids"]
        .long()
        .unsqueeze(1)
        .expand(batch_size, seq_len, _SIDE_SLOTS, -1)
    )  # [B, T, 6, 8]

    item_logits = outputs["belief_item_logits"].float()
    ability_logits = outputs["belief_ability_logits"].float()
    tera_logits = outputs["belief_tera_logits"].float()
    move_logits = outputs["belief_move_logits"].float()
    device = item_logits.device
    zero_f = torch.zeros((), device=device, dtype=torch.float32)
    zero_i = torch.zeros((), device=device, dtype=torch.long)

    # 1. Item (bucketed, preserving 0 for unknown).
    curr_item = opp_ids[..., _OPP_ITEM_IDX]
    final_item = final_ids[..., _FINAL_ITEM_IDX]
    item_mask = slot_valid & (curr_item == 0) & (final_item > 0)
    if bool(item_mask.any()):
        item_targets = belief_item_bucket(
            final_item[item_mask], num_buckets=item_logits.shape[-1]
        )
        sel_item_logits = item_logits[item_mask]
        item_loss = F.cross_entropy(sel_item_logits, item_targets)
        item_preds = sel_item_logits[:, 1:].argmax(dim=-1) + 1
        item_correct = (item_preds == item_targets).sum()
        item_count = torch.tensor(item_targets.numel(), device=device, dtype=torch.long)
    else:
        item_loss = zero_f
        item_correct = zero_i
        item_count = zero_i

    # 2. Ability.
    curr_ability = opp_ids[..., _OPP_ABILITY_IDX]
    final_ability = final_ids[..., _FINAL_ABILITY_IDX]
    ability_mask = slot_valid & (curr_ability == 0) & (final_ability > 0)
    if bool(ability_mask.any()):
        ability_targets = final_ability[ability_mask]
        sel_ability_logits = ability_logits[ability_mask]
        ability_loss = F.cross_entropy(sel_ability_logits, ability_targets)
        ability_preds = sel_ability_logits[:, 1:].argmax(dim=-1) + 1
        ability_correct = (ability_preds == ability_targets).sum()
        ability_count = torch.tensor(ability_targets.numel(), device=device, dtype=torch.long)
    else:
        ability_loss = zero_f
        ability_correct = zero_i
        ability_count = zero_i

    # 3. Tera type.
    curr_tera = opp_ids[..., _OPP_TERA_IDX]
    final_tera = final_ids[..., _FINAL_TERA_IDX]
    tera_mask = slot_valid & (curr_tera == 0) & (final_tera > 0)
    if bool(tera_mask.any()):
        tera_targets = final_tera[tera_mask]
        sel_tera_logits = tera_logits[tera_mask]
        tera_loss = F.cross_entropy(sel_tera_logits, tera_targets)
        tera_preds = sel_tera_logits[:, 1:].argmax(dim=-1) + 1
        tera_correct = (tera_preds == tera_targets).sum()
        tera_count = torch.tensor(tera_targets.numel(), device=device, dtype=torch.long)
    else:
        tera_loss = zero_f
        tera_correct = zero_i
        tera_count = zero_i

    # 4. Unrevealed moves: masked log-softmax NLL over the set of unrevealed final moves.
    curr_moves = opp_ids[..., _OPP_MOVE_START_IDX:_OPP_MOVE_END_IDX]  # [B, T, 6, 4]
    final_moves = final_ids[..., _FINAL_MOVE_START_IDX:_FINAL_MOVE_END_IDX]  # [B, T, 6, 4]
    already_revealed = (final_moves.unsqueeze(-1) == curr_moves.unsqueeze(-2)).any(dim=-1)
    unrevealed_mask = (final_moves > 0) & (~already_revealed) & slot_valid.unsqueeze(-1)
    unrev_count_per_slot = unrevealed_mask.sum(dim=-1)  # [B, T, 6]
    move_slot_mask = unrev_count_per_slot > 0  # [B, T, 6]

    if bool(move_slot_mask.any()):
        vocab_move = move_logits.shape[-1]
        sel_move_logits = move_logits[move_slot_mask]  # [N, V_move]
        sel_final_moves = final_moves[move_slot_mask].clamp(0, vocab_move - 1)  # [N, 4]
        sel_unrev_mask = unrevealed_mask[move_slot_mask]  # [N, 4]
        sel_unrev_count = unrev_count_per_slot[move_slot_mask].float().clamp_min(1.0)  # [N]

        move_log_probs = F.log_softmax(sel_move_logits, dim=-1)
        gathered_lp = move_log_probs.gather(-1, sel_final_moves)  # [N, 4]
        per_slot_nll = -(gathered_lp * sel_unrev_mask.float()).sum(dim=-1) / sel_unrev_count
        move_loss = per_slot_nll.mean()

        top_k = min(4, vocab_move - 1)
        top4 = sel_move_logits[:, 1:].topk(k=top_k, dim=-1).indices + 1  # [N, top_k]
        hits = (
            ((sel_final_moves.unsqueeze(-1) == top4.unsqueeze(-2)).any(dim=-1) & sel_unrev_mask)
            .float()
            .sum(dim=-1)
        )
        move_recall_sum = (hits / sel_unrev_count).sum()
        move_slot_count = torch.tensor(sel_move_logits.shape[0], device=device, dtype=torch.long)
    else:
        move_loss = zero_f
        move_recall_sum = zero_f
        move_slot_count = zero_i

    belief_loss = 0.25 * (item_loss + ability_loss + tera_loss + move_loss)
    metrics = {
        "belief_loss": belief_loss.detach(),
        "belief_item_loss": item_loss.detach(),
        "belief_ability_loss": ability_loss.detach(),
        "belief_tera_loss": tera_loss.detach(),
        "belief_move_loss": move_loss.detach(),
        "belief_item_correct": item_correct.detach(),
        "belief_item_count": item_count.detach(),
        "belief_ability_correct": ability_correct.detach(),
        "belief_ability_count": ability_count.detach(),
        "belief_tera_correct": tera_correct.detach(),
        "belief_tera_count": tera_count.detach(),
        "belief_move_recall_sum": move_recall_sum.detach(),
        "belief_move_slot_count": move_slot_count.detach(),
    }
    return belief_loss, metrics


def extract_team_preview_targets(
    batch: Mapping[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Identify valid Turn-0 trajectory-start rows and their active player lead slot ``[0..5]``."""
    seq_mask_0 = batch["sequence_mask"][:, 0].bool()
    loss_mask_0 = batch["loss_mask"][:, 0].bool() if "loss_mask" in batch else seq_mask_0
    if "is_trajectory_start" in batch:
        start_mask = batch["is_trajectory_start"].bool()
    else:
        start_mask = torch.zeros_like(seq_mask_0)

    own_mask = batch["pokemon_mask"][:, 0, :_SIDE_SLOTS].bool()
    own_active = (batch["pokemon_numeric"][:, 0, :_SIDE_SLOTS, _ACTIVE_IDX] > 0.5) & own_mask
    has_valid_lead = own_active.any(dim=-1)
    preview_mask = start_mask & seq_mask_0 & loss_mask_0 & has_valid_lead
    lead_targets = own_active.float().argmax(dim=-1)
    return preview_mask, lead_targets


def forward_team_preview(
    model: BattleSequencePolicy,
    batch: Mapping[str, torch.Tensor],
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Run ``model.predict_team_preview`` exclusively on valid Turn-0 trajectory starts."""
    preview_mask, lead_targets = extract_team_preview_targets(batch)
    if not bool(preview_mask.any()):
        return None, lead_targets[:0], preview_mask
    logits = model.predict_team_preview(
        batch["pokemon_numeric"][preview_mask, 0],
        batch["pokemon_ids"][preview_mask, 0],
        batch["pokemon_mask"][preview_mask, 0],
    )
    return logits, lead_targets[preview_mask], preview_mask


def compute_team_preview_loss(
    preview_logits: torch.Tensor | None,
    preview_targets: torch.Tensor,
    preview_mask: torch.Tensor,
    batch: Mapping[str, torch.Tensor],
    *,
    behavior_clone_only: bool = False,
    preview_win_weight: float = 1.25,
    preview_loss_outcome_weight: float = 0.5,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Outcome- and source-weighted Turn-0 Team Preview cross-entropy."""
    device = preview_mask.device
    if preview_logits is None or preview_targets.numel() == 0:
        zero_f = torch.zeros((), device=device, dtype=torch.float32)
        zero_i = torch.zeros((), device=device, dtype=torch.long)
        return zero_f, {
            "preview_loss": zero_f,
            "preview_correct": zero_i,
            "preview_count": zero_i,
        }

    logits_f = preview_logits.float()
    outcomes_0 = batch["outcomes"][preview_mask, 0].float()
    if behavior_clone_only:
        outcome_w = torch.ones_like(outcomes_0)
    else:
        outcome_w = torch.where(
            outcomes_0 > 0.5,
            torch.full_like(outcomes_0, float(preview_win_weight)),
            torch.where(
                outcomes_0 < -0.5,
                torch.full_like(outcomes_0, float(preview_loss_outcome_weight)),
                torch.ones_like(outcomes_0),
            ),
        )
    if "actor_weight" in batch:
        actor_w = batch["actor_weight"][preview_mask].float()
    else:
        actor_w = torch.ones_like(outcomes_0)
    total_w = outcome_w * actor_w

    per_sample_ce = F.cross_entropy(logits_f, preview_targets, reduction="none")
    preview_loss = (total_w * per_sample_ce).sum() / total_w.sum().clamp_min(1e-6)
    preview_correct = (logits_f.argmax(dim=-1) == preview_targets).sum()
    preview_count = torch.tensor(preview_targets.numel(), device=device, dtype=torch.long)
    return preview_loss, {
        "preview_loss": preview_loss.detach(),
        "preview_correct": preview_correct.detach(),
        "preview_count": preview_count.detach(),
    }


def sequence_offline_rl_loss(
    outputs: Mapping[str, torch.Tensor],
    target_outputs: Mapping[str, torch.Tensor],
    batch: Mapping[str, torch.Tensor],
    *,
    gammas: Sequence[float],
    support: torch.Tensor,
    loss_config: SequenceLossConfig | None = None,
    behavior_clone_only: bool = False,
    model: BattleSequencePolicy | None = None,
    preview_logits: torch.Tensor | None = None,
    preview_targets: torch.Tensor | None = None,
    preview_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Complete float32 Offline Actor-Critic + POMDP Auxiliary loss for ``BattleSequencePolicy``."""
    cfg = loss_config if loss_config is not None else SequenceLossConfig()
    action_log_probs = outputs["action_log_probs"].float()
    family_logits = outputs["family_logits"].float()
    q1_logits = outputs["q1_logits"].float()
    q2_logits = outputs["q2_logits"].float()
    v_logits = outputs["v_logits"].float()
    q1_values = outputs["q1_values"].float()
    q2_values = outputs["q2_values"].float()
    v_values = outputs["v_values"].float()
    target_v_values = target_outputs["v_values"].float().detach()

    device = action_log_probs.device
    batch_size, seq_len, action_count = action_log_probs.shape
    num_gammas = q1_logits.shape[3]
    num_bins = q1_logits.shape[4]
    support_f = support.to(device=device, dtype=torch.float32)

    actions = batch["actions"].long()
    safe_actions = actions.clamp(0, action_count - 1)
    loss_mask = batch["loss_mask"].bool()
    sequence_mask = batch["sequence_mask"].bool()
    legal_mask = batch["candidate_mask"].bool()
    if not bool(loss_mask.any()):
        raise ValueError("A sequence batch contains no trainable turns (loss_mask is empty)")

    selected_log_probs = action_log_probs.gather(-1, safe_actions.unsqueeze(-1)).squeeze(-1)
    if not bool(torch.isfinite(selected_log_probs[loss_mask]).all()):
        raise ValueError("A trajectory target action is absent from its legal candidate_mask")

    # A. Multi-gamma TD(lambda) Distributional Twin Critics (Q1, Q2).
    lambda_returns, has_td_target = compute_td_lambda_returns(
        batch["rewards"],
        batch["dones"],
        batch["has_next"],
        batch["transition_steps"],
        target_v_values,
        gammas,
        td_lambda=cfg.td_lambda,
        sequence_mask=sequence_mask,
    )
    td_mask = loss_mask & has_td_target

    action_idx_q = safe_actions[:, :, None, None, None].expand(
        batch_size, seq_len, 1, num_gammas, num_bins
    )
    q1_sel_logits = q1_logits.gather(2, action_idx_q).squeeze(2)  # [B, T, G, K]
    q2_sel_logits = q2_logits.gather(2, action_idx_q).squeeze(2)  # [B, T, G, K]

    action_idx_v = safe_actions[:, :, None, None].expand(batch_size, seq_len, 1, num_gammas)
    q1_sel_val = q1_values.gather(2, action_idx_v).squeeze(2)  # [B, T, G]
    q2_sel_val = q2_values.gather(2, action_idx_v).squeeze(2)  # [B, T, G]
    raw_min_q = torch.minimum(q1_sel_val, q2_sel_val).detach()
    min_q = torch.where(loss_mask.unsqueeze(-1), raw_min_q, torch.zeros_like(raw_min_q))

    if bool(td_mask.any()):
        target_two_hot = two_hot_encode(lambda_returns, support_f)  # [B, T, G, K]
        q1_ce = -(target_two_hot * F.log_softmax(q1_sel_logits, dim=-1)).sum(dim=-1)
        q2_ce = -(target_two_hot * F.log_softmax(q2_sel_logits, dim=-1)).sum(dim=-1)
        q_loss = 0.5 * (q1_ce + q2_ce).mean(dim=-1)[td_mask].mean()
        td_abs_error = (min_q - lambda_returns).abs().mean(dim=-1)[td_mask].mean().detach()
        td_count = td_mask.sum().detach()
    else:
        q_loss = torch.zeros((), device=device, dtype=torch.float32)
        td_abs_error = torch.zeros((), device=device, dtype=torch.float32)
        td_count = torch.zeros((), device=device, dtype=torch.long)

    # B. Expectile Distributional State Value (V).
    w_exp = torch.where(
        min_q >= v_values.detach(),
        torch.full_like(min_q, float(cfg.expectile)),
        torch.full_like(min_q, 1.0 - float(cfg.expectile)),
    )
    min_q_two_hot = two_hot_encode(min_q, support_f)
    v_ce = -(min_q_two_hot * F.log_softmax(v_logits, dim=-1)).sum(dim=-1)
    v_dist_loss = (w_exp * v_ce).mean(dim=-1)[loss_mask].mean()
    v_mse_loss = (w_exp * (min_q - v_values).square()).mean(dim=-1)[loss_mask].mean()
    v_loss = v_dist_loss + 0.5 * v_mse_loss

    # C. Standardized Advantage-Filtered Policy Extraction + Conservative Q-PG + Family Balance.
    raw_adv = (min_q - v_values.detach()).mean(dim=-1)  # [B, T]
    valid_adv = raw_adv[loss_mask]
    adv_mean = valid_adv.mean()
    if valid_adv.numel() > 1:
        adv_std = valid_adv.std(unbiased=False).clamp_min(1e-4)
    else:
        adv_std = torch.ones((), device=device, dtype=torch.float32)
    norm_adv = ((raw_adv - adv_mean) / adv_std).clamp(-4.0, 4.0)

    if cfg.filter_mode == "sigmoid":
        adv_filter = torch.sigmoid(norm_adv / cfg.advantage_temperature)
    elif cfg.filter_mode == "binary":
        adv_filter = (raw_adv > 0.0).float()
    else:  # "exp"
        adv_filter = torch.exp(norm_adv / cfg.advantage_temperature).clamp(
            max=cfg.maximum_advantage_weight
        )

    if "actor_weight" in batch:
        actor_weight_1d = batch["actor_weight"].float().to(device=device)
    else:
        actor_weight_1d = torch.ones(batch_size, device=device, dtype=torch.float32)
    w_actor = actor_weight_1d.view(batch_size, 1).expand(batch_size, seq_len)

    awbc_w = w_actor * adv_filter.detach()
    awbc_loss = -(awbc_w * selected_log_probs)[loss_mask].sum() / awbc_w[
        loss_mask
    ].sum().clamp_min(1e-6)
    bc_loss = -(w_actor * selected_log_probs)[loss_mask].sum() / w_actor[
        loss_mask
    ].sum().clamp_min(1e-6)

    # Conservative discrete Q-policy gradient term (exact expectation over 13 actions).
    pi = torch.where(legal_mask, action_log_probs.exp(), torch.zeros_like(action_log_probs))
    q_min_all_raw = torch.minimum(q1_values, q2_values).mean(dim=-1).detach()  # [B, T, A]
    q_safe = torch.where(legal_mask, q_min_all_raw, torch.zeros_like(q_min_all_raw))
    legal_count = legal_mask.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
    q_mean = q_safe.sum(dim=-1, keepdim=True) / legal_count
    q_diff = torch.where(legal_mask, q_safe - q_mean, torch.zeros_like(q_safe))
    q_std = (q_diff.square().sum(dim=-1, keepdim=True) / legal_count).sqrt().clamp_min(1e-4)
    q_centered = torch.where(legal_mask, q_diff / q_std, torch.zeros_like(q_safe))
    q_pg_loss = -(pi * q_centered).sum(dim=-1)[loss_mask].mean()

    # Family auxiliary cross-entropy with capped inverse-frequency class weights.
    action_families = ACTION_FAMILY_BY_ID.to(device=device)[safe_actions]
    fam_logits_valid = family_logits[loss_mask]
    fam_targets_valid = action_families[loss_mask]
    fam_log_probs = F.log_softmax(fam_logits_valid, dim=-1)
    selected_fam_lp = fam_log_probs.gather(-1, fam_targets_valid.unsqueeze(-1)).squeeze(-1)
    fam_class_w = torch.tensor(
        cfg.family_class_weights, device=device, dtype=torch.float32
    )
    sample_fam_w = fam_class_w[fam_targets_valid] * w_actor[loss_mask]
    family_aux_loss = -(sample_fam_w * selected_fam_lp).sum() / sample_fam_w.sum().clamp_min(1e-6)

    if behavior_clone_only:
        policy_loss = bc_loss + cfg.family_aux_weight * family_aux_loss
    else:
        policy_loss = (
            awbc_loss
            + cfg.bc_weight * bc_loss
            + cfg.q_policy_weight * q_pg_loss
            + cfg.family_aux_weight * family_aux_loss
        )

    # D. Masked Auxiliary Hidden-Set Belief Loss.
    belief_loss, belief_metrics = compute_masked_belief_loss(outputs, batch)

    # E. Unified Turn-0 Team Preview Loss.
    if preview_mask is None:
        if model is not None:
            preview_logits, preview_targets, preview_mask = forward_team_preview(model, batch)
        else:
            preview_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
            preview_targets = torch.zeros(0, dtype=torch.long, device=device)
            preview_logits = None
    assert preview_targets is not None
    preview_loss, preview_metrics = compute_team_preview_loss(
        preview_logits,
        preview_targets,
        preview_mask,
        batch,
        behavior_clone_only=behavior_clone_only,
        preview_win_weight=cfg.preview_win_weight,
        preview_loss_outcome_weight=cfg.preview_loss_outcome_weight,
    )

    total_loss = (
        policy_loss
        + cfg.q_loss_weight * q_loss
        + cfg.v_loss_weight * v_loss
        + cfg.belief_loss_weight * belief_loss
        + cfg.preview_loss_weight * preview_loss
    )

    safe_lp = torch.where(legal_mask, action_log_probs, torch.zeros_like(action_log_probs))
    entropy = -(pi * safe_lp).sum(dim=-1)[loss_mask].mean().detach()

    metrics: dict[str, torch.Tensor] = {
        "total_loss": total_loss.detach(),
        "policy_loss": policy_loss.detach(),
        "bc_loss": bc_loss.detach(),
        "awbc_loss": awbc_loss.detach(),
        "q_pg_loss": q_pg_loss.detach(),
        "family_aux_loss": family_aux_loss.detach(),
        "q_loss": q_loss.detach(),
        "v_loss": v_loss.detach(),
        "td_abs_error": td_abs_error,
        "td_count": td_count,
        "entropy": entropy,
        "mean_adv_filter": adv_filter[loss_mask].mean().detach(),
        **belief_metrics,
        **preview_metrics,
    }
    return total_loss, metrics


class _EpochMetricsAccumulator:
    """Exact turn/count-weighted metric accumulator across batches."""

    def __init__(self) -> None:
        self.valid_turns = 0
        self.td_turns = 0
        self.non_forced_turns = 0
        self.tera_legal_turns = 0
        self.decisive_turns = 0

        self.weighted_sums: dict[str, float] = {}
        self.q_loss_sum = 0.0
        self.td_abs_error_sum = 0.0
        self.preview_loss_sum = 0.0

        self.action_correct = 0
        self.move_targets = 0
        self.move_correct = 0
        self.switch_targets = 0
        self.switch_correct = 0
        self.tera_targets = 0
        self.tera_correct = 0

        self.pred_non_forced_move = 0
        self.pred_non_forced_switch = 0
        self.pred_non_forced_tera = 0
        self.pred_tera_when_legal = 0

        self.value_brier_sum = 0.0
        self.value_correct = 0

        self.belief_item_correct = 0
        self.belief_item_count = 0
        self.belief_ability_correct = 0
        self.belief_ability_count = 0
        self.belief_tera_correct = 0
        self.belief_tera_count = 0
        self.belief_move_recall_sum = 0.0
        self.belief_move_slot_count = 0

        self.preview_correct = 0
        self.preview_count = 0

    @torch.no_grad()
    def update(
        self,
        outputs: Mapping[str, torch.Tensor],
        batch: Mapping[str, torch.Tensor],
        loss_metrics: Mapping[str, torch.Tensor],
    ) -> None:
        loss_mask = batch["loss_mask"].bool()
        turn_count = int(loss_mask.sum().item())
        if turn_count <= 0:
            return
        self.valid_turns += turn_count

        for key in (
            "total_loss",
            "policy_loss",
            "bc_loss",
            "awbc_loss",
            "q_pg_loss",
            "family_aux_loss",
            "v_loss",
            "belief_loss",
            "entropy",
            "mean_adv_filter",
        ):
            self.weighted_sums[key] = (
                self.weighted_sums.get(key, 0.0) + float(loss_metrics[key].item()) * turn_count
            )

        td_count = int(loss_metrics["td_count"].item())
        if td_count > 0:
            self.td_turns += td_count
            self.q_loss_sum += float(loss_metrics["q_loss"].item()) * td_count
            self.td_abs_error_sum += float(loss_metrics["td_abs_error"].item()) * td_count

        prev_count = int(loss_metrics["preview_count"].item())
        if prev_count > 0:
            self.preview_count += prev_count
            self.preview_correct += int(loss_metrics["preview_correct"].item())
            self.preview_loss_sum += float(loss_metrics["preview_loss"].item()) * prev_count

        # Action accuracies and non-forced predicted family rates.
        actions = batch["actions"].long()
        preds = outputs["action_log_probs"].argmax(dim=-1)
        correct = (preds == actions) & loss_mask
        self.action_correct += int(correct.sum().item())

        move_mask = loss_mask & (actions < 4)
        switch_mask = loss_mask & (actions >= 4) & (actions < 9)
        tera_mask = loss_mask & (actions >= 9)
        self.move_targets += int(move_mask.sum().item())
        self.move_correct += int((correct & move_mask).sum().item())
        self.switch_targets += int(switch_mask.sum().item())
        self.switch_correct += int((correct & switch_mask).sum().item())
        self.tera_targets += int(tera_mask.sum().item())
        self.tera_correct += int((correct & tera_mask).sum().item())

        non_forced = loss_mask & (batch["global_numeric"][..., _FORCED_SWITCH_IDX] <= 0.5)
        nf_count = int(non_forced.sum().item())
        if nf_count > 0:
            self.non_forced_turns += nf_count
            self.pred_non_forced_move += int(((preds < 4) & non_forced).sum().item())
            self.pred_non_forced_switch += int(
                (((preds >= 4) & (preds < 9)) & non_forced).sum().item()
            )
            self.pred_non_forced_tera += int(((preds >= 9) & non_forced).sum().item())

        tera_legal = non_forced & batch["candidate_mask"][..., 9:ACTION_COUNT].bool().any(dim=-1)
        tl_count = int(tera_legal.sum().item())
        if tl_count > 0:
            self.tera_legal_turns += tl_count
            self.pred_tera_when_legal += int(((preds >= 9) & tera_legal).sum().item())

        # Value calibration against terminal battle outcome using longest-horizon gamma.
        outcomes = batch["outcomes"].float()
        decisive = loss_mask & (outcomes.abs() > 0.5)
        dec_count = int(decisive.sum().item())
        if dec_count > 0:
            self.decisive_turns += dec_count
            v_long = outputs["v_values"][..., -1].float()
            win_prob = ((v_long + 1.0) * 0.5).clamp(0.0, 1.0)
            win_target = (outcomes > 0.0).float()
            self.value_brier_sum += float(((win_prob - win_target).square()[decisive]).sum().item())
            self.value_correct += int(
                (((v_long >= 0.0) == (outcomes > 0.0)) & decisive).sum().item()
            )

        # Belief metrics on strictly unrevealed slots.
        self.belief_item_correct += int(loss_metrics["belief_item_correct"].item())
        self.belief_item_count += int(loss_metrics["belief_item_count"].item())
        self.belief_ability_correct += int(loss_metrics["belief_ability_correct"].item())
        self.belief_ability_count += int(loss_metrics["belief_ability_count"].item())
        self.belief_tera_correct += int(loss_metrics["belief_tera_correct"].item())
        self.belief_tera_count += int(loss_metrics["belief_tera_count"].item())
        self.belief_move_recall_sum += float(loss_metrics["belief_move_recall_sum"].item())
        self.belief_move_slot_count += int(loss_metrics["belief_move_slot_count"].item())

    def summarize(self, *, elapsed_epoch_seconds: float | None = None) -> dict[str, float]:
        turns = max(self.valid_turns, 1)
        summary: dict[str, float] = {
            key: value / turns for key, value in self.weighted_sums.items()
        }
        summary.update(
            {
                "q_loss": self.q_loss_sum / max(self.td_turns, 1),
                "td_abs_error": self.td_abs_error_sum / max(self.td_turns, 1),
                "preview_loss": self.preview_loss_sum / max(self.preview_count, 1),
                "action_accuracy": self.action_correct / turns,
                "move_accuracy": (
                    self.move_correct / self.move_targets if self.move_targets > 0 else 0.0
                ),
                "switch_accuracy": (
                    self.switch_correct / self.switch_targets if self.switch_targets > 0 else 0.0
                ),
                "tera_accuracy": (
                    self.tera_correct / self.tera_targets if self.tera_targets > 0 else 0.0
                ),
                "predicted_move_rate": (
                    self.pred_non_forced_move / self.non_forced_turns
                    if self.non_forced_turns > 0
                    else 0.0
                ),
                "predicted_switch_rate": (
                    self.pred_non_forced_switch / self.non_forced_turns
                    if self.non_forced_turns > 0
                    else 0.0
                ),
                "predicted_tera_rate": (
                    self.pred_non_forced_tera / self.non_forced_turns
                    if self.non_forced_turns > 0
                    else 0.0
                ),
                "predicted_tera_when_legal_rate": (
                    self.pred_tera_when_legal / self.tera_legal_turns
                    if self.tera_legal_turns > 0
                    else 0.0
                ),
                "value_brier": (
                    self.value_brier_sum / self.decisive_turns
                    if self.decisive_turns > 0
                    else 0.0
                ),
                "value_accuracy": (
                    self.value_correct / self.decisive_turns if self.decisive_turns > 0 else 0.0
                ),
                "belief_item_top1": (
                    self.belief_item_correct / self.belief_item_count
                    if self.belief_item_count > 0
                    else 0.0
                ),
                "belief_ability_top1": (
                    self.belief_ability_correct / self.belief_ability_count
                    if self.belief_ability_count > 0
                    else 0.0
                ),
                "belief_tera_top1": (
                    self.belief_tera_correct / self.belief_tera_count
                    if self.belief_tera_count > 0
                    else 0.0
                ),
                "belief_move_top4_recall": (
                    self.belief_move_recall_sum / self.belief_move_slot_count
                    if self.belief_move_slot_count > 0
                    else 0.0
                ),
                "preview_top1_accuracy": (
                    self.preview_correct / self.preview_count if self.preview_count > 0 else 0.0
                ),
                "valid_turns": float(self.valid_turns),
                "td_turns": float(self.td_turns),
                "non_forced_turns": float(self.non_forced_turns),
                "decisive_turns": float(self.decisive_turns),
                "belief_item_count": float(self.belief_item_count),
                "belief_ability_count": float(self.belief_ability_count),
                "belief_tera_count": float(self.belief_tera_count),
                "belief_move_slot_count": float(self.belief_move_slot_count),
                "preview_count": float(self.preview_count),
            }
        )
        if elapsed_epoch_seconds is not None:
            summary["turns_per_second"] = self.valid_turns / max(elapsed_epoch_seconds, 1e-6)
        return summary


def _resolve_device(device: str | torch.device) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _resolve_autocast_dtype(
    dtype_name: str, device: torch.device
) -> tuple[torch.dtype, str]:
    normalized = dtype_name.strip().lower()
    if normalized not in {"bfloat16", "bf16", "float32", "fp32", "auto"}:
        raise ValueError(f"Unsupported dtype {dtype_name!r}; choose 'bfloat16' or 'float32'")
    if normalized in {"float32", "fp32"}:
        return torch.float32, "float32"
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16, "bfloat16"
    return torch.float32, "float32"


def _autocast_ctx(device: torch.device, autocast_dtype: torch.dtype) -> Any:
    if device.type == "cuda" and autocast_dtype != torch.float32:
        return torch.autocast(device_type="cuda", dtype=autocast_dtype)
    return nullcontext()


def _move_batch(batch: Mapping[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    non_blocking = device.type == "cuda"
    return {key: value.to(device, non_blocking=non_blocking) for key, value in batch.items()}


@torch.no_grad()
def _update_target_ema(
    target_model: BattleSequencePolicy,
    source_model: BattleSequencePolicy,
    ema: float,
) -> None:
    for target_param, source_param in zip(
        target_model.parameters(), source_model.parameters(), strict=True
    ):
        target_param.mul_(ema).add_(source_param, alpha=1.0 - ema)


def _build_optimizer(
    model: BattleSequencePolicy,
    *,
    learning_rate: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "bias" in name or "norm" in name or "embedding" in name or "emb" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    param_groups = [
        {"params": decay_params, "weight_decay": float(weight_decay)},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(
        param_groups,
        lr=float(learning_rate),
        betas=(0.9, 0.95),
    )


def _build_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    total_steps: int,
    warmup_ratio: float,
    min_lr_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    total = max(int(total_steps), 1)
    warmup_steps = int(round(total * warmup_ratio)) if warmup_ratio > 0.0 else 0
    if warmup_ratio > 0.0 and total > 1:
        warmup_steps = max(1, min(warmup_steps, total - 1))

    def lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        if total <= warmup_steps:
            return 1.0
        progress = float(current_step - warmup_steps) / float(max(total - warmup_steps, 1))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _build_multi_source_dataset(
    sources: Sequence[SourceSpec],
    split: str,
    *,
    sequence_length: int,
    burn_in: int,
    max_cached_shards: int,
    max_trajectories: int | None = None,
    allow_missing_split: bool = False,
) -> tuple[MultiSourceCompactSequenceDataset, list[dict[str, Any]]]:
    if not sources:
        raise ValueError(f"At least one compact dataset source is required for split {split!r}")
    datasets: list[CompactSequenceDataset] = []
    summaries: list[dict[str, Any]] = []
    remaining_budget = max_trajectories

    for index, source in enumerate(sources):
        if remaining_budget is not None and remaining_budget <= 0:
            break
        remaining_sources = len(sources) - index
        source_cap = (
            math.ceil(remaining_budget / remaining_sources)
            if remaining_budget is not None
            else None
        )
        try:
            ds = CompactSequenceDataset(
                cache_dir=source.path,
                split=split,
                sequence_length=sequence_length,
                burn_in=burn_in,
                max_cached_shards=max_cached_shards,
                actor_weight=source.actor_weight,
                source_name=source.name or f"source-{index}",
                max_trajectories=source_cap,
            )
        except FileNotFoundError:
            if allow_missing_split:
                continue
            raise
        if len(ds) == 0:
            continue
        datasets.append(ds)
        if remaining_budget is not None:
            remaining_budget -= ds.trajectory_count
        summaries.append(
            {
                "name": ds.source_name,
                "path": str(source.path),
                "split": split,
                "actor_weight": float(source.actor_weight),
                "trajectories": int(ds.trajectory_count),
                "windows": len(ds),
                "shards": len(ds.readers),
            }
        )

    if not datasets:
        raise FileNotFoundError(
            f"No compact {split!r} shards found across sources: "
            f"{[str(s.path) for s in sources]}"
        )
    multi = MultiSourceCompactSequenceDataset(
        datasets,
        actor_weights=[ds.actor_weight for ds in datasets],
        source_names=[ds.source_name for ds in datasets],
        max_cached_shards=max_cached_shards,
    )
    return multi, summaries


def _make_sequence_dataloader(
    dataset: MultiSourceCompactSequenceDataset,
    *,
    batch_size: int,
    shuffle: bool,
    shard_window: int,
    seed: int,
    num_workers: int,
    pin_memory: bool,
) -> tuple[DataLoader[dict[str, torch.Tensor]], ShardGroupedSequenceSampler]:
    sampler = ShardGroupedSequenceSampler(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        shard_window=shard_window,
        drop_last=False,
        seed=seed,
    )
    loader_kwargs: dict[str, Any] = {
        "batch_sampler": sampler,
        "collate_fn": collate_compact_sequence_windows,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["multiprocessing_context"] = "spawn"
    loader: DataLoader[dict[str, torch.Tensor]] = DataLoader(dataset, **loader_kwargs)
    return loader, sampler


def _peak_vram_mib(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 2)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    try:
        partial.write_text(text, encoding="utf-8")
        os.replace(partial, path)
    except BaseException:
        if partial.exists():
            partial.unlink()
        raise


def _append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, sort_keys=True) + "\n")


def _save_trainer_state(path: Path, state: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    try:
        torch.save(dict(state), partial)
        os.replace(partial, path)
    except BaseException:
        if partial.exists():
            partial.unlink()
        raise


def _cpu_state_dict(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}


@torch.no_grad()
def evaluate_sequence_policy(
    model: BattleSequencePolicy,
    target_model: BattleSequencePolicy,
    loader: DataLoader[dict[str, torch.Tensor]],
    device: torch.device,
    *,
    autocast_dtype: torch.dtype,
    loss_config: SequenceLossConfig,
    behavior_clone_only: bool = False,
) -> dict[str, float]:
    """Evaluate ``BattleSequencePolicy`` on a sequence DataLoader with full offline RL metrics."""
    model.eval()
    target_model.eval()
    acc = _EpochMetricsAccumulator()
    started = time.monotonic()

    for cpu_batch in loader:
        batch = _move_batch(cpu_batch, device)
        with _autocast_ctx(device, autocast_dtype):
            outputs = model(batch)
            target_outputs = target_model(batch)
            preview_logits, preview_targets, preview_mask = forward_team_preview(model, batch)
        _loss, loss_metrics = sequence_offline_rl_loss(
            outputs,
            target_outputs,
            batch,
            gammas=model.config.gammas,
            support=model.value_support,
            loss_config=loss_config,
            behavior_clone_only=behavior_clone_only,
            preview_logits=preview_logits,
            preview_targets=preview_targets,
            preview_mask=preview_mask,
        )
        acc.update(outputs, batch, loss_metrics)

    elapsed = time.monotonic() - started
    summary = acc.summarize(elapsed_epoch_seconds=elapsed)
    summary["peak_vram_mib"] = _peak_vram_mib(device)
    summary["elapsed_seconds"] = round(elapsed, 3)
    return summary


def train_sequence_policy(
    *,
    sources: Sequence[SourceSpec],
    output_dir: Path,
    val_sources: Sequence[SourceSpec] | None = None,
    model_config: BattleSequenceConfig | None = None,
    loss_config: SequenceLossConfig | None = None,
    epochs: int = 10,
    critic_warmup_epochs: int = 1,
    sequence_length: int = 64,
    burn_in: int = 16,
    batch_size: int = 8,
    val_batch_size: int | None = None,
    grad_accum_steps: int = 4,
    learning_rate: float = 3e-4,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.03,
    min_lr_ratio: float = 0.05,
    grad_clip_norm: float = 1.0,
    target_ema: float = 0.995,
    dtype: str = "bfloat16",
    device: str | torch.device = "auto",
    max_cached_shards: int = 2,
    shard_window: int = 2,
    num_workers: int = 2,
    max_train_trajectories: int | None = None,
    max_val_trajectories: int | None = None,
    overfit_trajectories: int | None = None,
    seed: int = 42,
    log_steps: int = 50,
    resume: str | Path | None = None,
    init_from: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Train ``BattleSequencePolicy`` with bf16 multi-gamma offline actor-critic + POMDP heads."""
    if not sources:
        raise ValueError("Provide at least one --data-dir or --source")
    if epochs <= 0:
        raise ValueError(f"epochs must be positive; got {epochs}")
    if critic_warmup_epochs < 0:
        raise ValueError(f"critic_warmup_epochs must be non-negative; got {critic_warmup_epochs}")
    if batch_size <= 0 or grad_accum_steps <= 0:
        raise ValueError("batch_size and grad_accum_steps must be positive")
    if not 0.0 <= target_ema < 1.0:
        raise ValueError(f"target_ema must be in [0, 1); got {target_ema}")
    if grad_clip_norm <= 0.0:
        raise ValueError(f"grad_clip_norm must be positive; got {grad_clip_norm}")
    if overfit_trajectories is not None and overfit_trajectories <= 0:
        raise ValueError("overfit_trajectories must be positive")

    output_dir = Path(output_dir)
    resume_state_path: Path | None = None
    if resume is not None:
        if str(resume) == "AUTO":
            resume_state_path = output_dir / TRAINER_STATE_FILENAME
        else:
            candidate = Path(resume)
            resume_state_path = (
                candidate / TRAINER_STATE_FILENAME if candidate.is_dir() else candidate
            )
        if not resume_state_path.is_file():
            raise FileNotFoundError(f"Resume trainer state not found: {resume_state_path}")
    elif not overwrite and (
        (output_dir / TRAINER_STATE_FILENAME).exists() or (output_dir / "best").exists()
    ):
        raise FileExistsError(
            f"Output directory {output_dir} already contains checkpoints; "
            "pass --resume to continue or --overwrite to replace."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)

    target_device = _resolve_device(device)
    if target_device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats(target_device)

    autocast_dtype, resolved_dtype_name = _resolve_autocast_dtype(dtype, target_device)
    loss_cfg = loss_config if loss_config is not None else SequenceLossConfig()

    # Build train & validation MultiSourceCompactSequenceDatasets.
    effective_train_cap = (
        overfit_trajectories if overfit_trajectories is not None else max_train_trajectories
    )
    train_dataset, train_source_summaries = _build_multi_source_dataset(
        sources,
        "train",
        sequence_length=sequence_length,
        burn_in=burn_in,
        max_cached_shards=max_cached_shards,
        max_trajectories=effective_train_cap,
        allow_missing_split=False,
    )
    if overfit_trajectories is not None:
        val_dataset = train_dataset
        val_source_summaries = [
            {**entry, "split": "overfit-train"} for entry in train_source_summaries
        ]
    else:
        resolved_val_sources = list(val_sources) if val_sources else list(sources)
        val_dataset, val_source_summaries = _build_multi_source_dataset(
            resolved_val_sources,
            "validation",
            sequence_length=sequence_length,
            burn_in=burn_in,
            max_cached_shards=max_cached_shards,
            max_trajectories=max_val_trajectories,
            allow_missing_split=val_sources is None,
        )

    effective_val_batch_size = val_batch_size if val_batch_size is not None else batch_size
    pin_memory = target_device.type == "cuda"
    train_loader, train_sampler = _make_sequence_dataloader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        shard_window=shard_window,
        seed=seed,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader, val_sampler = _make_sequence_dataloader(
        val_dataset,
        batch_size=effective_val_batch_size,
        shuffle=False,
        shard_window=shard_window,
        seed=seed,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    if len(train_sampler) == 0:
        raise ValueError("Training dataset produced zero sequence batches")

    # Initialize or restore model, target_model, optimizer, and scheduler.
    resume_payload: dict[str, Any] | None = None
    if resume_state_path is not None:
        resume_payload = torch.load(
            resume_state_path, map_location="cpu", weights_only=False
        )
        if resume_payload.get("schema") != SEQUENCE_TRAINER_STATE_SCHEMA:
            raise ValueError(
                f"Unsupported trainer state schema: {resume_payload.get('schema')!r}"
            )
        cfg = BattleSequenceConfig.from_dict(resume_payload["model_config"])
        model = BattleSequencePolicy(cfg).to(target_device)
        model.load_state_dict(resume_payload["model_state_dict"], strict=True)
        target_model = BattleSequencePolicy(cfg).to(target_device).eval()
        target_model.load_state_dict(resume_payload["target_model_state_dict"], strict=True)
        for param in target_model.parameters():
            param.requires_grad_(False)
    elif init_from is not None:
        model = load_sequence_policy(init_from, target_device)
        cfg = model.config
        target_model = copy.deepcopy(model).to(target_device).eval()
        for param in target_model.parameters():
            param.requires_grad_(False)
    else:
        cfg = model_config if model_config is not None else BattleSequenceConfig()
        model = BattleSequencePolicy(cfg).to(target_device)
        target_model = copy.deepcopy(model).to(target_device).eval()
        for param in target_model.parameters():
            param.requires_grad_(False)

    steps_per_epoch = max(math.ceil(len(train_sampler) / grad_accum_steps), 1)
    total_optimizer_steps = max(epochs * steps_per_epoch, 1)
    optimizer = _build_optimizer(
        model, learning_rate=learning_rate, weight_decay=weight_decay
    )
    scheduler = _build_cosine_scheduler(
        optimizer,
        total_steps=total_optimizer_steps,
        warmup_ratio=warmup_ratio,
        min_lr_ratio=min_lr_ratio,
    )

    start_epoch = 0
    global_step = 0
    best_selection_metric = math.inf
    best_epoch = 0
    best_is_rl_phase = False
    history: list[dict[str, Any]] = []
    prior_elapsed = 0.0

    if resume_payload is not None:
        optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
        scheduler.load_state_dict(resume_payload["scheduler_state_dict"])
        start_epoch = int(resume_payload["epoch"])
        global_step = int(resume_payload["global_step"])
        best_selection_metric = float(resume_payload["best_selection_metric"])
        best_epoch = int(resume_payload["best_epoch"])
        best_is_rl_phase = bool(resume_payload.get("best_is_rl_phase", False))
        history = list(resume_payload.get("history", []))
        prior_elapsed = float(resume_payload.get("elapsed_seconds_before_resume", 0.0))

    metrics_jsonl_path = output_dir / METRICS_JSONL_FILENAME
    run_started = time.monotonic()
    param_count = sum(p.numel() for p in model.parameters())
    trainable_param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

    def _build_report(final_validation: dict[str, float] | None) -> dict[str, Any]:
        total_elapsed = round(prior_elapsed + (time.monotonic() - run_started), 3)
        return {
            "schema": SEQUENCE_TRAIN_REPORT_SCHEMA,
            "model_config": cfg.to_dict(),
            "loss_config": loss_cfg.to_dict(),
            "device": str(target_device),
            "dtype": resolved_dtype_name,
            "parameter_count": int(param_count),
            "trainable_parameter_count": int(trainable_param_count),
            "train_sources": train_source_summaries,
            "validation_sources": val_source_summaries,
            "train_windows": len(train_dataset),
            "validation_windows": len(val_dataset),
            "epochs": int(epochs),
            "completed_epochs": len(history),
            "critic_warmup_epochs": int(critic_warmup_epochs),
            "sequence_length": int(sequence_length),
            "burn_in": int(burn_in),
            "batch_size": int(batch_size),
            "val_batch_size": int(effective_val_batch_size),
            "grad_accum_steps": int(grad_accum_steps),
            "effective_batch_size": int(batch_size * grad_accum_steps),
            "learning_rate": float(learning_rate),
            "weight_decay": float(weight_decay),
            "warmup_ratio": float(warmup_ratio),
            "min_lr_ratio": float(min_lr_ratio),
            "grad_clip_norm": float(grad_clip_norm),
            "target_ema": float(target_ema),
            "overfit_trajectories": overfit_trajectories,
            "seed": int(seed),
            "global_step": int(global_step),
            "best_epoch": int(best_epoch),
            "best_selection_metric": (
                None if not math.isfinite(best_selection_metric) else best_selection_metric
            ),
            "final_validation": final_validation,
            "peak_vram_mib": _peak_vram_mib(target_device),
            "elapsed_seconds": total_elapsed,
            "history": history,
        }

    for epoch in range(start_epoch, epochs):
        epoch_started = time.monotonic()
        train_sampler.set_epoch(epoch)
        val_sampler.set_epoch(epoch)
        bc_only_epoch = epoch < critic_warmup_epochs

        model.train()
        target_model.eval()
        train_acc = _EpochMetricsAccumulator()
        optimizer.zero_grad(set_to_none=True)

        num_batches = len(train_sampler)
        micro_in_window = 0
        window_start_idx = 0

        for batch_idx, cpu_batch in enumerate(train_loader):
            if micro_in_window == 0:
                window_start_idx = batch_idx
            accum_window_len = min(grad_accum_steps, num_batches - window_start_idx)

            batch = _move_batch(cpu_batch, target_device)
            with _autocast_ctx(target_device, autocast_dtype):
                outputs = model(batch)
                with torch.no_grad():
                    target_outputs = target_model(batch)
                preview_logits, preview_targets, preview_mask = forward_team_preview(
                    model, batch
                )

            loss, loss_metrics = sequence_offline_rl_loss(
                outputs,
                target_outputs,
                batch,
                gammas=cfg.gammas,
                support=model.value_support,
                loss_config=loss_cfg,
                behavior_clone_only=bc_only_epoch,
                preview_logits=preview_logits,
                preview_targets=preview_targets,
                preview_mask=preview_mask,
            )
            scaled_loss = loss / float(accum_window_len)
            scaled_loss.backward()

            train_acc.update(outputs, batch, loss_metrics)
            micro_in_window += 1

            if micro_in_window >= accum_window_len:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm).item()
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                _update_target_ema(target_model, model, target_ema)
                global_step += 1
                micro_in_window = 0

                if global_step == 1 or global_step % log_steps == 0:
                    elapsed_epoch = time.monotonic() - epoch_started
                    running = train_acc.summarize(elapsed_epoch_seconds=elapsed_epoch)
                    step_log = {
                        "phase": "sequence-train",
                        "epoch": epoch + 1,
                        "step": global_step,
                        "behavior_clone_only": bc_only_epoch,
                        "learning_rate": float(scheduler.get_last_lr()[0]),
                        "grad_norm": round(grad_norm, 4),
                        "peak_vram_mib": _peak_vram_mib(target_device),
                        "elapsed_seconds": round(
                            prior_elapsed + (time.monotonic() - run_started), 3
                        ),
                        **running,
                    }
                    print(json.dumps(step_log, sort_keys=True), flush=True)
                    _append_jsonl(metrics_jsonl_path, step_log)

        train_elapsed = time.monotonic() - epoch_started
        train_summary = train_acc.summarize(elapsed_epoch_seconds=train_elapsed)
        train_summary["peak_vram_mib"] = _peak_vram_mib(target_device)
        train_summary["elapsed_seconds"] = round(train_elapsed, 3)

        val_summary = evaluate_sequence_policy(
            model,
            target_model,
            val_loader,
            target_device,
            autocast_dtype=autocast_dtype,
            loss_config=loss_cfg,
            behavior_clone_only=False,
        )

        # Save latest/ checkpoint every epoch.
        save_sequence_policy(model, output_dir / "latest")

        # Update best/ checkpoint. Prefer offline RL epochs once critic warmup ends.
        selection_metric = float(val_summary["total_loss"])
        in_rl_phase = not bc_only_epoch
        should_save_best = False
        if in_rl_phase and not best_is_rl_phase and overfit_trajectories is None:
            best_selection_metric = selection_metric
            best_epoch = epoch + 1
            best_is_rl_phase = True
            should_save_best = True
        elif selection_metric < best_selection_metric:
            best_selection_metric = selection_metric
            best_epoch = epoch + 1
            if in_rl_phase:
                best_is_rl_phase = True
            should_save_best = True

        if should_save_best:
            save_sequence_policy(model, output_dir / "best")

        epoch_record = {
            "epoch": epoch + 1,
            "global_step": global_step,
            "behavior_clone_only": bc_only_epoch,
            "learning_rate": float(scheduler.get_last_lr()[0]),
            "is_best": should_save_best,
            "train": train_summary,
            "validation": val_summary,
            "turns_per_second": train_summary["turns_per_second"],
            "peak_vram_mib": _peak_vram_mib(target_device),
            "elapsed_seconds": round(prior_elapsed + (time.monotonic() - run_started), 3),
        }
        history.append(epoch_record)
        val_log = {"phase": "sequence-validation", **epoch_record}
        print(json.dumps(val_log, sort_keys=True), flush=True)
        _append_jsonl(metrics_jsonl_path, val_log)

        # Save resumable trainer state atomically.
        _save_trainer_state(
            output_dir / TRAINER_STATE_FILENAME,
            {
                "schema": SEQUENCE_TRAINER_STATE_SCHEMA,
                "model_config": cfg.to_dict(),
                "model_state_dict": _cpu_state_dict(model),
                "target_model_state_dict": _cpu_state_dict(target_model),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "epoch": epoch + 1,
                "global_step": global_step,
                "best_selection_metric": best_selection_metric,
                "best_epoch": best_epoch,
                "best_is_rl_phase": best_is_rl_phase,
                "history": history,
                "elapsed_seconds_before_resume": prior_elapsed + (time.monotonic() - run_started),
            },
        )
        _atomic_write_json(output_dir / REPORT_FILENAME, _build_report(val_summary))

    # Ensure best/ exists even if resumed after all epochs were already complete.
    if not (output_dir / "best").exists():
        save_sequence_policy(model, output_dir / "best")
    if not (output_dir / "latest").exists():
        save_sequence_policy(model, output_dir / "latest")

    final_val = history[-1]["validation"] if history else evaluate_sequence_policy(
        model,
        target_model,
        val_loader,
        target_device,
        autocast_dtype=autocast_dtype,
        loss_config=loss_cfg,
    )
    report = _build_report(final_val)
    _atomic_write_json(output_dir / REPORT_FILENAME, report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train BattleSequencePolicy (battle-sequence-v1) with bf16 multi-gamma "
            "offline actor-critic + POMDP auxiliary belief and Turn-0 team preview."
        )
    )
    # Multi-source compact datasets.
    parser.add_argument(
        "--data-dir",
        action="append",
        default=[],
        help="Compact dataset directory (repeatable; actor_weight=1.0).",
    )
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        help="Compact dataset source as PATH or PATH:ACTOR_WEIGHT (repeatable).",
    )
    parser.add_argument(
        "--val-data-dir",
        action="append",
        default=[],
        help="Optional explicit validation compact dataset directory (repeatable).",
    )
    parser.add_argument(
        "--val-source",
        action="append",
        default=[],
        help="Optional explicit validation source as PATH or PATH:ACTOR_WEIGHT (repeatable).",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sequence-length", type=int, default=64)
    parser.add_argument("--burn-in", type=int, default=16)
    parser.add_argument("--max-cached-shards", type=int, default=2)
    parser.add_argument("--shard-window", type=int, default=2)
    parser.add_argument("--max-train-trajectories", type=int, default=None)
    parser.add_argument("--max-val-trajectories", type=int, default=None)
    parser.add_argument(
        "--overfit-trajectories",
        type=int,
        default=None,
        help="Memorization gate: train and evaluate on the exact same N train trajectories.",
    )

    # Architecture hyperparameters (BattleSequenceConfig).
    parser.add_argument("--d-model", type=int, default=384)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--spatial-layers", type=int, default=4)
    parser.add_argument("--temporal-layers", type=int, default=6)
    parser.add_argument("--feedforward-size", type=int, default=1536)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--identity-embedding-size", type=int, default=16)
    parser.add_argument("--gammas", type=float, nargs="+", default=list(DEFAULT_GAMMAS))
    parser.add_argument("--num-value-bins", type=int, default=DEFAULT_VALUE_BINS)
    parser.add_argument("--value-min", type=float, default=DEFAULT_VALUE_MIN)
    parser.add_argument("--value-max", type=float, default=DEFAULT_VALUE_MAX)
    parser.add_argument("--belief-item-buckets", type=int, default=BELIEF_ITEM_BUCKETS)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--gradient-checkpointing", action="store_true")

    # Optimization & schedule.
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--critic-warmup-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--val-batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--target-ema", type=float, default=0.995)
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-steps", type=int, default=50)

    # Offline RL & POMDP auxiliary loss hyperparameters.
    parser.add_argument("--td-lambda", type=float, default=0.8)
    parser.add_argument("--expectile", type=float, default=0.7)
    parser.add_argument("--advantage-temperature", type=float, default=0.5)
    parser.add_argument(
        "--filter-mode", choices=("sigmoid", "binary", "exp"), default="sigmoid"
    )
    parser.add_argument("--maximum-advantage-weight", type=float, default=20.0)
    parser.add_argument("--bc-weight", type=float, default=0.2)
    parser.add_argument("--q-policy-weight", type=float, default=0.05)
    parser.add_argument("--family-aux-weight", type=float, default=0.1)
    parser.add_argument(
        "--family-class-weights",
        type=float,
        nargs=3,
        default=(1.0, 1.5, 2.5),
        metavar=("MOVE_W", "SWITCH_W", "TERA_W"),
    )
    parser.add_argument("--q-loss-weight", type=float, default=1.0)
    parser.add_argument("--v-loss-weight", type=float, default=1.0)
    parser.add_argument("--belief-loss-weight", type=float, default=0.25)
    parser.add_argument("--preview-loss-weight", type=float, default=0.2)
    parser.add_argument("--preview-win-weight", type=float, default=1.25)
    parser.add_argument("--preview-loss-outcome-weight", type=float, default=0.5)

    # Checkpointing / resume.
    parser.add_argument(
        "--resume",
        nargs="?",
        const="AUTO",
        default=None,
        help="Resume from output_dir/trainer_state.pt (or an explicit trainer_state.pt path).",
    )
    parser.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="Warm-start model weights from an existing battle-sequence-v1 checkpoint directory.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    train_sources: list[SourceSpec] = [
        SourceSpec(path=Path(p), actor_weight=1.0, name=Path(p).name or p)
        for p in args.data_dir
    ]
    train_sources.extend(parse_source_spec(spec) for spec in args.source)
    if not train_sources:
        parser.error("At least one --data-dir or --source must be provided.")

    val_sources: list[SourceSpec] = [
        SourceSpec(path=Path(p), actor_weight=1.0, name=Path(p).name or p)
        for p in args.val_data_dir
    ]
    val_sources.extend(parse_source_spec(spec) for spec in args.val_source)

    model_config = BattleSequenceConfig(
        d_model=args.d_model,
        nhead=args.nhead,
        spatial_layers=args.spatial_layers,
        temporal_layers=args.temporal_layers,
        feedforward_size=args.feedforward_size,
        dropout=args.dropout,
        identity_embedding_size=args.identity_embedding_size,
        gammas=tuple(args.gammas),
        num_value_bins=args.num_value_bins,
        value_min=args.value_min,
        value_max=args.value_max,
        belief_item_buckets=args.belief_item_buckets,
        max_seq_len=args.max_seq_len,
        gradient_checkpointing=args.gradient_checkpointing,
    )
    loss_config = SequenceLossConfig(
        td_lambda=args.td_lambda,
        expectile=args.expectile,
        advantage_temperature=args.advantage_temperature,
        filter_mode=args.filter_mode,
        maximum_advantage_weight=args.maximum_advantage_weight,
        bc_weight=args.bc_weight,
        q_policy_weight=args.q_policy_weight,
        family_aux_weight=args.family_aux_weight,
        family_class_weights=tuple(args.family_class_weights),
        q_loss_weight=args.q_loss_weight,
        v_loss_weight=args.v_loss_weight,
        belief_loss_weight=args.belief_loss_weight,
        preview_loss_weight=args.preview_loss_weight,
        preview_win_weight=args.preview_win_weight,
        preview_loss_outcome_weight=args.preview_loss_outcome_weight,
    )

    report = train_sequence_policy(
        sources=train_sources,
        val_sources=val_sources if val_sources else None,
        output_dir=args.output_dir,
        model_config=model_config,
        loss_config=loss_config,
        epochs=args.epochs,
        critic_warmup_epochs=args.critic_warmup_epochs,
        sequence_length=args.sequence_length,
        burn_in=args.burn_in,
        batch_size=args.batch_size,
        val_batch_size=args.val_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        min_lr_ratio=args.min_lr_ratio,
        grad_clip_norm=args.grad_clip_norm,
        target_ema=args.target_ema,
        dtype=args.dtype,
        device=args.device,
        max_cached_shards=args.max_cached_shards,
        shard_window=args.shard_window,
        num_workers=args.num_workers,
        max_train_trajectories=args.max_train_trajectories,
        max_val_trajectories=args.max_val_trajectories,
        overfit_trajectories=args.overfit_trajectories,
        seed=args.seed,
        log_steps=args.log_steps,
        resume=args.resume,
        init_from=args.init_from,
        overwrite=args.overwrite,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
