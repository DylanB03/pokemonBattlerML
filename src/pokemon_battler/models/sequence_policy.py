from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

from pokemon_battler.core.actions import ACTION_COUNT
from pokemon_battler.core.mechanics_v2 import MECHANICS_IDENTITY_FIELDS
from pokemon_battler.data.compact_cache import (
    ACTION_SPECIFIC_IDENTITY_COUNT,
    ACTION_SPECIFIC_IDENTITY_NAMES,
    ACTION_SPECIFIC_NUMERIC_COUNT,
    STATE_SHARED_IDENTITY_COUNT,
    STATE_SHARED_IDENTITY_NAMES,
    STATE_SHARED_NUMERIC_COUNT,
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
from pokemon_battler.models.interaction_modeling import ACTION_FAMILY_BY_ID

SEQUENCE_POLICY_SCHEMA = "battle-sequence-v1"
SEQUENCE_POLICY_FILENAME = "sequence_policy.safetensors"
SEQUENCE_CONFIG_FILENAME = "sequence_config.json"

DEFAULT_GAMMAS: tuple[float, ...] = (0.9, 0.99, 0.999)
DEFAULT_VALUE_BINS = 51
DEFAULT_VALUE_MIN = -1.2
DEFAULT_VALUE_MAX = 1.2
BELIEF_ITEM_BUCKETS = 512

_DERIVED_GLOBAL_NUMERIC_COUNT = 3
_ROSTER_SLOTS = 12
_SIDE_SLOTS = 6
_TOKENS_PER_TURN = 1 + _ROSTER_SLOTS + 1 + ACTION_COUNT  # 27
_ROLE_COUNT = 9

# Programmatically resolve Pokémon column indices so column order is never hardcoded.
_PLAYER_SIDE_IDX = POKEMON_NUMERIC_NAMES.index("player_side")
_ACTIVE_IDX = POKEMON_NUMERIC_NAMES.index("active")
_FAINTED_IDX = POKEMON_NUMERIC_NAMES.index("fainted")
_TERASTALLIZED_IDX = POKEMON_NUMERIC_NAMES.index("terastallized")

_MECHANICS_NAMESPACE_BY_NAME: dict[str, str] = dict(MECHANICS_IDENTITY_FIELDS)
_GLOBAL_ID_NAMESPACES: tuple[str, ...] = (
    *(namespace for _, namespace in GLOBAL_ID_FIELDS),
    *(_MECHANICS_NAMESPACE_BY_NAME[name] for name in STATE_SHARED_IDENTITY_NAMES),
)
_POKEMON_ID_NAMESPACES: tuple[str, ...] = tuple(
    namespace for _, namespace in POKEMON_ID_FIELDS
)
_HISTORY_ID_NAMESPACES: tuple[str, ...] = tuple(
    namespace for _, namespace in HISTORY_ID_FIELDS
)
_ACTION_CANDIDATE_ID_NAMESPACES: tuple[str, ...] = tuple(
    _MECHANICS_NAMESPACE_BY_NAME[name] for name in ACTION_SPECIFIC_IDENTITY_NAMES
)

# Turn-0 Team Preview strict allowlists (everything else is zeroed to guarantee zero leakage).
_PREVIEW_PLAYER_NUMERIC_KEEP: frozenset[str] = frozenset(
    {
        "present",
        "player_side",
        "item_known",
        "ability_known",
        "base_hp",
        "base_atk",
        "base_def",
        "base_spa",
        "base_spd",
        "base_spe",
        "known_moves_fraction",
        "tera_type_known",
    }
)
_PREVIEW_OPPONENT_NUMERIC_KEEP: frozenset[str] = frozenset(
    {
        "present",
        "player_side",
        "base_hp",
        "base_atk",
        "base_def",
        "base_spa",
        "base_spd",
        "base_spe",
    }
)
_PREVIEW_PLAYER_ID_KEEP: frozenset[str] = frozenset(
    {
        "species",
        "item",
        "ability",
        "type_1",
        "type_2",
        "tera_type",
        "move_1",
        "move_2",
        "move_3",
        "move_4",
    }
)
_PREVIEW_OPPONENT_ID_KEEP: frozenset[str] = frozenset({"species", "type_1", "type_2"})

_STEP_BATCH_KEYS: frozenset[str] = frozenset(
    {
        "global_numeric",
        "global_ids",
        "pokemon_numeric",
        "pokemon_ids",
        "pokemon_mask",
        "state_candidate_numeric",
        "state_candidate_ids",
        "action_candidate_numeric",
        "action_candidate_ids",
        "candidate_mask",
        "candidate_actor_slot",
        "history_numeric",
        "history_ids",
        "history_mask",
        "previous_actions",
        "previous_rewards",
        "sequence_mask",
    }
)


def belief_item_bucket(
    item_ids: torch.Tensor,
    *,
    num_buckets: int = BELIEF_ITEM_BUCKETS,
) -> torch.Tensor:
    """Hash raw item vocabulary IDs into [0, num_buckets - 1], preserving 0 for unknown."""
    if num_buckets < 2:
        raise ValueError(f"num_buckets must be >= 2; got {num_buckets}")
    ids = item_ids.to(dtype=torch.long)
    hashed = ((ids - 1) % (num_buckets - 1)) + 1
    return torch.where(ids == 0, torch.zeros_like(ids), hashed)


@dataclass
class BattleSequenceConfig:
    """Configuration for ``BattleSequencePolicy`` (``battle-sequence-v1``)."""

    d_model: int = 384
    nhead: int = 8
    spatial_layers: int = 4
    temporal_layers: int = 6
    feedforward_size: int = 1536
    dropout: float = 0.1
    identity_embedding_size: int = 16
    gammas: tuple[float, ...] = DEFAULT_GAMMAS
    num_value_bins: int = DEFAULT_VALUE_BINS
    value_min: float = DEFAULT_VALUE_MIN
    value_max: float = DEFAULT_VALUE_MAX
    belief_item_buckets: int = BELIEF_ITEM_BUCKETS
    max_seq_len: int = 256
    gradient_checkpointing: bool = False

    def __post_init__(self) -> None:
        self.gammas = tuple(float(gamma) for gamma in self.gammas)
        if self.d_model <= 0 or self.nhead <= 0:
            raise ValueError("d_model and nhead must be positive")
        if self.d_model % self.nhead != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by nhead ({self.nhead})"
            )
        if (self.d_model // self.nhead) % 2 != 0:
            raise ValueError(
                f"head_dim ({self.d_model // self.nhead}) must be even for RoPE"
            )
        if self.spatial_layers < 1 or self.temporal_layers < 1:
            raise ValueError("spatial_layers and temporal_layers must be >= 1")
        if self.feedforward_size <= 0:
            raise ValueError("feedforward_size must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1); got {self.dropout}")
        if self.identity_embedding_size <= 0:
            raise ValueError("identity_embedding_size must be positive")
        if not self.gammas:
            raise ValueError("gammas must contain at least one discount factor")
        if any(not (0.0 < gamma <= 1.0) for gamma in self.gammas):
            raise ValueError(f"All gammas must lie in (0, 1]; got {self.gammas}")
        if self.num_value_bins < 2:
            raise ValueError(f"num_value_bins must be >= 2; got {self.num_value_bins}")
        if self.value_min >= self.value_max:
            raise ValueError(
                f"value_min ({self.value_min}) must be strictly less than value_max ({self.value_max})"
            )
        if self.belief_item_buckets < 2:
            raise ValueError(
                f"belief_item_buckets must be >= 2; got {self.belief_item_buckets}"
            )
        if self.max_seq_len < 1:
            raise ValueError(f"max_seq_len must be >= 1; got {self.max_seq_len}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SEQUENCE_POLICY_SCHEMA,
            "d_model": int(self.d_model),
            "nhead": int(self.nhead),
            "spatial_layers": int(self.spatial_layers),
            "temporal_layers": int(self.temporal_layers),
            "feedforward_size": int(self.feedforward_size),
            "dropout": float(self.dropout),
            "identity_embedding_size": int(self.identity_embedding_size),
            "gammas": [float(gamma) for gamma in self.gammas],
            "num_value_bins": int(self.num_value_bins),
            "value_min": float(self.value_min),
            "value_max": float(self.value_max),
            "belief_item_buckets": int(self.belief_item_buckets),
            "max_seq_len": int(self.max_seq_len),
            "gradient_checkpointing": bool(self.gradient_checkpointing),
            "vocab_sizes": dict(sorted(INTERACTION_VOCAB_SIZES.items())),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BattleSequenceConfig:
        schema = data.get("schema")
        if schema != SEQUENCE_POLICY_SCHEMA:
            raise ValueError(
                f"Unsupported sequence policy schema {schema!r}; "
                f"expected {SEQUENCE_POLICY_SCHEMA!r}"
            )
        vocab_sizes = data.get("vocab_sizes")
        if vocab_sizes is not None:
            expected = dict(sorted(INTERACTION_VOCAB_SIZES.items()))
            actual = {str(k): int(v) for k, v in dict(vocab_sizes).items()}
            if actual != expected:
                raise ValueError(
                    "Sequence policy checkpoint vocabulary sizes do not match current code: "
                    f"checkpoint={actual}, current={expected}"
                )
        defaults = cls()
        return cls(
            d_model=int(data.get("d_model", defaults.d_model)),
            nhead=int(data.get("nhead", defaults.nhead)),
            spatial_layers=int(data.get("spatial_layers", defaults.spatial_layers)),
            temporal_layers=int(data.get("temporal_layers", defaults.temporal_layers)),
            feedforward_size=int(data.get("feedforward_size", defaults.feedforward_size)),
            dropout=float(data.get("dropout", defaults.dropout)),
            identity_embedding_size=int(
                data.get("identity_embedding_size", defaults.identity_embedding_size)
            ),
            gammas=tuple(float(g) for g in data.get("gammas", defaults.gammas)),
            num_value_bins=int(data.get("num_value_bins", defaults.num_value_bins)),
            value_min=float(data.get("value_min", defaults.value_min)),
            value_max=float(data.get("value_max", defaults.value_max)),
            belief_item_buckets=int(
                data.get("belief_item_buckets", defaults.belief_item_buckets)
            ),
            max_seq_len=int(data.get("max_seq_len", defaults.max_seq_len)),
            gradient_checkpointing=bool(
                data.get("gradient_checkpointing", defaults.gradient_checkpointing)
            ),
        )


def make_value_support(
    num_bins: int,
    value_min: float,
    value_max: float,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Create the evenly spaced 1D support atoms for two-hot distributional critics."""
    if num_bins < 2:
        raise ValueError(f"num_bins must be >= 2; got {num_bins}")
    if value_min >= value_max:
        raise ValueError(f"value_min ({value_min}) must be < value_max ({value_max})")
    return torch.linspace(value_min, value_max, steps=num_bins, device=device, dtype=dtype)


def two_hot_encode(values: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
    """Encode scalar targets into exact-expectation two-hot categorical distributions."""
    if support.ndim != 1 or support.numel() < 2:
        raise ValueError("support must be a 1D tensor with at least 2 bins")
    num_bins = support.shape[0]
    sup = support.to(device=values.device, dtype=torch.float32)
    clamped = torch.clamp(values.to(dtype=torch.float32), min=sup[0], max=sup[-1])
    flat = clamped.reshape(-1).contiguous()
    # right=True maps sup[0] -> 1, sup[i] -> i+1, sup[-1] -> num_bins; subtracting 1
    # and clamping to [0, num_bins - 2] guarantees lower < upper = lower + 1 everywhere.
    lower = (torch.searchsorted(sup, flat, right=True) - 1).clamp(0, num_bins - 2)
    upper = lower + 1
    low_vals = sup[lower]
    high_vals = sup[upper]
    denom = (high_vals - low_vals).clamp_min(1e-12)
    weight_upper = ((flat - low_vals) / denom).clamp(0.0, 1.0)
    weight_lower = 1.0 - weight_upper

    out = torch.zeros((flat.shape[0], num_bins), device=values.device, dtype=torch.float32)
    out.scatter_(1, lower.unsqueeze(1), weight_lower.unsqueeze(1))
    out.scatter_(1, upper.unsqueeze(1), weight_upper.unsqueeze(1))
    return out.reshape(*values.shape, num_bins)


def two_hot_expected_value(logits: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
    """Decode distributional value logits into expected scalar values in float32."""
    sup = support.to(device=logits.device, dtype=torch.float32)
    probs = torch.softmax(logits.float(), dim=-1)
    return (probs * sup).sum(dim=-1)


class _RotaryEmbedding(torch.nn.Module):
    """Exact float32 Rotary Positional Embeddings with dynamic length extension."""

    def __init__(self, head_dim: int, max_seq_len: int = 256, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE requires an even head_dim; got {head_dim}")
        self.head_dim = head_dim
        self.base = float(base)
        self._max_cached = 0
        self._cos_cache: torch.Tensor | None = None
        self._sin_cache: torch.Tensor | None = None
        self._build_cache(max_seq_len, device=torch.device("cpu"))

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        inv_freq = 1.0 / (
            self.base
            ** (
                torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32)
                / self.head_dim
            )
        )
        positions = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        self._cos_cache = freqs.cos()[None, None, :, :]
        self._sin_cache = freqs.sin()[None, None, :, :]
        self._max_cached = seq_len

    def get_cos_sin(
        self,
        start_pos: int,
        seq_len: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        end_pos = start_pos + seq_len
        if (
            self._cos_cache is None
            or self._sin_cache is None
            or self._cos_cache.device != device
            or end_pos > self._max_cached
        ):
            new_len = max(end_pos, self._max_cached * 2 if self._max_cached else end_pos)
            self._build_cache(new_len, device=device)
        assert self._cos_cache is not None and self._sin_cache is not None
        return (
            self._cos_cache[:, :, start_pos:end_pos, :],
            self._sin_cache[:, :, start_pos:end_pos, :],
        )

    @staticmethod
    def apply(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        x_f = x.float()
        x1 = x_f[..., :half]
        x2 = x_f[..., half:]
        rotated = torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
        return rotated.to(dtype=x.dtype)


class _SpatialTransformerBlock(torch.nn.Module):
    """Pre-norm bidirectional within-turn Transformer block using SDPA."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        feedforward_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout = dropout
        self.norm1 = torch.nn.LayerNorm(d_model)
        self.qkv = torch.nn.Linear(d_model, 3 * d_model)
        self.out_proj = torch.nn.Linear(d_model, d_model)
        self.resid_drop = torch.nn.Dropout(dropout)
        self.norm2 = torch.nn.LayerNorm(d_model)
        self.ffn = torch.nn.Sequential(
            torch.nn.Linear(d_model, feedforward_size),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(feedforward_size, d_model),
            torch.nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.norm1(x)
        batch_size, seq_len, d_model = h.shape
        qkv = self.qkv(h).reshape(batch_size, seq_len, 3, self.nhead, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        attn = attn.transpose(1, 2).reshape(batch_size, seq_len, d_model)
        x = x + self.resid_drop(self.out_proj(attn))
        x = x + self.ffn(self.norm2(x))
        return x


class _TemporalTransformerBlock(torch.nn.Module):
    """Pre-norm causal across-turn Transformer block with RoPE and exact KV-cache."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        feedforward_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout = dropout
        self.norm1 = torch.nn.LayerNorm(d_model)
        self.qkv = torch.nn.Linear(d_model, 3 * d_model)
        self.out_proj = torch.nn.Linear(d_model, d_model)
        self.resid_drop = torch.nn.Dropout(dropout)
        self.norm2 = torch.nn.LayerNorm(d_model)
        self.ffn = torch.nn.Sequential(
            torch.nn.Linear(d_model, feedforward_size),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(feedforward_size, d_model),
            torch.nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        h = self.norm1(x)
        batch_size, seq_len, d_model = h.shape
        qkv = self.qkv(h).reshape(batch_size, seq_len, 3, self.nhead, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        q = _RotaryEmbedding.apply(q, cos, sin)
        k = _RotaryEmbedding.apply(k, cos, sin)

        attn_drop = self.dropout if self.training else 0.0
        if past_kv is not None:
            past_k, past_v = past_kv
            past_k = past_k.to(device=k.device, dtype=k.dtype)
            past_v = past_v.to(device=v.device, dtype=v.dtype)
            past_len = past_k.shape[2]
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)
            if seq_len == 1:
                attn = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=None,
                    dropout_p=attn_drop,
                    is_causal=False,
                )
            else:
                total_len = past_len + seq_len
                q_pos = torch.arange(past_len, total_len, device=q.device)[:, None]
                k_pos = torch.arange(total_len, device=q.device)[None, :]
                causal_mask = k_pos <= q_pos
                attn = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=causal_mask,
                    dropout_p=attn_drop,
                    is_causal=False,
                )
        else:
            attn = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=None,
                dropout_p=attn_drop,
                is_causal=True,
            )

        present_kv = (k, v) if use_cache else None
        attn = attn.transpose(1, 2).reshape(batch_size, seq_len, d_model)
        x = x + self.resid_drop(self.out_proj(attn))
        x = x + self.ffn(self.norm2(x))
        return x, present_kv

    def forward_no_cache(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        out, _ = self.forward(x, cos, sin, past_kv=None, use_cache=False)
        return out


def _build_preview_masks() -> tuple[torch.Tensor, torch.Tensor]:
    numeric_mask = torch.zeros((_ROSTER_SLOTS, POKEMON_NUMERIC_COUNT), dtype=torch.bool)
    for idx, name in enumerate(POKEMON_NUMERIC_NAMES):
        if name in _PREVIEW_PLAYER_NUMERIC_KEEP:
            numeric_mask[:_SIDE_SLOTS, idx] = True
        if name in _PREVIEW_OPPONENT_NUMERIC_KEEP:
            numeric_mask[_SIDE_SLOTS:, idx] = True

    id_mask = torch.zeros((_ROSTER_SLOTS, len(POKEMON_ID_FIELDS)), dtype=torch.bool)
    for idx, (name, _) in enumerate(POKEMON_ID_FIELDS):
        if name in _PREVIEW_PLAYER_ID_KEEP:
            id_mask[:_SIDE_SLOTS, idx] = True
        if name in _PREVIEW_OPPONENT_ID_KEEP:
            id_mask[_SIDE_SLOTS:, idx] = True
    return numeric_mask, id_mask


class BattleSequencePolicy(torch.nn.Module):
    """Two-Level Entity + Full-Battle Causal Sequence Transformer (``battle-sequence-v1``)."""

    def __init__(self, config: BattleSequenceConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else BattleSequenceConfig()
        self.schema = SEQUENCE_POLICY_SCHEMA
        d_model = self.config.d_model
        emb_dim = self.config.identity_embedding_size
        num_gammas = len(self.config.gammas)
        num_bins = self.config.num_value_bins

        # Shared namespace embeddings across all token types.
        self.identity_embeddings = torch.nn.ModuleDict(
            {
                f"namespace_{namespace}": torch.nn.Embedding(
                    vocab_size,
                    emb_dim,
                    padding_idx=0,
                )
                for namespace, vocab_size in sorted(INTERACTION_VOCAB_SIZES.items())
            }
        )

        # Within-turn tokenizers (27 permutation-invariant tokens per turn).
        global_numeric_in = (
            GLOBAL_NUMERIC_COUNT
            + _DERIVED_GLOBAL_NUMERIC_COUNT
            + STATE_SHARED_NUMERIC_COUNT
        )
        self.global_numeric_proj = self._numeric_projector(global_numeric_in)
        self.global_categorical_proj = torch.nn.Linear(
            len(_GLOBAL_ID_NAMESPACES) * emb_dim, d_model
        )
        self.pokemon_numeric_proj = self._numeric_projector(POKEMON_NUMERIC_COUNT)
        self.pokemon_categorical_proj = torch.nn.Linear(
            len(_POKEMON_ID_NAMESPACES) * emb_dim, d_model
        )
        self.history_numeric_proj = self._numeric_projector(len(HISTORY_NUMERIC_NAMES))
        self.history_categorical_proj = torch.nn.Linear(
            len(_HISTORY_ID_NAMESPACES) * emb_dim, d_model
        )
        self.candidate_numeric_proj = self._numeric_projector(
            ACTION_SPECIFIC_NUMERIC_COUNT
        )
        self.candidate_categorical_proj = torch.nn.Linear(
            len(_ACTION_CANDIDATE_ID_NAMESPACES) * emb_dim, d_model
        )

        # Roles: 0=global, 1=player_active, 2=player_bench, 3=opp_active, 4=opp_bench,
        #        5=history, 6=move, 7=switch, 8=tera_move
        self.role_embedding = torch.nn.Embedding(_ROLE_COUNT, d_model)
        self.actor_link = torch.nn.Sequential(
            torch.nn.Linear(d_model, d_model),
            torch.nn.GELU(),
            torch.nn.LayerNorm(d_model),
        )

        # Level 1: Within-turn bidirectional Spatial Entity Encoder.
        self.spatial_blocks = torch.nn.ModuleList(
            [
                _SpatialTransformerBlock(
                    d_model=d_model,
                    nhead=self.config.nhead,
                    feedforward_size=self.config.feedforward_size,
                    dropout=self.config.dropout,
                )
                for _ in range(self.config.spatial_layers)
            ]
        )
        self.spatial_norm = torch.nn.LayerNorm(d_model)

        # Level 2: Across-turn causal Temporal Battle-Sequence Encoder with RoPE + KV-cache.
        self.prev_action_emb = torch.nn.Embedding(
            PREVIOUS_ACTION_SENTINEL + 1, d_model
        )
        self.prev_reward_proj = torch.nn.Linear(1, d_model)
        self.rope = _RotaryEmbedding(
            head_dim=d_model // self.config.nhead,
            max_seq_len=self.config.max_seq_len,
        )
        self.temporal_blocks = torch.nn.ModuleList(
            [
                _TemporalTransformerBlock(
                    d_model=d_model,
                    nhead=self.config.nhead,
                    feedforward_size=self.config.feedforward_size,
                    dropout=self.config.dropout,
                )
                for _ in range(self.config.temporal_layers)
            ]
        )
        self.temporal_norm = torch.nn.LayerNorm(d_model)

        # Level 3a: Belief-conditioned candidate fusion + hierarchical policy head.
        self.cand_fuse_mlp = torch.nn.Sequential(
            torch.nn.Linear(3 * d_model, d_model),
            torch.nn.GELU(),
            torch.nn.Dropout(self.config.dropout),
            torch.nn.Linear(d_model, d_model),
        )
        self.cand_fuse_norm = torch.nn.LayerNorm(d_model)
        self.candidate_scorer = torch.nn.Linear(d_model, 1)
        self.family_scorer = torch.nn.Linear(d_model, 3)

        # Level 3b: Twin Multi-Gamma Two-Hot Distributional Critics (Q1, Q2, V).
        critic_out = num_gammas * num_bins
        self.q1_head = torch.nn.Sequential(
            torch.nn.Linear(d_model, d_model),
            torch.nn.GELU(),
            torch.nn.Linear(d_model, critic_out),
        )
        self.q2_head = torch.nn.Sequential(
            torch.nn.Linear(d_model, d_model),
            torch.nn.GELU(),
            torch.nn.Linear(d_model, critic_out),
        )
        self.v_head = torch.nn.Sequential(
            torch.nn.Linear(d_model, d_model),
            torch.nn.GELU(),
            torch.nn.Linear(d_model, critic_out),
        )

        # Level 3c: Belief-conditioned opponent fusion + auxiliary hidden-set belief heads.
        self.opp_fuse_mlp = torch.nn.Sequential(
            torch.nn.Linear(3 * d_model, d_model),
            torch.nn.GELU(),
            torch.nn.Dropout(self.config.dropout),
            torch.nn.Linear(d_model, d_model),
        )
        self.opp_fuse_norm = torch.nn.LayerNorm(d_model)
        self.belief_item_head = torch.nn.Linear(d_model, self.config.belief_item_buckets)
        self.belief_ability_head = torch.nn.Linear(
            d_model, INTERACTION_VOCAB_SIZES["ability"]
        )
        self.belief_tera_head = torch.nn.Linear(
            d_model, INTERACTION_VOCAB_SIZES["type"]
        )
        self.belief_move_head = torch.nn.Linear(
            d_model, INTERACTION_VOCAB_SIZES["move"]
        )

        # Level 3d: Unified Turn-0 Team Preview Head sharing Pokémon tokenizers + spatial encoder.
        self.preview_global_token = torch.nn.Parameter(torch.empty(1, 1, d_model))
        self.preview_scorer = torch.nn.Sequential(
            torch.nn.Linear(3 * d_model, d_model),
            torch.nn.GELU(),
            torch.nn.Linear(d_model, 1),
        )

        # Non-persistent buffers (reconstructed deterministically from config / schema).
        self.register_buffer(
            "value_support",
            make_value_support(
                self.config.num_value_bins,
                self.config.value_min,
                self.config.value_max,
                dtype=torch.float32,
            ),
            persistent=False,
        )
        self.register_buffer(
            "_action_family_by_id",
            ACTION_FAMILY_BY_ID.clone(),
            persistent=False,
        )
        self.register_buffer(
            "_candidate_roles",
            ACTION_FAMILY_BY_ID.clone() + 6,
            persistent=False,
        )
        preview_numeric_mask, preview_id_mask = _build_preview_masks()
        self.register_buffer("_preview_numeric_mask", preview_numeric_mask, persistent=False)
        self.register_buffer("_preview_id_mask", preview_id_mask, persistent=False)

        self._initialize_weights()

    def _numeric_projector(self, in_features: int) -> torch.nn.Sequential:
        return torch.nn.Sequential(
            torch.nn.Linear(in_features, self.config.d_model),
            torch.nn.GELU(),
            torch.nn.LayerNorm(self.config.d_model),
        )

    def _initialize_weights(self) -> None:
        for embedding in self.identity_embeddings.values():
            torch.nn.init.normal_(embedding.weight, mean=0.0, std=0.02)
            if embedding.padding_idx is not None:
                with torch.no_grad():
                    embedding.weight[embedding.padding_idx].zero_()
        torch.nn.init.normal_(self.role_embedding.weight, mean=0.0, std=0.02)
        torch.nn.init.normal_(self.prev_action_emb.weight, mean=0.0, std=0.02)
        torch.nn.init.normal_(self.preview_global_token, mean=0.0, std=0.02)

    def _param_dtype(self) -> torch.dtype:
        return self.role_embedding.weight.dtype

    def _support_fp32(self, device: torch.device) -> torch.Tensor:
        if (
            self.value_support.device == device
            and self.value_support.dtype == torch.float32
        ):
            return self.value_support
        return make_value_support(
            self.config.num_value_bins,
            self.config.value_min,
            self.config.value_max,
            device=device,
            dtype=torch.float32,
        )

    def _embed_fields(
        self,
        ids: torch.Tensor,
        namespaces: Sequence[str],
    ) -> torch.Tensor:
        if ids.shape[-1] != len(namespaces):
            raise ValueError(
                f"Categorical tensor has {ids.shape[-1]} fields; expected {len(namespaces)}"
            )
        return torch.cat(
            [
                self.identity_embeddings[f"namespace_{namespace}"](ids[..., index])
                for index, namespace in enumerate(namespaces)
            ],
            dim=-1,
        )

    def _encode_pokemon_tokens(
        self,
        pokemon_numeric: torch.Tensor,
        pokemon_ids: torch.Tensor,
    ) -> torch.Tensor:
        tokens = self.pokemon_numeric_proj(pokemon_numeric) + self.pokemon_categorical_proj(
            self._embed_fields(pokemon_ids, _POKEMON_ID_NAMESPACES)
        )
        player_side = pokemon_numeric[..., _PLAYER_SIDE_IDX] > 0.5
        active = pokemon_numeric[..., _ACTIVE_IDX] > 0.5
        pokemon_roles = torch.where(
            player_side,
            torch.where(active, 1, 2),
            torch.where(active, 3, 4),
        )
        return tokens + self.role_embedding(pokemon_roles)

    def _run_spatial_encoder(
        self,
        tokens: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        # tokens: [N, L, D], valid_mask: [N, L] bool (True = valid key).
        attn_mask = valid_mask[:, None, None, :]
        x = tokens
        use_ckpt = self.training and self.config.gradient_checkpointing
        for block in self.spatial_blocks:
            if use_ckpt:
                x = torch.utils.checkpoint.checkpoint(
                    block,
                    x,
                    attn_mask,
                    use_reentrant=False,
                )
            else:
                x = block(x, attn_mask)
        return self.spatial_norm(x)

    @staticmethod
    def _family_legal_mask(legal_mask: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            (
                legal_mask[..., :4].any(dim=-1),
                legal_mask[..., 4:9].any(dim=-1),
                legal_mask[..., 9:13].any(dim=-1),
            ),
            dim=-1,
        )

    def _hierarchical_log_probabilities(
        self,
        candidate_scores: torch.Tensor,
        family_logits: torch.Tensor,
        legal_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Hierarchical legal-masked log-probs over moves (0-3), switches (4-8), Tera (9-12)."""
        family_legal = self._family_legal_mask(legal_mask)
        any_legal = family_legal.any(dim=-1, keepdim=True)
        masked_family_logits = family_logits.float().masked_fill(
            ~family_legal, float("-inf")
        )
        safe_family_logits = torch.where(
            any_legal,
            masked_family_logits,
            torch.zeros_like(masked_family_logits),
        )
        family_log_probs = torch.log_softmax(safe_family_logits, dim=-1)
        family_log_probs = torch.where(
            any_legal,
            family_log_probs,
            torch.full_like(family_log_probs, float("-inf")),
        )

        scores_f = candidate_scores.float()
        action_log_probs = torch.full_like(scores_f, float("-inf"))
        family_by_action = self._action_family_by_id
        for family_id in range(3):
            family_actions = family_by_action == family_id
            within_mask = legal_mask & family_actions
            family_has_legal = family_legal[..., family_id : family_id + 1]
            within_scores = scores_f.masked_fill(~within_mask, float("-inf"))
            safe_within_scores = torch.where(
                family_has_legal,
                within_scores,
                torch.zeros_like(within_scores),
            )
            within_log_probs = torch.log_softmax(safe_within_scores, dim=-1)
            values = within_log_probs + family_log_probs[..., family_id : family_id + 1]
            action_log_probs = torch.where(within_mask, values, action_log_probs)

        return action_log_probs, masked_family_logits, family_legal

    def forward(
        self,
        batch: Mapping[str, torch.Tensor],
        *,
        kv_cache: Sequence[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ) -> dict[str, Any]:
        """Run full-battle causal sequence inference or training over ``[B, T, ...]``."""
        dtype = self._param_dtype()
        global_numeric = batch["global_numeric"].to(dtype=dtype)
        if global_numeric.ndim != 3:
            raise ValueError(
                f"global_numeric must have shape [B, T, {GLOBAL_NUMERIC_COUNT}]; "
                f"got {tuple(global_numeric.shape)}"
            )
        batch_size, seq_len, _ = global_numeric.shape
        device = global_numeric.device

        global_ids = batch["global_ids"].to(dtype=torch.long)
        pokemon_numeric = batch["pokemon_numeric"].to(dtype=dtype)
        pokemon_ids = batch["pokemon_ids"].to(dtype=torch.long)
        pokemon_mask = batch["pokemon_mask"].bool()
        state_candidate_numeric = batch["state_candidate_numeric"].to(dtype=dtype)
        state_candidate_ids = batch["state_candidate_ids"].to(dtype=torch.long)
        action_candidate_numeric = batch["action_candidate_numeric"].to(dtype=dtype)
        action_candidate_ids = batch["action_candidate_ids"].to(dtype=torch.long)
        candidate_mask = batch["candidate_mask"].bool()
        actor_slots = batch["candidate_actor_slot"].to(dtype=torch.long)

        history_numeric = batch["history_numeric"].to(dtype=dtype)
        history_ids = batch["history_ids"].to(dtype=torch.long)
        history_mask = batch["history_mask"].bool()
        if history_numeric.ndim == 4:
            latest_history_numeric = history_numeric[..., -1, :]
        elif history_numeric.ndim == 3:
            latest_history_numeric = history_numeric
        else:
            raise ValueError(
                f"history_numeric must be 3D or 4D; got shape {tuple(history_numeric.shape)}"
            )
        if history_ids.ndim == 4:
            latest_history_ids = history_ids[..., -1, :]
        elif history_ids.ndim == 3:
            latest_history_ids = history_ids
        else:
            raise ValueError(
                f"history_ids must be 3D or 4D; got shape {tuple(history_ids.shape)}"
            )
        if history_mask.ndim == 3:
            latest_history_mask = history_mask[..., -1]
        elif history_mask.ndim == 2:
            latest_history_mask = history_mask
        else:
            raise ValueError(
                f"history_mask must be 2D or 3D; got shape {tuple(history_mask.shape)}"
            )

        if "previous_actions" in batch:
            previous_actions = batch["previous_actions"].to(device=device, dtype=torch.long)
        else:
            previous_actions = torch.full(
                (batch_size, seq_len),
                PREVIOUS_ACTION_SENTINEL,
                device=device,
                dtype=torch.long,
            )
        if "previous_rewards" in batch:
            previous_rewards = batch["previous_rewards"].to(device=device, dtype=dtype)
        else:
            previous_rewards = torch.zeros(
                (batch_size, seq_len), device=device, dtype=dtype
            )

        # Derived strategic scalars computed cleanly on the fly (strictly permutation-invariant).
        player_present = pokemon_mask[..., :_SIDE_SLOTS]
        opp_present = pokemon_mask[..., _SIDE_SLOTS:]
        opp_terastallized = (
            (pokemon_numeric[..., _SIDE_SLOTS:, _TERASTALLIZED_IDX] > 0.5) & opp_present
        ).any(dim=-1)
        opponent_can_tera = (~opp_terastallized).to(dtype=dtype)
        player_fainted_fraction = (
            (
                (pokemon_numeric[..., :_SIDE_SLOTS, _FAINTED_IDX] > 0.5) & player_present
            )
            .to(dtype=dtype)
            .sum(dim=-1)
            / float(_SIDE_SLOTS)
        )
        opponent_fainted_fraction = (
            (
                (pokemon_numeric[..., _SIDE_SLOTS:, _FAINTED_IDX] > 0.5) & opp_present
            )
            .to(dtype=dtype)
            .sum(dim=-1)
            / float(_SIDE_SLOTS)
        )
        derived_scalars = torch.stack(
            (opponent_can_tera, player_fainted_fraction, opponent_fainted_fraction),
            dim=-1,
        )

        # Token 0: Global Turn Token.
        global_num_full = torch.cat(
            (global_numeric, derived_scalars, state_candidate_numeric), dim=-1
        )
        global_ids_full = torch.cat((global_ids, state_candidate_ids), dim=-1)
        global_token = (
            self.global_numeric_proj(global_num_full)
            + self.global_categorical_proj(
                self._embed_fields(global_ids_full, _GLOBAL_ID_NAMESPACES)
            )
            + self.role_embedding.weight[0]
        )

        # Tokens 1..12: 12 Pokémon Entity Tokens (no absolute slot positional embedding).
        pokemon_tokens = self._encode_pokemon_tokens(pokemon_numeric, pokemon_ids)

        # Token 13: Latest Transition Event Token.
        history_token = (
            self.history_numeric_proj(latest_history_numeric)
            + self.history_categorical_proj(
                self._embed_fields(latest_history_ids, _HISTORY_ID_NAMESPACES)
            )
            + self.role_embedding.weight[5]
        )

        # Tokens 14..26: 13 Candidate Action Tokens linked to their acting player Pokémon.
        candidate_tokens = (
            self.candidate_numeric_proj(action_candidate_numeric)
            + self.candidate_categorical_proj(
                self._embed_fields(action_candidate_ids, _ACTION_CANDIDATE_ID_NAMESPACES)
            )
            + self.role_embedding(self._candidate_roles)[None, None, :, :]
        )
        safe_slots = actor_slots.clamp(min=0, max=_SIDE_SLOTS - 1)
        actor_tokens = torch.gather(
            pokemon_tokens[..., :_SIDE_SLOTS, :],
            dim=-2,
            index=safe_slots.unsqueeze(-1).expand(-1, -1, -1, self.config.d_model),
        )
        valid_actor = (actor_slots >= 0) & candidate_mask
        actor_tokens = actor_tokens * valid_actor.unsqueeze(-1).to(dtype=actor_tokens.dtype)
        candidate_tokens = candidate_tokens + self.actor_link(actor_tokens)

        # Level 1: Spatial Entity Encoder over [B*T, 27, D].
        turn_tokens = torch.cat(
            (
                global_token.unsqueeze(-2),
                pokemon_tokens,
                history_token.unsqueeze(-2),
                candidate_tokens,
            ),
            dim=-2,
        )
        token_valid_mask = torch.cat(
            (
                torch.ones((batch_size, seq_len, 1), dtype=torch.bool, device=device),
                pokemon_mask,
                latest_history_mask.unsqueeze(-1),
                candidate_mask,
            ),
            dim=-1,
        )
        flat_tokens = turn_tokens.reshape(
            batch_size * seq_len, _TOKENS_PER_TURN, self.config.d_model
        )
        flat_valid = token_valid_mask.reshape(batch_size * seq_len, _TOKENS_PER_TURN)
        spatial_out = self._run_spatial_encoder(flat_tokens, flat_valid).reshape(
            batch_size, seq_len, _TOKENS_PER_TURN, self.config.d_model
        )

        turn_summary = spatial_out[:, :, 0, :]
        opp_tokens = spatial_out[:, :, 1 + _SIDE_SLOTS : 1 + _ROSTER_SLOTS, :]
        cand_tokens = spatial_out[:, :, -ACTION_COUNT:, :]

        # Level 2: Causal Temporal Battle-Sequence Encoder with RoPE + exact KV-cache.
        if kv_cache is not None:
            if len(kv_cache) != self.config.temporal_layers:
                raise ValueError(
                    f"kv_cache length ({len(kv_cache)}) must match temporal_layers "
                    f"({self.config.temporal_layers})"
                )
            past_len = int(kv_cache[0][0].shape[2])
        else:
            past_len = 0

        safe_prev_actions = torch.where(
            previous_actions < 0,
            torch.full_like(previous_actions, PREVIOUS_ACTION_SENTINEL),
            previous_actions,
        ).clamp(0, PREVIOUS_ACTION_SENTINEL)
        temporal_in = (
            turn_summary
            + self.prev_action_emb(safe_prev_actions)
            + self.prev_reward_proj(previous_rewards.unsqueeze(-1))
        )
        cos, sin = self.rope.get_cos_sin(past_len, seq_len, device=device)

        x = temporal_in
        new_kv_cache: list[tuple[torch.Tensor, torch.Tensor]] | None = (
            [] if use_cache else None
        )
        use_temporal_ckpt = (
            self.training
            and self.config.gradient_checkpointing
            and kv_cache is None
            and not use_cache
        )
        for layer_idx, block in enumerate(self.temporal_blocks):
            if use_temporal_ckpt:
                x = torch.utils.checkpoint.checkpoint(
                    block.forward_no_cache,
                    x,
                    cos,
                    sin,
                    use_reentrant=False,
                )
            else:
                past_kv = kv_cache[layer_idx] if kv_cache is not None else None
                x, present_kv = block(
                    x,
                    cos,
                    sin,
                    past_kv=past_kv,
                    use_cache=use_cache,
                )
                if new_kv_cache is not None:
                    assert present_kv is not None
                    new_kv_cache.append(present_kv)
        z = self.temporal_norm(x)

        # Level 3a: Belief-conditioned candidate fusion + hierarchical policy head.
        z_cand = z.unsqueeze(-2).expand_as(cand_tokens)
        cand_fused = self.cand_fuse_norm(
            cand_tokens
            + self.cand_fuse_mlp(
                torch.cat((cand_tokens, z_cand, cand_tokens * z_cand), dim=-1)
            )
        )
        raw_candidate_scores = self.candidate_scorer(cand_fused).squeeze(-1)
        raw_family_logits = self.family_scorer(z)
        action_log_probs, masked_family_logits, family_legal_mask = (
            self._hierarchical_log_probabilities(
                raw_candidate_scores,
                raw_family_logits,
                candidate_mask,
            )
        )
        masked_candidate_scores = raw_candidate_scores.float().masked_fill(
            ~candidate_mask, float("-inf")
        )

        # Level 3b: Twin Multi-Gamma Distributional Two-Hot Critics (Q1, Q2, V).
        num_gammas = len(self.config.gammas)
        num_bins = self.config.num_value_bins
        support = self._support_fp32(device)

        q1_logits = self.q1_head(cand_fused).reshape(
            batch_size, seq_len, ACTION_COUNT, num_gammas, num_bins
        )
        q2_logits = self.q2_head(cand_fused).reshape(
            batch_size, seq_len, ACTION_COUNT, num_gammas, num_bins
        )
        v_logits = self.v_head(z).reshape(batch_size, seq_len, num_gammas, num_bins)

        illegal_q_mask = ~candidate_mask.unsqueeze(-1)
        q1_values = two_hot_expected_value(q1_logits, support).masked_fill(
            illegal_q_mask, float("-inf")
        )
        q2_values = two_hot_expected_value(q2_logits, support).masked_fill(
            illegal_q_mask, float("-inf")
        )
        v_values = two_hot_expected_value(v_logits, support)

        # Level 3c: Auxiliary hidden-set belief heads on belief-fused opponent tokens.
        z_opp = z.unsqueeze(-2).expand_as(opp_tokens)
        opp_fused = self.opp_fuse_norm(
            opp_tokens
            + self.opp_fuse_mlp(
                torch.cat((opp_tokens, z_opp, opp_tokens * z_opp), dim=-1)
            )
        )
        belief_item_logits = self.belief_item_head(opp_fused)
        belief_ability_logits = self.belief_ability_head(opp_fused)
        belief_tera_logits = self.belief_tera_head(opp_fused)
        belief_move_logits = self.belief_move_head(opp_fused)

        outputs: dict[str, Any] = {
            "action_log_probs": action_log_probs,
            "candidate_scores": masked_candidate_scores,
            "family_logits": masked_family_logits,
            "family_legal_mask": family_legal_mask,
            "q1_logits": q1_logits,
            "q2_logits": q2_logits,
            "v_logits": v_logits,
            "q1_values": q1_values,
            "q2_values": q2_values,
            "v_values": v_values,
            "belief_item_logits": belief_item_logits,
            "belief_ability_logits": belief_ability_logits,
            "belief_tera_logits": belief_tera_logits,
            "belief_move_logits": belief_move_logits,
            "turn_summary": turn_summary,
            "belief_state": z,
        }
        if use_cache:
            outputs["kv_cache"] = new_kv_cache
        return outputs

    def step(
        self,
        turn_batch: Mapping[str, torch.Tensor],
        *,
        kv_cache: Sequence[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> dict[str, Any]:
        """Run a single battle turn ``[B, ...]`` with KV-caching; returns ``[B, ...]`` + ``kv_cache``."""
        seq_batch = {
            key: value.unsqueeze(1)
            for key, value in turn_batch.items()
            if key in _STEP_BATCH_KEYS
        }
        outputs = self.forward(seq_batch, kv_cache=kv_cache, use_cache=True)
        result: dict[str, Any] = {}
        for key, value in outputs.items():
            if key == "kv_cache":
                result[key] = value
            else:
                result[key] = value.squeeze(1)
        return result

    def predict_team_preview(
        self,
        pokemon_numeric: torch.Tensor,
        pokemon_ids: torch.Tensor,
        pokemon_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Predict Turn-0 lead logits ``[B, 6]`` with strict zero-leakage field masking."""
        if pokemon_numeric.ndim != 3 or pokemon_numeric.shape[1:] != (
            _ROSTER_SLOTS,
            POKEMON_NUMERIC_COUNT,
        ):
            raise ValueError(
                f"pokemon_numeric must have shape [B, {_ROSTER_SLOTS}, {POKEMON_NUMERIC_COUNT}]; "
                f"got {tuple(pokemon_numeric.shape)}"
            )
        if pokemon_ids.ndim != 3 or pokemon_ids.shape[1:] != (
            _ROSTER_SLOTS,
            len(POKEMON_ID_FIELDS),
        ):
            raise ValueError(
                f"pokemon_ids must have shape [B, {_ROSTER_SLOTS}, {len(POKEMON_ID_FIELDS)}]; "
                f"got {tuple(pokemon_ids.shape)}"
            )
        if pokemon_mask.ndim != 2 or pokemon_mask.shape[1] != _ROSTER_SLOTS:
            raise ValueError(
                f"pokemon_mask must have shape [B, {_ROSTER_SLOTS}]; "
                f"got {tuple(pokemon_mask.shape)}"
            )

        dtype = self._param_dtype()
        device = pokemon_numeric.device
        batch_size = pokemon_numeric.shape[0]
        mask_bool = pokemon_mask.bool()

        # Strictly zero every private/battle-only opponent field AND all battle-only player fields
        # (including `active`, boosts, matchup features, status, effects) before tokenization.
        num_keep = mask_bool.unsqueeze(-1) & self._preview_numeric_mask.unsqueeze(0)
        id_keep = mask_bool.unsqueeze(-1) & self._preview_id_mask.unsqueeze(0)
        zero_num = torch.zeros((), device=device, dtype=dtype)
        zero_id = torch.zeros((), device=device, dtype=torch.long)

        clean_numeric = torch.where(num_keep, pokemon_numeric.to(dtype=dtype), zero_num)
        clean_ids = torch.where(id_keep, pokemon_ids.to(dtype=torch.long), zero_id)

        pokemon_tokens = self._encode_pokemon_tokens(clean_numeric, clean_ids)
        global_token = self.preview_global_token.expand(batch_size, 1, -1)
        tokens = torch.cat((global_token, pokemon_tokens), dim=1)  # [B, 13, D]
        valid_mask = torch.cat(
            (torch.ones((batch_size, 1), dtype=torch.bool, device=device), mask_bool),
            dim=1,
        )
        encoded = self._run_spatial_encoder(tokens, valid_mask)
        preview_global = encoded[:, 0, :]
        own_tokens = encoded[:, 1 : 1 + _SIDE_SLOTS, :]
        global_exp = preview_global.unsqueeze(1).expand_as(own_tokens)
        logits = self.preview_scorer(
            torch.cat((own_tokens, global_exp, own_tokens * global_exp), dim=-1)
        ).squeeze(-1)
        return logits.float().masked_fill(~mask_bool[:, :_SIDE_SLOTS], float("-inf"))


def has_sequence_policy(checkpoint: str | Path | None) -> bool:
    """Return True if ``checkpoint`` contains a saved ``battle-sequence-v1`` policy."""
    if not checkpoint:
        return False
    root = Path(checkpoint)
    return (
        (root / SEQUENCE_POLICY_FILENAME).is_file()
        and (root / SEQUENCE_CONFIG_FILENAME).is_file()
    )


def save_sequence_policy(
    model: BattleSequencePolicy,
    output_dir: str | Path,
) -> None:
    """Atomically save ``BattleSequencePolicy`` config JSON and safetensors weights."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)

    config_path = root / SEQUENCE_CONFIG_FILENAME
    config_partial = config_path.with_name(config_path.name + ".partial")
    config_payload = json.dumps(model.config.to_dict(), indent=2, sort_keys=True) + "\n"
    try:
        config_partial.write_text(config_payload, encoding="utf-8")
        os.replace(config_partial, config_path)
    except BaseException:
        if config_partial.exists():
            config_partial.unlink()
        raise

    weights_path = root / SEQUENCE_POLICY_FILENAME
    weights_partial = weights_path.with_name(weights_path.name + ".partial")
    state = {
        key: value.detach().cpu().contiguous()
        for key, value in model.state_dict().items()
    }
    try:
        save_safetensors(state, weights_partial)
        os.replace(weights_partial, weights_path)
    except BaseException:
        if weights_partial.exists():
            weights_partial.unlink()
        raise


def load_sequence_policy(
    checkpoint: str | Path,
    device: torch.device | str,
) -> BattleSequencePolicy:
    """Load a saved ``BattleSequencePolicy`` checkpoint onto ``device``."""
    root = Path(checkpoint)
    config_path = root / SEQUENCE_CONFIG_FILENAME
    weights_path = root / SEQUENCE_POLICY_FILENAME
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing sequence policy config: {config_path}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing sequence policy weights: {weights_path}")

    target_device = torch.device(device)
    raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    config = BattleSequenceConfig.from_dict(raw_config)
    model = BattleSequencePolicy(config).to(target_device)
    state = load_safetensors(weights_path, device=str(target_device))
    model.load_state_dict(state, strict=True)
    return model
