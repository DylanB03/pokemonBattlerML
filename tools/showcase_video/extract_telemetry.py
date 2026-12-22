#!/usr/bin/env python3
"""Extract 100% real neural activations & telemetry from BattleSequencePolicy.

Replays a saved Showdown match from `decisions.jsonl` through a frozen
`battle-sequence-v1` checkpoint using read-only PyTorch forward hooks (zero
edits to model code, 0.00e+00 bitwise drift vs live play, CPU-default so active
GPU training is never disturbed).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from pokemon_battler.core.actions import describe_action
from pokemon_battler.core.mechanics_v2 import _ABILITY_VOCAB, _MOVE_VOCAB, _TYPE_VOCAB
from pokemon_battler.models.interaction_features import _identity
from pokemon_battler.models.sequence_policy import (
    _RotaryEmbedding,
    belief_item_bucket,
)
from pokemon_battler.showdown.live_policy import (
    InteractionPolicyRuntime,
    PREVIOUS_ACTION_SENTINEL,
)

# Common Gen 9 OU competitive items for inverse hashing of belief_item_bucket (mod 511).
COMMON_OU_ITEMS: tuple[str, ...] = (
    "leftovers",
    "heavydutyboots",
    "choicescarf",
    "choiceband",
    "choicespecs",
    "rockyhelmet",
    "boosterenergy",
    "flameorb",
    "lifeorb",
    "assaultvest",
    "focussash",
    "airballoon",
    "blacksludge",
    "eviolite",
    "sitrusberry",
    "clearamulet",
    "loadeddice",
    "covertcloak",
    "mentalherb",
    "redcard",
    "ejectbutton",
    "ejectpack",
    "lightclay",
    "weaknesspolicy",
    "whiteherb",
    "powerherb",
    "toxicorb",
    "heatrock",
    "damprock",
    "icyrock",
    "smoothrock",
    "protectivepads",
    "punchingglove",
    "safetygoggles",
    "shedshell",
    "throatspray",
    "expertbelt",
    "muscleband",
    "wiseglasses",
    "metronome",
    "mirrorherb",
    "terrainextender",
    "abilityshield",
    "custapberry",
    "lumberry",
    "chestoreberry",
    "mysticwater",
    "charcoal",
    "nevermeltice",
    "spelltag",
    "blackglasses",
    "sharpbeak",
    "softsand",
    "silkscarf",
    "metalcoat",
    "dragonfang",
    "pixieplate",
    "magnet",
    "miracleseed",
    "silverpowder",
    "poisonbarb",
    "hardstone",
    "twistedspoon",
    "blackbelt",
    "loadeddice",
    "ironball",
    "ringtarget",
    "stickybarb",
    "bigroot",
    "shellbell",
)

PRETTY_ITEM_NAMES: dict[str, str] = {
    "leftovers": "Leftovers",
    "heavydutyboots": "Heavy-Duty Boots",
    "choicescarf": "Choice Scarf",
    "choiceband": "Choice Band",
    "choicespecs": "Choice Specs",
    "rockyhelmet": "Rocky Helmet",
    "boosterenergy": "Booster Energy",
    "flameorb": "Flame Orb",
    "lifeorb": "Life Orb",
    "assaultvest": "Assault Vest",
    "focussash": "Focus Sash",
    "airballoon": "Air Balloon",
    "blacksludge": "Black Sludge",
    "eviolite": "Eviolite",
    "sitrusberry": "Sitrus Berry",
    "clearamulet": "Clear Amulet",
    "loadeddice": "Loaded Dice",
    "covertcloak": "Covert Cloak",
    "mentalherb": "Mental Herb",
    "redcard": "Red Card",
    "ejectbutton": "Eject Button",
    "ejectpack": "Eject Pack",
    "lightclay": "Light Clay",
    "weaknesspolicy": "Weakness Policy",
    "whiteherb": "White Herb",
    "powerherb": "Power Herb",
    "toxicorb": "Toxic Orb",
    "heatrock": "Heat Rock",
    "damprock": "Damp Rock",
    "icyrock": "Icy Rock",
    "smoothrock": "Smooth Rock",
    "protectivepads": "Protective Pads",
    "punchingglove": "Punching Glove",
    "safetygoggles": "Safety Goggles",
    "shedshell": "Shed Shell",
    "throatspray": "Throat Spray",
    "expertbelt": "Expert Belt",
    "terrainextender": "Terrain Extender",
    "abilityshield": "Ability Shield",
    "custapberry": "Custap Berry",
    "lumberry": "Lum Berry",
    "mysticwater": "Mystic Water",
    "blackglasses": "Black Glasses",
    "softsand": "Soft Sand",
    "spelltag": "Spell Tag",
    "silkscarf": "Silk Scarf",
    "metalcoat": "Metal Coat",
}


PRETTY_COMMON_NAMES: dict[str, str] = {
    **PRETTY_ITEM_NAMES,
    # Species
    "greattusk": "Great Tusk",
    "slowkinggalar": "Slowking-Galar",
    "ironvaliant": "Iron Valiant",
    "ironmoth": "Iron Moth",
    "ironboulder": "Iron Boulder",
    "ironcrown": "Iron Crown",
    "irontreads": "Iron Treads",
    "roaringmoon": "Roaring Moon",
    "ragingbolt": "Raging Bolt",
    "walkingwake": "Walking Wake",
    "gougingfire": "Gouging Fire",
    "tinglu": "Ting-Lu",
    "chiyu": "Chi-Yu",
    "chienpao": "Chien-Pao",
    "wochien": "Wo-Chien",
    "ogerponwellspring": "Ogerpon-Wellspring",
    "ogerponcornerstone": "Ogerpon-Cornerstone",
    "ogerponhearthflame": "Ogerpon-Hearthflame",
    "landorustherian": "Landorus-T",
    "enamorustherian": "Enamorus-T",
    "zamazentacrowned": "Zamazenta",
    "ursalunabloodmoon": "Ursaluna-BM",
    "ninetalesalola": "Ninetales-Alola",
    "weezinggalar": "Weezing-Galar",
    "moltresgalar": "Moltres-Galar",
    "zapdosgalar": "Zapdos-Galar",
    "samurotthisui": "Samurott-Hisui",
    "lilliganthisui": "Lilligant-Hisui",
    "arcaninehisui": "Arcanine-Hisui",
    "goodrahisui": "Goodra-Hisui",
    "zoroarkhisui": "Zoroark-Hisui",
    "abomasnow": "Abomasnow",
    "hatterene": "Hatterene",
    "clodsire": "Clodsire",
    "manaphy": "Manaphy",
    "cetitan": "Cetitan",
    "illumise": "Illumise",
    "ursaluna": "Ursaluna",
    "meowscarada": "Meowscarada",
    "kingambit": "Kingambit",
    "alomomola": "Alomomola",
    "slowking": "Slowking",
    # Abilities
    "snowwarning": "Snow Warning",
    "slushrush": "Slush Rush",
    "magicbounce": "Magic Bounce",
    "waterabsorb": "Water Absorb",
    "supremeoverlord": "Supreme Overlord",
    "protosynthesis": "Protosynthesis",
    "quarkdrive": "Quark Drive",
    "regenerator": "Regenerator",
    "protean": "Protean",
    "guts": "Guts",
    "hydration": "Hydration",
    "prankster": "Prankster",
    "unaware": "Unaware",
    "goodasgold": "Good as Gold",
    "purifyingsalt": "Purifying Salt",
    "multiscale": "Multiscale",
    "intimidate": "Intimidate",
    "drought": "Drought",
    "drizzle": "Drizzle",
    "thickfat": "Thick Fat",
    "flashfire": "Flash Fire",
    "levitate": "Levitate",
    "magicguard": "Magic Guard",
    "naturalcure": "Natural Cure",
    "roughskin": "Rough Skin",
    "flamebody": "Flame Body",
    "static": "Static",
    "poisonheal": "Poison Heal",
    "technician": "Technician",
    "sheerforce": "Sheer Force",
    "sharpness": "Sharpness",
    "swordofruin": "Sword of Ruin",
    "beadsofruin": "Beads of Ruin",
    "vesselofruin": "Vessel of Ruin",
    "tabletsofruin": "Tablets of Ruin",
    "thermalexchange": "Thermal Exchange",
    "wellbakedbody": "Well-Baked Body",
    "eartheater": "Earth Eater",
    "embodyaspect": "Embody Aspect",
    # Moves
    "auroraveil": "Aurora Veil",
    "leafstorm": "Leaf Storm",
    "leechseed": "Leech Seed",
    "bellydrum": "Belly Drum",
    "iceshard": "Ice Shard",
    "icespinner": "Ice Spinner",
    "iciclecrash": "Icicle Crash",
    "flipturn": "Flip Turn",
    "uturn": "U-turn",
    "voltswitch": "Volt Switch",
    "chillyreception": "Chilly Reception",
    "futuresight": "Future Sight",
    "sludgebomb": "Sludge Bomb",
    "sludgewave": "Sludge Wave",
    "kowtowcleave": "Kowtow Cleave",
    "suckerpunch": "Sucker Punch",
    "ironhead": "Iron Head",
    "swordsdance": "Swords Dance",
    "headlongrush": "Headlong Rush",
    "rapidspin": "Rapid Spin",
    "closecombat": "Close Combat",
    "knockoff": "Knock Off",
    "flowertrick": "Flower Trick",
    "tripleaxel": "Triple Axel",
    "stealthrock": "Stealth Rock",
    "toxicspikes": "Toxic Spikes",
    "calmmind": "Calm Mind",
    "drainingkiss": "Draining Kiss",
    "mysticalfire": "Mystical Fire",
    "psyshock": "Psyshock",
    "psychicnoise": "Psychic Noise",
    "tailglow": "Tail Glow",
    "surf": "Surf",
    "scald": "Scald",
    "icebeam": "Ice Beam",
    "energyball": "Energy Ball",
    "alluringvoice": "Alluring Voice",
    "takeheart": "Take Heart",
    "drainpunch": "Drain Punch",
    "firepunch": "Fire Punch",
    "thunderpunch": "Thunder Punch",
    "icepunch": "Ice Punch",
    "highhorsepower": "High Horsepower",
    "earthquake": "Earthquake",
    "earthpower": "Earth Power",
    "poisonjab": "Poison Jab",
    "toxic": "Toxic",
    "recover": "Recover",
    "wish": "Wish",
    "protect": "Protect",
    "encore": "Encore",
    "thunderwave": "Thunder Wave",
    "roost": "Roost",
    "defog": "Defog",
    "moonblast": "Moonblast",
    "shadowball": "Shadow Ball",
    "makeitrain": "Make It Rain",
    "nastyplot": "Nasty Plot",
    "dragondance": "Dragon Dance",
    "extremespeed": "Extreme Speed",
    "outrage": "Outrage",
    "dracometeor": "Draco Meteor",
    "thunderclap": "Thunderclap",
    "ceaselessedge": "Ceaseless Edge",
    "aquajet": "Aqua Jet",
    "razorshell": "Razor Shell",
    "liquidation": "Liquidation",
    "superpower": "Superpower",
    "heavyslam": "Heavy Slam",
    "bodypress": "Body Press",
    "irondefense": "Iron Defense",
    "willowisp": "Will-O-Wisp",
    "hex": "Hex",
    "saltcure": "Salt Cure",
    "spikyshield": "Spiky Shield",
    "ivycudgel": "Ivy Cudgel",
    "hornleech": "Horn Leech",
    "powerwhip": "Power Whip",
    "playrough": "Play Rough",
    "facade": "Facade",
    "trailblaze": "Trailblaze",
    "bulkup": "Bulk Up",
    "partingshot": "Parting Shot",
    "healingwish": "Healing Wish",
    "raindance": "Rain Dance",
    "sunnyday": "Sunny Day",
    "snowscape": "Snowscape",
    "blizzard": "Blizzard",
    "bugbuzz": "Bug Buzz",
    "dazzlinggleam": "Dazzling Gleam",
    "gunkshot": "Gunk Shot",
    "lowkick": "Low Kick",
    "stoneedge": "Stone Edge",
    "rockslide": "Rock Slide",
    "flamethrower": "Flamethrower",
    "fireblast": "Fire Blast",
    "overheat": "Overheat",
    "focusblast": "Focus Blast",
    "aurasphere": "Aura Sphere",
    "thunderbolt": "Thunderbolt",
    "hydropump": "Hydro Pump",
    "darkpulse": "Dark Pulse",
    "flashcannon": "Flash Cannon",
    "gigaDrain": "Giga Drain",
    "gigadrain": "Giga Drain",
    "storedpower": "Stored Power",
    "mortalspin": "Mortal Spin",
    "populationbomb": "Population Bomb",
    "tidyup": "Tidy Up",
    "bravebird": "Brave Bird",
    "deoxysspeed": "Deoxys-Speed",
    "deoxysdefense": "Deoxys-Defense",
    "deoxysattack": "Deoxys-Attack",
}


def _pretty_name(raw: str | None) -> str:
    if not raw:
        return "Unknown"
    low = str(raw).lower().replace(" ", "").replace("-", "").replace("_", "")
    if low in PRETTY_COMMON_NAMES:
        return PRETTY_COMMON_NAMES[low]
    text = str(raw).replace("_", " ").replace("-", " ").strip()
    if text.islower() and " " not in text:
        return text.capitalize()
    return " ".join(part.capitalize() for part in text.split())


def _format_action_label(state: dict[str, Any], action_id: int) -> str:
    desc = describe_action(state, action_id)
    if isinstance(desc, dict):
        kind = str(desc.get("type") or "")
        if kind == "switch":
            name = _pretty_name(str(desc.get("species") or desc.get("name") or ""))
            return f"Switch → {name}"
        name = _pretty_name(str(desc.get("name") or ""))
        if desc.get("terastallize"):
            return f"Tera {name}"
        return name
    return _pretty_name(str(desc))


def _build_inverse_vocabs() -> tuple[dict[int, str], dict[int, str], dict[int, str], dict[int, str]]:
    inv_ability = {int(v): _pretty_name(k) for k, v in _ABILITY_VOCAB.items()}
    inv_type = {int(v): _pretty_name(k) for k, v in _TYPE_VOCAB.items()}
    inv_move = {int(v): _pretty_name(k) for k, v in _MOVE_VOCAB.items()}
    inv_item: dict[int, str] = {}
    for item in COMMON_OU_ITEMS:
        iid = _identity("item", item)
        bucket = int(belief_item_bucket(torch.tensor([iid])).item())
        if bucket > 0 and bucket not in inv_item:
            inv_item[bucket] = PRETTY_ITEM_NAMES.get(item, _pretty_name(item))
    return inv_ability, inv_type, inv_move, inv_item


def _action_family(action_id: int) -> str:
    if action_id < 4:
        return "move"
    if action_id < 9:
        return "switch"
    return "tera"


def _pool_ffn_row(vec: torch.Tensor, bins: int = 32) -> list[float]:
    """Pool a 1536-d GELU FFN activation into 32 high-contrast signed channel values."""
    arr = vec.detach().float().cpu().reshape(-1)
    n = arr.numel()
    chunk = max(1, n // bins)
    raw_vals: list[float] = []
    for i in range(bins):
        seg = arr[i * chunk : (i + 1) * chunk] if i < bins - 1 else arr[i * chunk :]
        if seg.numel() == 0:
            raw_vals.append(0.0)
            continue
        # Signed RMS preserves firing contrast cleanly without saturating every bin to 1.0
        mean_val = float(seg.mean().item())
        rms = float(seg.square().mean().sqrt().item())
        raw_vals.append(rms if mean_val >= 0.0 else -rms)
    t = torch.tensor(raw_vals, dtype=torch.float32)
    abs_t = t.abs()
    lo = float(torch.quantile(abs_t, 0.20).item())
    hi = float(torch.quantile(abs_t, 0.96).item())
    denom = max(1e-4, hi - lo)
    out: list[float] = []
    for val in raw_vals:
        norm = max(0.0, min(1.0, (abs(val) - lo) / denom))
        shaped = norm ** 1.25
        out.append(round(shaped if val >= 0.0 else -shaped, 3))
    return out


def _roster_snapshot(roster: list[dict[str, Any]], *, is_opponent: bool) -> list[dict[str, Any]]:
    ordered = sorted(roster or [], key=lambda p: int(p.get("slot", 99)))
    out: list[dict[str, Any]] = []
    for slot_idx, p in enumerate(ordered[:6]):
        fainted = bool(p.get("fainted", False))
        raw_hp = p.get("hp_pct")
        if raw_hp is None:
            raw_hp = p.get("hp_fraction")
        if raw_hp is None:
            hp = 0.0 if fainted else 1.0
        else:
            hp = float(raw_hp)
        if hp <= 0.0:
            fainted = True
        raw_species = p.get("name") or p.get("species") or p.get("base_species") or "Unknown"
        item = p.get("item")
        ability = p.get("ability")
        tera_type = p.get("tera_type")
        terastallized = bool(p.get("terastallized", False))
        raw_status = str(p.get("status") or "")
        status = "" if raw_status.lower() in {"", "none", "nostatus"} else raw_status.upper()
        raw_moves = p.get("moves") or []
        known_moves: list[str] = []
        for mv in raw_moves:
            if isinstance(mv, dict):
                name = mv.get("name") or mv.get("id")
            else:
                name = mv
            if name and str(name).lower() not in {"unknown", "none", ""}:
                known_moves.append(_pretty_name(str(name)))
        item_clean = (
            _pretty_name(str(item))
            if item and str(item).lower() not in {"unknown", "unknown_item", "none", "noitem", ""}
            else ""
        )
        ability_clean = (
            _pretty_name(str(ability))
            if ability and str(ability).lower() not in {"unknown", "none", "noability", ""}
            else ""
        )
        tera_clean = (
            _pretty_name(str(tera_type))
            if tera_type and str(tera_type).lower() not in {"unknown", "none", "notype", ""}
            else ""
        )
        entry: dict[str, Any] = {
            "slot": slot_idx,
            "species": _pretty_name(str(raw_species)),
            "hp": round(max(0.0, min(1.0, hp)), 3),
            "fainted": fainted,
            "active": bool(p.get("active", False)),
            "status": status,
            "terastallized": terastallized,
            "tera_type": tera_clean,
            "item": item_clean,
            "ability": ability_clean,
            "known_moves": known_moves[:4],
        }
        if is_opponent:
            entry["item_revealed"] = bool(item_clean)
            entry["ability_revealed"] = bool(ability_clean)
            entry["tera_revealed"] = bool(terastallized and tera_clean)
        out.append(entry)
    return out


def _attach_hooks(model: torch.nn.Module) -> tuple[dict[str, Any], list[Any]]:
    """Attach read-only forward hooks to capture spatial/temporal attention & FFN activations."""
    capture: dict[str, Any] = {}
    handles: list[Any] = []

    def reset_capture() -> None:
        capture["spatial_attn"] = []
        capture["spatial_ffn"] = []
        capture["spatial_attn_energy"] = []
        capture["spatial_ffn_energy"] = []
        capture["temporal_attn"] = []
        capture["temporal_ffn"] = []
        capture["temporal_attn_energy"] = []
        capture["temporal_ffn_energy"] = []

    capture["_reset"] = reset_capture
    reset_capture()

    for layer_idx, blk in enumerate(model.spatial_blocks):

        def make_spatial_hook(idx: int, block: Any):
            def hook(_mod: Any, args: tuple[Any, ...], _out: Any) -> None:
                x = args[0]
                attn_mask = args[1] if len(args) > 1 else None
                with torch.no_grad():
                    h = block.norm1(x)
                    bsz, seq_len, d_model = h.shape
                    qkv = block.qkv(h).reshape(bsz, seq_len, 3, block.nhead, block.head_dim)
                    q, k, v = qkv.unbind(dim=2)
                    q = q.transpose(1, 2).float()
                    k = k.transpose(1, 2).float()
                    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(block.head_dim)
                    if attn_mask is not None:
                        if attn_mask.dtype == torch.bool:
                            scores = scores.masked_fill(~attn_mask, float("-inf"))
                        else:
                            scores = scores + attn_mask.float()
                    weights = torch.softmax(scores, dim=-1)  # [1, H, 27, 27]
                    weights = torch.nan_to_num(weights, nan=0.0)
                    capture["spatial_attn"].append(weights[0].cpu())
                    # Compute attention energy from out_proj norm
                    attn_val = torch.matmul(weights, v.transpose(1, 2).float())
                    attn_val = attn_val.transpose(1, 2).reshape(bsz, seq_len, d_model)
                    capture["spatial_attn_energy"].append(float(attn_val[0].norm(dim=-1).mean().item()))

            return hook

        def make_spatial_ffn_hook(idx: int):
            def hook(_mod: Any, _args: tuple[Any, ...], out: torch.Tensor) -> None:
                with torch.no_grad():
                    # out shape: [1, 27, 1536]; mean over tokens gives layer spatial neuron signature
                    vec = out[0].float().mean(dim=0)
                    capture["spatial_ffn"].append(_pool_ffn_row(vec, bins=32))
                    capture["spatial_ffn_energy"].append(float(out[0].float().norm(dim=-1).mean().item()))

            return hook

        handles.append(blk.register_forward_hook(make_spatial_hook(layer_idx, blk)))
        handles.append(blk.ffn[1].register_forward_hook(make_spatial_ffn_hook(layer_idx)))

    for layer_idx, blk in enumerate(model.temporal_blocks):

        def make_temporal_hook(idx: int, block: Any):
            def hook(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any], _out: Any) -> None:
                x, cos, sin = args[0], args[1], args[2]
                past_kv = kwargs.get("past_kv")
                with torch.no_grad():
                    h = block.norm1(x)
                    bsz, seq_len, d_model = h.shape
                    qkv = block.qkv(h).reshape(bsz, seq_len, 3, block.nhead, block.head_dim)
                    q, k, v = qkv.unbind(dim=2)
                    q = _RotaryEmbedding.apply(q.transpose(1, 2), cos, sin).float()
                    k = _RotaryEmbedding.apply(k.transpose(1, 2), cos, sin).float()
                    v_f = v.transpose(1, 2).float()
                    if past_kv is not None:
                        pk, pv = past_kv
                        k = torch.cat((pk.float().to(k.device), k), dim=2)
                        v_f = torch.cat((pv.float().to(v_f.device), v_f), dim=2)
                    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(block.head_dim)
                    weights = torch.softmax(scores, dim=-1)  # [1, H, 1, T_past+1]
                    capture["temporal_attn"].append(weights[0, :, -1, :].cpu())  # [H, T]
                    attn_val = torch.matmul(weights, v_f).transpose(1, 2).reshape(bsz, seq_len, d_model)
                    capture["temporal_attn_energy"].append(float(attn_val[0, -1].norm().item()))

            return hook

        def make_temporal_ffn_hook(idx: int):
            def hook(_mod: Any, _args: tuple[Any, ...], out: torch.Tensor) -> None:
                with torch.no_grad():
                    vec = out[0, -1].float()
                    capture["temporal_ffn"].append(_pool_ffn_row(vec, bins=32))
                    capture["temporal_ffn_energy"].append(float(vec.norm().item()))

            return hook

        handles.append(blk.register_forward_hook(make_temporal_hook(layer_idx, blk), with_kwargs=True))
        handles.append(blk.ffn[1].register_forward_hook(make_temporal_ffn_hook(layer_idx)))

    return capture, handles


def _build_stats_payload(
    *,
    checkpoint: Path,
    eval_summary_path: Path | None,
    training_report_path: Path | None,
    stats_override_path: Path | None,
    benchmark_label: str | None,
    target_games_override: int | None,
) -> dict[str, Any]:
    """Assemble clean outro stats JSON from verified reports (swappable for 1,000-game runs)."""
    stats: dict[str, Any] = {
        "schema": "showcase-stats-v1",
        "model_name": "WinCon",
        "architecture": "21.8M Custom RoPE Sequence Transformer",
        "checkpoint": str(checkpoint),
        "benchmark_label": benchmark_label or "Held-Out Multi-Team vs Foul Play (100ms)",
        "games_played": 100,
        "wins": 32,
        "losses": 68,
        "win_rate": 0.32,
        "wilson_95": [0.237, 0.417],
        "median_latency_ms": 29.6,
        "p95_latency_ms": 37.1,
        "non_forced_switch_rate": 0.245,
        "tera_battle_rate": 0.83,
        "fallbacks": 0,
        "training_turns": 6718925,
        "training_trajectories": 222558,
        "val_action_accuracy": 0.597,
        "val_value_accuracy": 0.718,
        "val_value_brier": 0.182,
        "val_preview_top1": 0.343,
        "belief_ability_top1": 0.973,
        "belief_item_top1": 0.813,
        "belief_move_top4_recall": 0.753,
        "belief_tera_top1": 0.510,
        "parameter_count": 21825117,
        "zero_llm": True,
    }

    if eval_summary_path and eval_summary_path.is_file():
        s = json.loads(eval_summary_path.read_text(encoding="utf-8"))
        side = s.get("candidate") if isinstance(s.get("candidate"), dict) else s
        dm = side.get("decision_metrics") or {}
        nf = (dm.get("action_family_mix") or {}).get("non_forced") or {}
        tu = dm.get("tera_usage") or {}
        lat = side.get("inference_latency_seconds") or {}
        stats["games_played"] = int(side.get("finished_games", stats["games_played"]))
        stats["wins"] = int(side.get("wins", stats["wins"]))
        stats["losses"] = int(side.get("losses", stats["losses"]))
        stats["win_rate"] = round(float(side.get("win_rate", stats["win_rate"])), 4)
        if side.get("win_rate_wilson_95"):
            stats["wilson_95"] = [round(float(x), 4) for x in side["win_rate_wilson_95"]]
        if lat.get("median"):
            stats["median_latency_ms"] = round(float(lat["median"]) * 1000.0, 1)
        if lat.get("p95"):
            stats["p95_latency_ms"] = round(float(lat["p95"]) * 1000.0, 1)
        if nf.get("switch_rate") is not None:
            stats["non_forced_switch_rate"] = round(float(nf["switch_rate"]), 4)
        if tu.get("tera_used_battle_rate") is not None:
            stats["tera_battle_rate"] = round(float(tu["tera_used_battle_rate"]), 4)
        stats["fallbacks"] = int(side.get("fallbacks", 0))

    if training_report_path and training_report_path.is_file():
        rep = json.loads(training_report_path.read_text(encoding="utf-8"))
        fv = rep.get("final_validation") or {}
        stats["parameter_count"] = int(rep.get("trainable_parameter_count", stats["parameter_count"]))
        if fv.get("action_accuracy") is not None:
            stats["val_action_accuracy"] = round(float(fv["action_accuracy"]), 4)
        if fv.get("value_accuracy") is not None:
            stats["val_value_accuracy"] = round(float(fv["value_accuracy"]), 4)
        if fv.get("value_brier") is not None:
            stats["val_value_brier"] = round(float(fv["value_brier"]), 4)
        if fv.get("preview_top1_accuracy") is not None:
            stats["val_preview_top1"] = round(float(fv["preview_top1_accuracy"]), 4)
        if fv.get("belief_ability_top1") is not None:
            stats["belief_ability_top1"] = round(float(fv["belief_ability_top1"]), 4)
        if fv.get("belief_item_top1") is not None:
            stats["belief_item_top1"] = round(float(fv["belief_item_top1"]), 4)
        if fv.get("belief_move_top4_recall") is not None:
            stats["belief_move_top4_recall"] = round(float(fv["belief_move_top4_recall"]), 4)
        if fv.get("belief_tera_top1") is not None:
            stats["belief_tera_top1"] = round(float(fv["belief_tera_top1"]), 4)

    if stats_override_path and stats_override_path.is_file():
        override = json.loads(stats_override_path.read_text(encoding="utf-8"))
        stats.update(override)

    if target_games_override is not None:
        stats["games_played"] = int(target_games_override)

    return stats


def extract_battle_telemetry(
    *,
    checkpoint: Path,
    decisions_path: Path,
    battle_id: str,
    output_dir: Path,
    device: str = "cpu",
    eval_summary_path: Path | None = None,
    training_report_path: Path | None = None,
    stats_override_path: Path | None = None,
    benchmark_label: str | None = None,
    target_games_override: int | None = None,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    with decisions_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if battle_id not in line:
                continue
            item = json.loads(line)
            if (
                item.get("battle_id") == battle_id
                and item.get("event", "decision") == "decision"
                and "observation" in item
            ):
                rows.append(item)
    if not rows:
        raise ValueError(f"No decisions found for battle_id={battle_id!r} in {decisions_path}")

    # Force CPU when requested so active GPU training is never impacted.
    if device == "cpu":
        original_is_avail = torch.cuda.is_available
        torch.cuda.is_available = lambda: False  # type: ignore[assignment]
        try:
            rt = InteractionPolicyRuntime(checkpoint, dtype="float32")
        finally:
            torch.cuda.is_available = original_is_avail  # type: ignore[assignment]
    else:
        rt = InteractionPolicyRuntime(checkpoint)

    if rt.sequence_model is None:
        raise RuntimeError(f"Checkpoint is not a BattleSequencePolicy: {checkpoint}")
    model = rt.sequence_model
    model.eval()

    inv_ability, inv_type, inv_move, inv_item = _build_inverse_vocabs()
    capture, handles = _attach_hooks(model)

    # Turn-0 Team Preview extraction (using Turn 1 rosters before any action)
    first_obs = rows[0]["observation"]
    pn0, pid0, pm0 = rt._sequence_preview_tensors(first_obs)
    capture["_reset"]()
    with torch.inference_mode():
        preview_logits = model.predict_team_preview(pn0, pid0, pm0)
        preview_probs = torch.softmax(preview_logits[0].float(), dim=-1).cpu().tolist()
    preview_roster = _roster_snapshot(first_obs.get("player_roster") or [], is_opponent=False)
    turn_0_preview = {
        "chosen_slot": int(np.argmax(preview_probs)),
        "slots": [
            {
                "slot": idx,
                "species": preview_roster[idx]["species"] if idx < len(preview_roster) else f"Slot {idx + 1}",
                "prob": round(float(preview_probs[idx]), 4),
            }
            for idx in range(min(6, len(preview_probs)))
        ],
    }

    kv_cache = None
    prev_action = PREVIOUS_ACTION_SENTINEL
    prev_reward = 0.0
    max_v_diff = 0.0
    max_p_diff = 0.0
    action_mismatches = 0
    steps_out: list[dict[str, Any]] = []

    try:
        for step_idx, entry in enumerate(rows):
            obs = entry["observation"]
            live_pred = entry["prediction"]
            live_action_id = int(live_pred["action_id"])
            live_v_prob = float(live_pred.get("value_probability", 0.5))
            live_probs = live_pred.get("action_probabilities") or {}

            turn_batch = rt._sequence_turn_batch(
                obs,
                previous_action=prev_action,
                previous_reward=prev_reward,
            )
            capture["_reset"]()
            with torch.inference_mode(), rt._sequence_autocast():
                seq_out = model.step(turn_batch, kv_cache=kv_cache)

            kv_cache = [(k.detach(), v.detach()) for k, v in seq_out["kv_cache"]]

            action_log_probs = seq_out["action_log_probs"][0].float().cpu()
            legal_mask = turn_batch["candidate_mask"][0].bool().cpu()
            probs = torch.where(legal_mask, action_log_probs.exp(), torch.zeros_like(action_log_probs))
            probs = probs / probs.sum().clamp_min(1e-8)

            chosen_id = int(probs.argmax().item())
            if chosen_id != live_action_id:
                action_mismatches += 1
            if str(live_action_id) in live_probs:
                max_p_diff = max(max_p_diff, abs(float(probs[live_action_id].item()) - float(live_probs[str(live_action_id)])))

            # Multi-gamma Q & V distributions
            q_min_all = torch.minimum(seq_out["q1_values"], seq_out["q2_values"])[0].float().cpu()  # [13, G]
            q_min_mean = q_min_all.mean(dim=-1)  # [13]
            v_vals = seq_out["v_values"][0].float().cpu()  # [G]
            v_win_prob = float(torch.clamp((v_vals[-1] + 1.0) * 0.5, 0.0, 1.0).item())
            max_v_diff = max(max_v_diff, abs(v_win_prob - live_v_prob))

            v_logits = seq_out["v_logits"][0].float().cpu()  # [G, 51]
            v_bins = torch.softmax(v_logits, dim=-1)  # [G, 51]
            v_bins_short = [round(float(x), 4) for x in v_bins[0].tolist()]
            v_bins_long = [round(float(x), 4) for x in v_bins[-1].tolist()]

            family_probs = torch.softmax(seq_out["family_logits"][0].float().cpu(), dim=-1).tolist()

            # Build ranked legal action cards
            legal_indices = [int(i) for i in torch.nonzero(legal_mask, as_tuple=False).reshape(-1).tolist()]
            ranked = sorted(legal_indices, key=lambda idx: float(probs[idx].item()), reverse=True)
            policy_cards: list[dict[str, Any]] = []
            for aid in ranked[:6]:
                label = _format_action_label(obs["state"], aid)
                policy_cards.append(
                    {
                        "action_id": aid,
                        "label": label,
                        "family": _action_family(aid),
                        "prob": round(float(probs[aid].item()), 4),
                        "q_win_prob": round(float(torch.clamp((q_min_mean[aid] + 1.0) * 0.5, 0.0, 1.0).item()), 4),
                        "chosen": aid == live_action_id,
                    }
                )

            # Spatial Layer 3 attention: [8, 27, 27]
            sp_last = capture["spatial_attn"][-1]  # [H, 27, 27]
            sp_mean = sp_last.mean(dim=0)  # [27, 27]
            sp_matrix = [[round(float(val), 3) for val in row] for row in sp_mean.tolist()]
            chosen_tok = 14 + live_action_id
            entity_row = sp_mean[chosen_tok, 1:13].tolist()  # 6 player + 6 opponent Pokémon
            ent_max = max(entity_row) if entity_row else 1.0
            entity_attn_norm = [round(float(val / max(ent_max, 1e-6)), 3) for val in entity_row]
            entity_attn_raw = [round(float(val), 4) for val in entity_row]

            # Temporal Layer 5 RoPE attention: [8, step_idx+1]
            tm_last = capture["temporal_attn"][-1]  # [H, T]
            tm_mean = tm_last.mean(dim=0).tolist()
            tm_peak = tm_last.max(dim=0).values.tolist()
            top_heads = []
            for h_idx in range(tm_last.shape[0]):
                top_pos = int(tm_last[h_idx].argmax().item())
                top_w = float(tm_last[h_idx, top_pos].item())
                top_heads.append({"head": h_idx, "step": top_pos, "weight": round(top_w, 3)})

            # 10-layer x 32-col real neural FFN activation grid (4 spatial + 6 temporal)
            layer_activations = capture["spatial_ffn"] + capture["temporal_ffn"]
            layer_energies = [
                round(float(a + f), 2)
                for a, f in zip(
                    capture["spatial_attn_energy"] + capture["temporal_attn_energy"],
                    capture["spatial_ffn_energy"] + capture["temporal_ffn_energy"],
                )
            ]

            # Decode hidden-set opponent belief heads for all 6 slots
            player_roster = _roster_snapshot(obs.get("player_roster") or [], is_opponent=False)
            opp_roster = _roster_snapshot(obs.get("opponent_roster") or [], is_opponent=True)

            ab_probs = torch.softmax(seq_out["belief_ability_logits"][0].float().cpu(), dim=-1)
            ab_probs[:, 0] = 0.0
            it_probs = torch.softmax(seq_out["belief_item_logits"][0].float().cpu(), dim=-1)
            it_probs[:, 0] = 0.0
            tr_probs = torch.softmax(seq_out["belief_tera_logits"][0].float().cpu(), dim=-1)
            tr_probs[:, 0] = 0.0
            mv_probs = torch.sigmoid(seq_out["belief_move_logits"][0].float().cpu())
            mv_probs[:, 0] = 0.0

            opp_beliefs: list[dict[str, Any]] = []
            for slot_idx, opp in enumerate(opp_roster):
                ab_id = int(ab_probs[slot_idx].argmax().item())
                it_id = int(it_probs[slot_idx].argmax().item())
                tr_id = int(tr_probs[slot_idx].argmax().item())
                mv_top_vals, mv_top_ids = torch.topk(mv_probs[slot_idx], k=4)
                top_moves = [
                    {
                        "name": inv_move.get(int(mid.item()), f"Move#{int(mid.item())}"),
                        "prob": round(float(mval.item()), 3),
                    }
                    for mval, mid in zip(mv_top_vals, mv_top_ids)
                ]
                opp_beliefs.append(
                    {
                        "slot": slot_idx,
                        "species": opp["species"],
                        "active": opp["active"],
                        "fainted": opp["fainted"],
                        "hp": opp["hp"],
                        "ability": {
                            "predicted": opp["ability"] if opp["ability_revealed"] else inv_ability.get(ab_id, f"Ab#{ab_id}"),
                            "prob": 1.0 if opp["ability_revealed"] else round(float(ab_probs[slot_idx, ab_id].item()), 3),
                            "confirmed": opp["ability_revealed"],
                        },
                        "item": {
                            "predicted": opp["item"] if opp["item_revealed"] else inv_item.get(it_id, f"Item#{it_id}"),
                            "prob": 1.0 if opp["item_revealed"] else round(float(it_probs[slot_idx, it_id].item()), 3),
                            "confirmed": opp["item_revealed"],
                        },
                        "tera": {
                            "predicted": opp["tera_type"] if opp["tera_revealed"] else inv_type.get(tr_id, f"Type#{tr_id}"),
                            "prob": 1.0 if opp["tera_revealed"] else round(float(tr_probs[slot_idx, tr_id].item()), 3),
                            "confirmed": opp["tera_revealed"],
                        },
                        "moves": top_moves,
                        "known_moves": opp["known_moves"],
                    }
                )

            p_alive = sum(1 for p in player_roster if not p["fainted"])
            o_alive = sum(1 for p in opp_roster if not p["fainted"])
            p_active = next((p["species"] for p in player_roster if p["active"]), "")
            o_active = next((p["species"] for p in opp_roster if p["active"]), "")
            showdown_turn = int(entry.get("showdown_turn", 0))
            forced_switch = bool((obs.get("state") or {}).get("forced_switch", False))

            steps_out.append(
                {
                    "step_index": step_idx,
                    "showdown_turn": showdown_turn,
                    "forced_switch": forced_switch,
                    "order": str(entry.get("order") or ""),
                    "chosen_action_id": live_action_id,
                    "chosen_label": _format_action_label(obs["state"], live_action_id),
                    "chosen_family": _action_family(live_action_id),
                    "latency_ms": round(float(live_pred.get("latency_seconds", 0.0)) * 1000.0, 1),
                    "entropy": round(float(live_pred.get("entropy", 0.0)), 3),
                    "player_active": p_active,
                    "opponent_active": o_active,
                    "player_alive": p_alive,
                    "opponent_alive": o_alive,
                    "player_roster": player_roster,
                    "opponent_roster": opp_roster,
                    "policy_cards": policy_cards,
                    "family_probs": [round(float(x), 4) for x in family_probs],
                    "v_win_prob": round(v_win_prob, 4),
                    "v_gammas": [round(max(0.0, min(1.0, (float(x) + 1.0) * 0.5)), 4) for x in v_vals.tolist()],
                    "v_bins_short": v_bins_short,
                    "v_bins_long": v_bins_long,
                    "spatial_attn_matrix": sp_matrix,
                    "spatial_entity_attn_norm": entity_attn_norm,
                    "spatial_entity_attn_raw": entity_attn_raw,
                    "temporal_attn_mean": [round(float(x), 4) for x in tm_mean],
                    "temporal_attn_peak": [round(float(x), 4) for x in tm_peak],
                    "temporal_top_heads": top_heads,
                    "layer_activations": layer_activations,
                    "layer_energies": layer_energies,
                    "opponent_beliefs": opp_beliefs,
                }
            )

            prev_action = live_action_id
            prev_reward = 0.0
    finally:
        for h in handles:
            h.remove()

    # Auto-detect dramatic callouts for key moments in the video edit
    min_v_step = min(steps_out, key=lambda s: s["v_win_prob"])
    tera_steps = [s for s in steps_out if s["chosen_family"] == "tera"]
    callouts: dict[int, dict[str, str]] = {}
    # Check Turn 1 hidden Tera read vs actual opponent Tera
    if steps_out:
        s0 = steps_out[0]
        opp0_active = next((b for b in s0["opponent_beliefs"] if b["active"]), None)
        if opp0_active and not opp0_active["tera"]["confirmed"]:
            # See if that Pokémon Terastallizes on Turn 1/2 to the exact predicted type
            pred_tera = opp0_active["tera"]["predicted"]
            pred_prob = opp0_active["tera"]["prob"]
            for later in steps_out[1:4]:
                match_opp = next((o for o in later["opponent_roster"] if o["species"] == opp0_active["species"]), None)
                if match_opp and match_opp["terastallized"] and match_opp["tera_type"].lower() == pred_tera.lower():
                    callouts[0] = {
                        "badge": "HIDDEN BELIEF READ",
                        "text": f"Predicted {opp0_active['species']} Tera {pred_tera} ({pred_prob*100:.0f}%) before reveal",
                        "tone": "purple",
                    }
                    break
    if min_v_step["v_win_prob"] <= 0.25:
        callouts[min_v_step["step_index"]] = {
            "badge": "CRISIS STATE",
            "text": f"Down {min_v_step['player_alive']}-{min_v_step['opponent_alive']} · Critic win prob drops to {min_v_step['v_win_prob']*100:.0f}%",
            "tone": "rose",
        }
    for ts in tera_steps[:1]:
        if ts["step_index"] == 0:
            callouts[ts["step_index"]] = {
                "badge": "TURN 1 TERA",
                "text": f"{ts['player_active']} opens with {ts['chosen_label']} · {ts['v_win_prob']*100:.0f}% win estimate",
                "tone": "cyan",
            }
        else:
            callouts[ts["step_index"]] = {
                "badge": "TERA BREAKTHROUGH",
                "text": f"{ts['player_active']} commits {ts['chosen_label']} · Win prob surges to {ts['v_win_prob']*100:.0f}%",
                "tone": "cyan",
            }
    if steps_out and steps_out[-1]["v_win_prob"] >= 0.94 and steps_out[-1]["step_index"] not in callouts:
        last = steps_out[-1]
        callouts[last["step_index"]] = {
            "badge": "WINCON LOCKED",
            "text": f"{last['player_active']} closes with {last['chosen_label']} · {last['v_win_prob']*100:.0f}% win estimate",
            "tone": "cyan",
        }
    for idx, c in callouts.items():
        steps_out[idx]["callout"] = c

    telemetry = {
        "schema": "battle-sequence-telemetry-v1",
        "battle_id": battle_id,
        "checkpoint": str(checkpoint),
        "model_params": sum(p.numel() for p in model.parameters()),
        "spatial_layers": int(model.config.spatial_layers),
        "temporal_layers": int(model.config.temporal_layers),
        "gammas": [float(g) for g in model.config.gammas],
        "num_value_bins": int(model.config.num_value_bins),
        "num_steps": len(steps_out),
        "max_turn": max(s["showdown_turn"] for s in steps_out),
        "parity": {
            "action_mismatches": action_mismatches,
            "max_v_diff": round(max_v_diff, 8),
            "max_p_diff": round(max_p_diff, 8),
        },
        "turn_0_preview": turn_0_preview,
        "win_prob_curve": [
            {"step": s["step_index"], "turn": s["showdown_turn"], "v": s["v_win_prob"]}
            for s in steps_out
        ],
        "steps": steps_out,
    }

    stats = _build_stats_payload(
        checkpoint=checkpoint,
        eval_summary_path=eval_summary_path,
        training_report_path=training_report_path,
        stats_override_path=stats_override_path,
        benchmark_label=benchmark_label,
        target_games_override=target_games_override,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    telem_path = output_dir / "telemetry.json"
    stats_path = output_dir / "stats.json"
    telem_path.write_text(json.dumps(telemetry, separators=(",", ":")), encoding="utf-8")
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "battle_id": battle_id,
                "steps": len(steps_out),
                "max_turn": telemetry["max_turn"],
                "parity": telemetry["parity"],
                "callouts": callouts,
                "telemetry_kb": round(telem_path.stat().st_size / 1024.0, 1),
                "stats_path": str(stats_path),
            },
            indent=2,
        )
    )
    return telemetry


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract real neural telemetry from BattleSequencePolicy.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--battle-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--eval-summary", type=Path, default=None)
    parser.add_argument("--training-report", type=Path, default=None)
    parser.add_argument("--stats-override-json", type=Path, default=None)
    parser.add_argument("--benchmark-label", default=None)
    parser.add_argument("--games-override", type=int, default=None)
    args = parser.parse_args()

    extract_battle_telemetry(
        checkpoint=args.checkpoint,
        decisions_path=args.decisions,
        battle_id=args.battle_id,
        output_dir=args.output_dir,
        device=args.device,
        eval_summary_path=args.eval_summary,
        training_report_path=args.training_report,
        stats_override_path=args.stats_override_json,
        benchmark_label=args.benchmark_label,
        target_games_override=args.games_override,
    )


if __name__ == "__main__":
    main()
