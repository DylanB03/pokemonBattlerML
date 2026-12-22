# WinCon

**WinCon** is a standalone `21.8M`-parameter custom RoPE causal sequence
transformer trained from scratch to play competitive Generation 9 OU on Pokémon
Showdown — with zero LLM backbone, zero search/MCTS, and zero damage engine at
inference time.

[![WinCon showcase video — live Gen 9 OU win vs the 1,695-ELO peak opponent with real neural activations](assets/wincon_showcase_preview.png)](assets/wincon_showcase.mp4)

> **[Watch the 1080p60 showcase video (21.5s MP4)](assets/wincon_showcase.mp4)** —
> A live 12-turn public ladder win against WinCon's peak opponent (`1,695` ELO)
> at `5.6×` speed, synced frame-by-frame with real PyTorch layer activations,
> 27×27 spatial entity attention, hidden opponent set reads, full-battle temporal
> memory, twin distributional value curves, and the 1,000-game ladder summary.

## About

Competitive Pokémon is a partial-information, multi-turn strategy game where
both players act simultaneously without knowing the opponent's unrevealed items,
abilities, Tera types, or full movesets. **WinCon** approaches Gen 9 OU as a
pure end-to-end sequence modeling and offline reinforcement learning problem.

This project originally began as a fine-tuned `Qwen2.5-0.5B` model blended with
a structured feature sidecar ([read the earlier project write-up](https://www.dylanb.ca/projects/pokemon-battler)),
which went **502–498 (`50.2%`)** across 1,000 public Showdown games. WinCon
removes the 500M-parameter language model entirely and replaces it with a
compact, battle-native transformer built from scratch:

- **20× smaller, substantially stronger:** `21.8M` parameters trained on
  `7.46M` Gen 9 OU turns (`222.6k` offline battles + `800` live PFSP self-play
  games), raising 1,000-game public ladder performance from `1201.2` to
  **`1344.5` mean ELO** (`1502` peak ELO, beating opponents up to `1695` ELO)
  and improving paired multi-team win rate against Foul Play (`100 ms`) by
  **`+14.0%`** (`36%` vs `22%`).
- **Full-battle temporal memory:** A 6-layer causal RoPE transformer tracks the
  entire match with exact KV-cache stepping at inference rather than truncating
  to a short sliding window.
- **Hidden-information reasoning:** Auxiliary belief heads infer unrevealed
  opponent items (`82.0%`), abilities (`97.6%`), Tera types (`53.0%`), and
  moves (`76.5%` move@4) directly from battle history.
- **Fast, pure neural play:** Every decision — including Turn-0 team preview —
  comes directly from the neural network masked by Pokémon Showdown's legal
  actions, running at **`37.0 ms` median latency** with **`0` rule-based
  fallbacks** across `32,992` public ladder decisions.

## Results

### WinCon (`stage4-pfsp-polish`)

| Metric | Value |
| --- | ---: |
| Parameters | **21.8M** (standalone, zero LLM) |
| Training corpus | **7.46M turns** (`222.6k` offline battles + `800` live PFSP self-play games) |
| **1,000-game public Gen 9 OU ladder (`gen9ou-balance.txt`)** | **528–472 (52.8%)** · `300` unique opponents · `0` fallbacks |
| **Public ladder ELO (`1,000` rated replays)** | **1189 → 1438** · peak **1502** · mean **1344.5** · peak opponent beaten **1695** |
| Public ladder latency & tactical mix (`32,992` decisions) | **37.0 ms** median (`46.3 ms` p95) · **30.0%** non-forced switches · **81.1%** Tera battles |
| Held-out multi-team vs Foul Play (`100 ms`, 100 paired games) | **36–64 (36.0%)** (`+14.0%` vs baseline, 95% CI `[+2.0%, +26.0%]`) |
| Single-team balance vs Foul Play (`100 ms`, 100 paired games) | **59–41 (59.0%)** (`+4.0%` vs baseline) |
| Held-out policy accuracy (val) | **61.3%** overall (`66.2%` move · `53.3%` switch · `33.9%` Tera) |
| Hidden opponent set reads (val) | **97.6%** ability · **82.0%** item · **76.5%** move@4 · **53.0%** Tera |
| Distributional critic & preview (val) | **72.5%** win acc · **0.1785** Brier · **36.1%** Turn-0 lead |

### Comparison vs previous baseline (`Qwen2.5-0.5B` + sidecar)

| 1,000-game public Gen 9 OU ladder | `Qwen2.5-0.5B` + sidecar | **WinCon (`stage4-pfsp-polish`)** | Delta |
| --- | ---: | ---: | ---: |
| Parameters | ~500M + sidecar | **21.8M** | **~23× smaller** |
| Record (win rate) | 502–498 (50.2%) | **528–472 (52.8%)** | **+2.6%** |
| Peak ELO | 1342 | **1502** | **+160** |
| Mean ELO | 1201.2 | **1344.5** | **+143.3** |
| Mean opponent ELO | 1200.5 | **1325.6** | **+125.1** |
| Rule-based fallbacks | 0 | **0** | — |
| Multi-team vs Foul Play (`100 ms`) | 22–78 (22.0%) | **36–64 (36.0%)** | **+14.0%** |

The deployed WinCon checkpoint is `outputs/battle-sequence-v1/best_model` (and
the archived baseline checkpoint was `outputs/metamon-large-v2/04-candidate`).
Model weights and dataset shards are ignored by Git, so trained checkpoints are
not committed to this repository.

## How WinCon works

```text
visible battle state (27 entities) ──> Spatial Entity Encoder (4 layers)
                                               │
                                               ▼
full-battle turn sequence ───────────> Causal RoPE Temporal Memory (6 layers, KV-cached)
                                               │
              ┌────────────────────────────────┼────────────────────────────────┐
              ▼                                ▼                                ▼
  Legal-Action Policy Head       Twin 51-Bin Critics (γ=0.9, 0.999)    Hidden-Set Belief Heads
   + Turn-0 Lead Preview           (distributional win & return)       (item, ability, Tera, moves)
```

1. **Spatial Entity Encoder (4 layers):** Attends across all 27 battle entities
   (both 6-Pokémon rosters, active matchup features, field conditions, hazards,
   and legal action representations) at every turn.
2. **Causal RoPE Temporal Memory (6 layers):** Processes the full sequence of
   turns with rotary positional embeddings and exact per-battle KV-caching so
   WinCon remembers revealed moves, damage rolls, switches, and opponent habits
   from Turn 0 to the endgame.
3. **Multi-head Offline RL + PFSP Training:** Trained in stages using compact
   LZ4 trajectory shards (`pokemon-compact-prepare`), twin 51-bin
   distributional expectile critics (`γ = 0.9` and `γ = 0.999`) with
   advantage-weighted policy learning (`pokemon-sequence-train`), and live
   Prioritized Fictitious Self-Play polish (`pokemon-sequence-selfplay`).

Pokémon Showdown supplies only the exact legal-action mask; it never recommends
a move. At inference time, WinCon runs a single forward pass with no tree
search, damage calculator, or heuristic fallback.

## Install

Use Python 3.10 or newer from the repository root:

```bash
uv pip install -e .
python -m unittest discover -s tests -v
```

Training expects an NVIDIA GPU with `bfloat16` support. Local Showdown
evaluation and showcase video rendering also require Git, Node.js, and npm.

## Train WinCon

1. Stream raw Metamon trajectories into compact LZ4 binary shards:

```bash
pokemon-compact-prepare \
  --input outputs/metamon-raw \
  --output-dir outputs/compact-shards-v1 \
  --resume
```

2. Train the `BattleSequencePolicy` transformer (distributional critics,
   advantage-weighted actor, hidden-set belief heads, and Turn-0 lead head):

```bash
pokemon-sequence-train \
  --data-dir outputs/compact-shards-v1 \
  --output-dir outputs/battle-sequence-v1 \
  --dtype bfloat16 \
  --gradient-checkpointing
```

3. Generate live Prioritized Fictitious Self-Play (PFSP) trajectories for
   self-play RL polish:

```bash
pokemon-sequence-selfplay \
  --checkpoint outputs/battle-sequence-v1/best_model \
  --include-self \
  --include-foul-play \
  --team-preview-policy learned \
  --games 400 \
  --output-dir outputs/battle-sequence-v1/selfplay
```

## Evaluate locally

Run WinCon against local Showdown opponents (`random`, `max-power`, `heuristic`,
`pokechamp-one-step`, `pokechamp-abyssal`, or `foul-play`):

```bash
pokemon-live-eval \
  --checkpoint outputs/battle-sequence-v1/best_model \
  --games 20 \
  --opponent foul-play \
  --team-preview-policy learned
```

Summaries, decision traces, and battle replays are written under
`reports/live/`.

## Play on public Showdown

Copy the environment template, add your registered Showdown bot account, and
verify login:

```bash
cp .env.example .env
pokemon-public-play --mode login
```

Run a supervised frozen 1,000-game ladder campaign at Showdown's 5-game
concurrency cap with built-in `620 ms` command throttling and automatic
stall-recovery resume:

```bash
python tools/run_public_ladder_supervised.py \
  --checkpoint outputs/battle-sequence-v1/best_model \
  --team-file examples/teams/gen9ou-balance.txt \
  --output-dir reports/public/wincon-stage4-frozen-1000-001 \
  --games 1000 \
  --concurrent-games 5 \
  --team-preview learned
```

Completed battle IDs are persisted in the append-only decision trace, so
re-running safely resumes from the last completed game. Public automation
remains subject to Pokémon Showdown's rules, rate limits, bot restrictions, and
staff discretion.

## Render showcase video

Generate a synchronized 1080p60 replay + live neural activation video from any
logged battle replay and checkpoint:

```bash
python tools/showcase_video/make_showcase.py \
  --checkpoint outputs/battle-sequence-v1/best_model \
  --decisions reports/public/wincon-stage4-frozen-1000-001/decisions.jsonl \
  --replay reports/public/wincon-stage4-frozen-1000-001/replays/<battle-id>.html \
  --battle-id <battle-id> \
  --format landscape \
  --output-dir outputs/showcase_video
```

## Source layout

```text
src/pokemon_battler/
├── core/        action encoding, observations, prompts, and mechanics
├── data/        compact LZ4 trajectory shards, replay preparation, and caches
├── models/      BattleSequencePolicy (RoPE transformer) and legacy Qwen heads
├── training/    offline RL sequence trainer, critics, beliefs, and legacy trainers
├── evaluation/  metrics, baselines, ablations, and policy suites
├── showdown/    local server, throttled public ladder, opponents, and KV-cached live state
└── pipelines/   PFSP self-play and end-to-end experiment orchestration

tools/
├── run_public_ladder_supervised.py  auto-resuming public ladder supervisor
└── showcase_video/                  Showdown capture, PyTorch activation extraction, Remotion renderer
```

## Technical documentation

- [Project write-up (dylanb.ca)](https://www.dylanb.ca/projects/pokemon-battler):
  background, design decisions, and earlier baseline evolution.
- [Public Showdown play](docs/public-showdown-learning.md): account setup,
  frozen and learning runs, resume behavior, and report files.
- [Local Showdown evaluation](docs/live-showdown-evaluation.md): local server,
  opponents, state conversion, and replay artifacts.
- [Large offline self-play](docs/large-offline-selfplay.md): earlier baseline
  dataset, cache, continuation, and evaluation pipeline.
- [Mechanics v2](docs/mechanics-v2.md): numeric and categorical action features.
- [Interaction policy v3](docs/interaction-policy-v3.md): roster, history,
  cache, and interaction-token schemas.

## Data and attribution

- Offline training trajectories come from the
  [Metamon self-play corpus](https://github.com/UT-Austin-RPL/metamon)
  (`CC-BY-NC-4.0`). Review its current license before publishing checkpoints,
  derived data, or a hosted service.
- Live battles and evaluation run on [Pokémon Showdown](https://pokemonshowdown.com/).
- The earlier baseline used [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B);
  WinCon itself is trained from scratch with no LLM dependency.
