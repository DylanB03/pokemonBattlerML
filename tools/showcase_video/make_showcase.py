#!/usr/bin/env python3
"""One-command end-to-end showcase video pipeline for BattleSequencePolicy.

Pipeline:
1. Extract 100% real neural activations & telemetry on CPU (`extract_telemetry.py`).
2. Capture sped-up (<=15s) Showdown replay + exact turn sync (`capture_showdown.mjs`).
3. Render broadcast-grade 1080p MP4 via Remotion (`ShowcaseLandscape` and/or `ShowcaseVertical`).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VIDEO_DIR = Path(__file__).resolve().parent
PYTHON = ROOT / ".venv/bin/python"


def run(cmd: list[str], *, cwd: Path, env: dict[str, str] | None = None) -> None:
    print(f"[showcase] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a synced Showdown + Neural Activation showcase video."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "outputs/battle-sequence-v1/best_model",
    )
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--battle-id", required=True)
    parser.add_argument("--eval-summary", type=Path, default=None)
    parser.add_argument("--training-report", type=Path, default=None)
    parser.add_argument("--stats-override-json", type=Path, default=None)
    parser.add_argument("--benchmark-label", default=None)
    parser.add_argument("--target-battle-seconds", type=float, default=14.5)
    parser.add_argument(
        "--format",
        choices=("landscape", "vertical", "both"),
        default="landscape",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/showcase_video")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--skip-capture", action="store_true")
    args = parser.parse_args()

    # Step 1: Extract real PyTorch activations on CPU (leaves GPU free for training)
    extract_cmd = [
        str(PYTHON),
        str(VIDEO_DIR / "extract_telemetry.py"),
        "--checkpoint",
        str(args.checkpoint.resolve()),
        "--decisions",
        str(args.decisions.resolve()),
        "--battle-id",
        args.battle_id,
        "--output-dir",
        str(VIDEO_DIR / "public/data"),
        "--device",
        "cpu",
    ]
    if args.eval_summary:
        extract_cmd.extend(["--eval-summary", str(args.eval_summary.resolve())])
    if args.training_report:
        extract_cmd.extend(["--training-report", str(args.training_report.resolve())])
    if args.stats_override_json:
        extract_cmd.extend(
            ["--stats-override-json", str(args.stats_override_json.resolve())]
        )
    if args.benchmark_label:
        extract_cmd.extend(["--benchmark-label", args.benchmark_label])
    run(extract_cmd, cwd=ROOT)

    # Step 2: Automated Playwright Showdown capture + exact turn sync
    if not args.skip_capture:
        run(
            [
                "node",
                str(VIDEO_DIR / "capture_showdown.mjs"),
                "--replay",
                str(args.replay.resolve()),
                "--target-battle-seconds",
                str(args.target_battle_seconds),
            ],
            cwd=VIDEO_DIR,
        )

    # Step 3: Remotion 1080p60 render
    args.output_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("XDG_CONFIG_HOME", "/tmp/remotion_xdg_config")
    env.setdefault("XDG_CACHE_HOME", "/tmp/remotion_xdg_cache")

    targets: list[tuple[str, str]] = []
    if args.format in ("landscape", "both"):
        targets.append(("ShowcaseLandscape", f"{args.battle_id}_landscape_1080p.mp4"))
    if args.format in ("vertical", "both"):
        targets.append(("ShowcaseVertical", f"{args.battle_id}_vertical_1080p.mp4"))

    for comp_id, filename in targets:
        out_path = (args.output_dir / filename).resolve()
        run(
            [
                "npx",
                "remotion",
                "render",
                "src/index.ts",
                comp_id,
                str(out_path),
                f"--concurrency={args.concurrency}",
            ],
            cwd=VIDEO_DIR,
            env=env,
        )
        print(f"[showcase] Rendered {out_path}", flush=True)


if __name__ == "__main__":
    main()
