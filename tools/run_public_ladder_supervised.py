#!/usr/bin/env python3
"""Resilient auto-resuming supervisor for long frozen public Showdown ladder runs.

Provides two independent layers of freeze protection on top of public_play.py:
1. Cleanly restarts `public_play.py --resume` whenever the child exits due to a
   WebSocket drop, PublicSessionStallError, or transient Showdown hiccup.
2. Monitors `batch-001/public/decisions.jsonl` from outside the child process and
   recovers with SIGTERM -> SIGKILL + `--resume` if the child ever deadlocks
   past `--external-stall-seconds` without writing a single decision or result.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PYTHON = ROOT / ".venv/bin/python"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    print(f"[supervisor {utc_now()}] {msg}", flush=True)


class TraceTailer:
    """Incrementally track progress from append-only decisions.jsonl without re-reading."""

    def __init__(self, output_dir: Path) -> None:
        self.trace_path = output_dir / "batch-001" / "public" / "decisions.jsonl"
        self._offset = 0
        self.finished_ids: set[str] = set()
        self.wins = 0
        self.losses = 0
        self.ties = 0
        self.decisions = 0
        self.fallbacks = 0
        self.last_elo: int | None = None
        self.peak_elo: int | None = None

    def snapshot(self) -> dict[str, Any]:
        if self.trace_path.is_file():
            stat = self.trace_path.stat()
            if stat.st_size < self._offset:
                self._offset = 0
                self.finished_ids.clear()
                self.wins = self.losses = self.ties = 0
                self.decisions = self.fallbacks = 0
                self.last_elo = self.peak_elo = None
            if stat.st_size > self._offset:
                with self.trace_path.open("rb") as fh:
                    fh.seek(self._offset)
                    chunk = fh.read()
                last_newline = chunk.rfind(b"\n")
                if last_newline != -1:
                    complete = chunk[: last_newline + 1]
                    self._offset += len(complete)
                    for raw_line in complete.splitlines():
                        if not raw_line.strip():
                            continue
                        try:
                            row = json.loads(raw_line.decode("utf-8"))
                        except (UnicodeDecodeError, json.JSONDecodeError):
                            continue
                        event = row.get("event")
                        if event == "decision":
                            self.decisions += 1
                            if row.get("fallback_reason") is not None:
                                self.fallbacks += 1
                        elif event == "battle_finished":
                            bid = str(row.get("battle_id") or "")
                            if not bid or bid in self.finished_ids:
                                continue
                            self.finished_ids.add(bid)
                            if row.get("won") is True:
                                self.wins += 1
                            elif row.get("lost") is True:
                                self.losses += 1
                            else:
                                self.ties += 1
                            ru = row.get("rating_update")
                            if isinstance(ru, dict) and ru.get("after") is not None:
                                after = int(ru["after"])
                                self.last_elo = after
                                self.peak_elo = (
                                    after if self.peak_elo is None else max(self.peak_elo, after)
                                )
            size = stat.st_size
            mtime = stat.st_mtime
        else:
            size = 0
            mtime = 0.0
        return {
            "finished": len(self.finished_ids),
            "wins": self.wins,
            "losses": self.losses,
            "ties": self.ties,
            "decisions": self.decisions,
            "fallbacks": self.fallbacks,
            "last_elo": self.last_elo,
            "peak_elo": self.peak_elo,
            "trace_bytes": size,
            "trace_mtime": mtime,
        }


def status_file_for(output_dir: Path) -> Path:
    return output_dir.parent / f"{output_dir.name}.supervisor_status.json"


def child_log_for(output_dir: Path) -> Path:
    return output_dir.parent / f"{output_dir.name}.public_play.log"


def write_status(output_dir: Path, payload: dict[str, Any]) -> None:
    status_path = status_file_for(output_dir)
    status_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = status_path.with_suffix(".partial")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, status_path)


def terminate_process(proc: subprocess.Popen[Any], grace_seconds: float = 15.0) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
    except OSError:
        return
    deadline = time.monotonic() + grace_seconds
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.5)
    try:
        proc.kill()
    except OSError:
        return
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Supervise a frozen public Showdown ladder campaign with auto-resume."
    )
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--team-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--battle-format", default="gen9ou")
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument("--concurrent-games", type=int, default=4)
    parser.add_argument("--team-preview", choices=("learned", "first", "random"), default="learned")
    parser.add_argument("--login-timeout", type=float, default=30.0)
    parser.add_argument("--stall-timeout", type=float, default=360.0)
    parser.add_argument("--search-timeout", type=float, default=180.0)
    parser.add_argument("--command-throttle-ms", type=float, default=620.0)
    parser.add_argument("--external-stall-seconds", type=float, default=480.0)
    parser.add_argument("--poll-seconds", type=float, default=10.0)
    parser.add_argument("--cooldown-seconds", type=float, default=20.0)
    parser.add_argument("--max-restarts", type=int, default=60)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    child_log_path = child_log_for(output_dir)
    tailer = TraceTailer(output_dir)

    restarts = 0
    consecutive_no_progress = 0
    stop_requested = False

    def handle_signal(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        log(f"Received signal {signum}; stopping after terminating child.")

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    while not stop_requested:
        prog = tailer.snapshot()
        summary_file = output_dir / "summary.json"
        if prog["finished"] >= args.games and summary_file.is_file():
            log(
                f"Campaign complete: {prog['finished']}/{args.games} "
                f"({prog['wins']}-{prog['losses']}-{prog['ties']}, ELO={prog['last_elo']})"
            )
            write_status(
                output_dir,
                {
                    "state": "complete",
                    "updated_at": utc_now(),
                    "restarts": restarts,
                    "progress": prog,
                },
            )
            return 0

        has_existing_campaign = (output_dir / "run_config.json").is_file()
        cmd = [
            str(args.python),
            "-u",
            "-m",
            "pokemon_battler.showdown.public_play",
            "--env-file",
            str(args.env_file),
            "--mode",
            "ladder",
            "--games",
            str(args.games),
            "--batches",
            "1",
            "--concurrent-games",
            str(args.concurrent_games),
            "--team-preview",
            args.team_preview,
            "--battle-format",
            args.battle_format,
            "--team-file",
            str(args.team_file),
            "--checkpoint",
            str(args.checkpoint),
            "--output-dir",
            str(output_dir),
            "--login-timeout",
            str(args.login_timeout),
            "--stall-timeout",
            str(args.stall_timeout),
            "--search-timeout",
            str(args.search_timeout),
            "--command-throttle-ms",
            str(args.command_throttle_ms),
        ]
        if has_existing_campaign:
            cmd.append("--resume")

        log(
            f"Launching attempt {restarts + 1} ({'resume' if has_existing_campaign else 'fresh'}) | "
            f"progress {prog['finished']}/{args.games} ({prog['wins']}-{prog['losses']}-{prog['ties']})"
        )
        write_status(
            output_dir,
            {
                "state": "running",
                "attempt": restarts + 1,
                "updated_at": utc_now(),
                "restarts": restarts,
                "progress": prog,
            },
        )

        finished_at_start = prog["finished"]
        last_bytes = prog["trace_bytes"]
        last_activity_mono = time.monotonic()
        external_kill_reason: str | None = None

        with child_log_path.open("a", encoding="utf-8") as log_fh:
            log_fh.write(
                f"\n=== supervisor launch attempt {restarts + 1} at {utc_now()} ===\n"
            )
            log_fh.flush()
            proc = subprocess.Popen(
                cmd,
                cwd=str(ROOT),
                stdout=log_fh,
                stderr=subprocess.STDOUT,
            )

            while proc.poll() is None:
                if stop_requested:
                    terminate_process(proc)
                    return 130
                time.sleep(args.poll_seconds)
                current = tailer.snapshot()
                if current["trace_bytes"] > last_bytes:
                    last_bytes = current["trace_bytes"]
                    last_activity_mono = time.monotonic()
                    write_status(
                        output_dir,
                        {
                            "state": "running",
                            "attempt": restarts + 1,
                            "updated_at": utc_now(),
                            "restarts": restarts,
                            "child_pid": proc.pid,
                            "progress": current,
                        },
                    )
                else:
                    idle = time.monotonic() - last_activity_mono
                    if args.external_stall_seconds > 0 and idle >= args.external_stall_seconds:
                        external_kill_reason = (
                            f"External watchdog killed hung child (pid={proc.pid}) after "
                            f"{idle:.0f}s with zero decisions.jsonl growth"
                        )
                        log(external_kill_reason)
                        terminate_process(proc)
                        break

            rc = proc.wait()

        after = tailer.snapshot()
        made_progress = after["finished"] > finished_at_start
        if rc == 0 and after["finished"] >= args.games:
            log(
                f"Campaign finished cleanly! {after['finished']}/{args.games} | "
                f"record {after['wins']}-{after['losses']}-{after['ties']} | "
                f"ELO={after['last_elo']} (peak={after['peak_elo']}) | fallbacks={after['fallbacks']}"
            )
            write_status(
                output_dir,
                {
                    "state": "complete",
                    "updated_at": utc_now(),
                    "restarts": restarts,
                    "progress": after,
                },
            )
            return 0

        restarts += 1
        if made_progress:
            consecutive_no_progress = 0
        else:
            consecutive_no_progress += 1

        reason = external_kill_reason or f"Child exited with code {rc}"
        log(
            f"{reason} | progress {after['finished']}/{args.games} "
            f"({after['wins']}-{after['losses']}-{after['ties']}, ELO={after['last_elo']}) | "
            f"restarts={restarts}/{args.max_restarts}"
        )

        if restarts >= args.max_restarts or consecutive_no_progress >= 8:
            log(
                f"Stopping supervisor: restarts={restarts}, "
                f"consecutive_no_progress={consecutive_no_progress}"
            )
            write_status(
                output_dir,
                {
                    "state": "failed",
                    "reason": reason,
                    "updated_at": utc_now(),
                    "restarts": restarts,
                    "consecutive_no_progress": consecutive_no_progress,
                    "progress": after,
                },
            )
            return 1

        backoff = min(120.0, args.cooldown_seconds * (1.5 ** max(0, consecutive_no_progress - 1)))
        log(f"Cooling down {backoff:.0f}s before auto-resuming...")
        write_status(
            output_dir,
            {
                "state": "cooldown",
                "reason": reason,
                "cooldown_seconds": backoff,
                "updated_at": utc_now(),
                "restarts": restarts,
                "progress": after,
            },
        )
        slept = 0.0
        while slept < backoff and not stop_requested:
            step = min(1.0, backoff - slept)
            time.sleep(step)
            slept += step

    return 130


if __name__ == "__main__":
    raise SystemExit(main())
