#!/usr/bin/env python3
"""
Aider sprint for RAID fractal detector project.

- SPRINT_TOTAL_SECONDS default **1200** (20 min window for starting new episodes).
- No per-episode timeout (models run to completion).
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AIDER_WRAPPER = ROOT.parent / "aider_lmstudio.sh"


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    log_path = ROOT / "SESSION_LOG.txt"
    with log_path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def main() -> int:
    total = int(os.environ.get("SPRINT_TOTAL_SECONDS", "1200"))
    min_remaining_to_start = int(os.environ.get("SPRINT_MIN_REMAINING", "0"))

    if not AIDER_WRAPPER.is_file():
        log(f"ERROR: missing {AIDER_WRAPPER}")
        return 1

    os.chdir(ROOT)
    deadline = time.monotonic() + total
    iteration = 0
    episodes_run = 0

    log(
        f"RAID fractal sprint: new episodes may start for {total}s (no per-episode timeout). "
        f"root={ROOT}"
    )

    while time.monotonic() < deadline:
        remaining = int(deadline - time.monotonic())
        if remaining <= min_remaining_to_start:
            log(
                f"Start window almost closed ({remaining}s left, min {min_remaining_to_start}s); "
                "not starting another episode."
            )
            break

        iteration += 1
        remaining = int(deadline - time.monotonic())

        msg = f"""You are **episode {iteration}** (fresh aider context).

**Time:** ~{remaining}s remain in the **20-minute start window** for new episodes (this episode is not cut off mid-run).

Read **MISSION.md** and **STATE.md** (via --read). Build the RAID-based system:

1. **Paragraph → 1D numeric series** (“the line”) — deterministic, documented.
2. **Visualize** human vs AI examples in **HTML** under `results/` (Gemma is your coding model; the **human** opens HTML in a browser — make plots clear).
3. **Fractal dimension** on that series (Higuchi or box-counting).
4. **Heuristic AI vs human** decision from FD (+ optional cheap features), **evaluated** on held-out rows from `data/raid_sample.jsonl`.
5. **Run tests** / a small eval script and record metrics; fix bugs.

Update **STATE.md** with: files added, exact commands (`python3 ...`), and what the next episode should do."""

        cmd = [
            "/bin/bash",
            str(AIDER_WRAPPER),
            "--yes",
            "--no-check-update",
            "--no-show-model-warnings",
            "--read",
            str(ROOT / "MISSION.md"),
            "--read",
            str(ROOT / "STATE.md"),
            "--message",
            msg,
            "--exit",
        ]

        log(f"Episode {iteration} starting (~{remaining}s left in start window)...")
        subprocess.run(cmd, check=False)
        episodes_run += 1
        time.sleep(1)

    log(
        f"Sprint scheduling window ended: {episodes_run} episode run(s). See STATE.md and SESSION_LOG.txt"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
