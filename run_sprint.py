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

Read **MISSION.md** and **STATE.md** (via --read). **Refactor the RAID pipeline** to match the new mission:

1. **Call the local LLM** (LM Studio OpenAI-compatible API — see MISSION for env vars) to get **per-word perplexity or NLL**; build a **1D series** from **incremental perplexity gain/loss** between consecutive words (document the exact formula).
2. **Design the series so higher perplexity tends to yield higher fractal dimension**: use an explicit **monotone amplitude weight** \(w(\mathrm{PPL})\) on the walk before Higuchi FD (MISSION explains intent).
3. Keep **Higuchi FD** (or box-counting) on the final weighted series; **cache** LLM responses so evaluation is repeatable.
4. **Visualize** perplexity + walk in **HTML** under `results/`; compare human vs AI snippets.
5. **Evaluator + demo** on `data/raid_sample.jsonl` (start with a **subset** if API is slow); report accuracy; **fix JSON bool** bugs (`bool(numpy_bool)`).

Update **STATE.md** every episode with commands, cache location, and metrics."""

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
