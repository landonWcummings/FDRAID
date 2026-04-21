#!/usr/bin/env python3
"""
Aider sprint for RAID fractal detector project.

- SPRINT_TOTAL_SECONDS default **1800** (30 min window for starting new episodes).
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
    total = int(os.environ.get("SPRINT_TOTAL_SECONDS", "1800"))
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

**Schedule:** ~{remaining}s remain in the **30-minute start window** for new episodes (this run is not aborted mid-generation).

Read **MISSION.md** (updated) and **STATE.md**. Priority: **validation and rigorous testing** — not just new features.

**You must:**

1. **Confirm all critical values**: model id vs `/v1/models`, API parameters (e.g. max_tokens >= 1 for LM Studio), real non-null logprobs/NLL or a documented fallback with honest limitations.
2. **Implement `scripts/sanity_check.py`** (or pytest) per MISSION — assert perplexity output is real, and `results/threshold.json` is valid JSON with threshold + human_is_higher.
3. **Fix** broken **`results/threshold.json`**, **`PerplexityClient`** fallbacks that hide API failure, and **NumPy JSON** issues.
4. **Run full pipeline** and save **verbatim** metrics to **`results/metrics_run.txt`** (mean FDs, threshold, accuracy, train/test sizes, seed).
5. **Run sanity_check** after changes; document exact commands in **STATE.md**.

Do not report accuracy until NLLs are verified or MISSION’s `VALIDATION.md` explains limitations."""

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
