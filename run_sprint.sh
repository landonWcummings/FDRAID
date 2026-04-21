#!/usr/bin/env bash
# 20-minute aider sprint (default) — RAID fractal / AI-vs-human pipeline.
# Uses LM Studio via ../aider_lmstudio.sh; override model with AIDER_LMSTUDIO_MODEL.

set -euo pipefail
cd "$(dirname "$0")"

export AIDER_CHECK_UPDATE="${AIDER_CHECK_UPDATE:-false}"
# Prefer Gemma for this project unless overridden
export AIDER_LMSTUDIO_MODEL="${AIDER_LMSTUDIO_MODEL:-lm_studio/google/gemma-4-31b}"

git config user.email "${GIT_AUTHOR_EMAIL:-aider-raid@local}" 2>/dev/null || true
git config user.name "${GIT_AUTHOR_NAME:-Aider RAID}" 2>/dev/null || true

if [[ ! -d .git ]]; then
  git init -q
  git add MISSION.md STATE.md download_raid_sample.py verify_viz.py run_sprint.py run_sprint.sh 2>/dev/null || true
  git commit -q -m "init raid fractal detector sprint" || true
fi

exec python3 ./run_sprint.py "$@"
