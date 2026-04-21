# State (handoff)

## Known issues the next episodes must fix / verify

1. **`results/threshold.json`** may be truncated or invalid — regenerate with valid JSON after a successful eval.
2. **`PerplexityClient`**: `max_tokens=0` breaks LM Studio; **`logprobs` may be null** on `/v1/completions` — must confirm real NLLs or change API.
3. **Default `PERPLEXITY_MODEL`** must match **`/v1/models`** (e.g. `google/gemma-4-31b`).
4. **MISSION.md** now requires **`scripts/sanity_check.py`**, captured metrics in **`results/metrics_run.txt`**, and rigorous validation — implement and run.

## Data

- `data/raid_sample.jsonl` — 4k rows if present.
