# State (handoff)

## Current codebase

- Prior sprint: ASCII **cumulative-sum** walk + **Higuchi FD** (`src/fractal_analysis.py`) — **no LLM perplexity yet**.
- **`MISSION.md` is updated**: next work must use **LM Studio** to score **per-word perplexity / ΔPPL**, **weight the series so higher PPL → higher FD**, then retrain threshold + viz + demo.

## Data

- `data/raid_sample.jsonl` — 4k rows (regenerate with `download_raid_sample.py` if missing).

## Next episode should

1. Add `src/perplexity_llm.py` (or similar) calling local OpenAI-compatible API with logprobs / NLL.  
2. Replace or branch `text_to_series` to use **perplexity-weighted** walk; document scaling \(w(\mathrm{PPL})\).  
3. Add disk **cache** for API results.  
4. Fix **`results/threshold.json`**: use `bool(...)` for JSON if needed.  
5. Re-run `python3 -m src.evaluator` on a **subset** first if full 4k is too slow.
