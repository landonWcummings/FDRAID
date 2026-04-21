# State (handoff)

## Direction (latest)

- **Perplexity / NLL must come from Hugging Face GPT-2** (`gpt2` or env), not LM Studio logprobs.
- Refactor or replace `src/perplexity_llm.py` (OpenAI client) with a **local GPT-2 scorer**.
- Keep **`src/fractal_analysis.py`** weighted walk + Higuchi; update **`evaluator.py`**, **`demo.py`**, **`sanity_check.py`**, viz.
- Run **`evaluate()`**, write **`results/metrics_run.txt`**, fix **`threshold.json`**.

## Data

- `data/raid_sample.jsonl` — 4k rows when present.
