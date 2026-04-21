# State (handoff)

## Direction (latest)

- **Perplexity / NLL source**: Switched from LM Studio API to local Hugging Face GPT-2 (`gpt2`).
- **Implementation**: `src/perplexity_llm.py` now uses `GPT2LMHeadModel` and `GPT2Tokenizer`. 
- **Caching**: Results are cached in `cache/gpt2_nll_cache.jsonl` using SHA-256 hashes of the input text.
- **Pipeline**: The interface for `PerplexityClient` remains unchanged, so `src/evaluator.py`, `demo.py`, and `scripts/sanity_check.py` are compatible.

## Data

- `data/raid_sample.jsonl` — 4k rows when present.

## Execution Steps (Required)

1. **Install dependencies**:
   `pip install torch transformers`

2. **Run Sanity Check**:
   `PYTHONPATH=. python3 scripts/sanity_check.py`
   *This verifies that GPT-2 is producing varying NLLs and the threshold file exists.*

3. **Run Evaluation**:
   `PYTHONPATH=. python3 src/evaluator.py`
   *This will generate `results/metrics_run.txt` and update `results/threshold.json` based on local GPT-2 scores.*

4. **Verify Demo**:
   `python3 demo.py "Your sample text here"`

## Metrics (To be filled after running evaluator.py)

- Model: `gpt2`
- Mean Human FD: [TBD]
- Mean AI FD: [TBD]
- Test Accuracy: [TBD]
