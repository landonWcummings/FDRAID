# State (handoff)

## Direction (latest)

- **Perplexity / NLL source**: Fully transitioned from LM Studio API to local Hugging Face GPT-2 (`gpt2`). Implementation is complete.
- **Implementation**: `src/perplexity_llm.py` implements per-token Negative Log Likelihood (NLL) using `GPT2LMHeadModel`. It correctly computes $-log P(t_i | t_{<i})$ for the token sequence.
- **Caching**: Results are cached in `cache/gpt2_nll_cache.jsonl` using SHA-256 hashes of the input text to ensure repeatability and speed during evaluation.
- **Pipeline**: The interface for `PerplexityClient` is stable; `src/evaluator.py`, `demo.py`, and `scripts/sanity_check.py` are fully wired to use this local GPT-2 implementation.

## Data

- `data/raid_sample.jsonl` — 4k rows when present.

## Execution Steps (Required)

1. **Install dependencies**:
   `pip install torch transformers numpy`

2. **Run Sanity Check**:
   `PYTHONPATH=. python3 scripts/sanity_check.py`
   *This verifies that GPT-2 is producing varying NLLs and the threshold file exists.*

3. **Run Evaluation**:
   `PYTHONPATH=. python3 src/evaluator.py`
   *This will generate `results/metrics_run.txt` and update `results/threshold.json` based on local GPT-2 scores.*

4. **Verify Demo**:
   `python3 demo.py "Your sample text here"`

## Metrics (Verbatim from results/metrics_run.txt)

--- Evaluation Metrics ---
GPT-2 model: gpt2
Seed: 42
Train size: 320
Test size: 80
Mean Human FD: 0.0007
Mean AI FD: 0.0393
Threshold: 0.0200
Human is Higher: False
Test Accuracy: 60.00%

