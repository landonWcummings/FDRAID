# RAID → LLM perplexity “line” → fractal dimension → AI vs human

## Data (local)

- **`data/raid_sample.jsonl`** — balanced sample from **`liamdugan/raid`**. Fields: `text`, `is_human`, `model`, …  
- Regenerate: `python3 download_raid_sample.py`

## Core idea (required)

1. **Use the local LLM** (LM Studio OpenAI-compatible API — same stack as aider: `http://127.0.0.1:1234/v1` or env) to score **per-word** (or per–space-separated token) **surprise** / **negative log-likelihood** / **perplexity** under the loaded model.  
   - Document which endpoint you use (`/v1/chat/completions` with `logprobs` if available, or another supported LM Studio API).  
   - Handle long paragraphs: batching, truncation policy, or sliding windows — document tradeoffs.

2. **Build a 1D series (“the line”) from words**  
   - At minimum include **incremental perplexity change** (or NLL change) word-to-word: e.g. \(\Delta_i = \mathrm{PPL}_i - \mathrm{PPL}_{i-1}\) or \(\Delta_i = \mathrm{NLL}_i - \mathrm{NLL}_{i-1}\).  
   - You may combine with cumulative sums or detrending; **explain in code comments**.

3. **Tie perplexity to fractal dimension (design rule)**  
   - **Encourage: higher perplexity → higher FD** on the constructed series.  
   - Implement an explicit **monotone scaling** of the walk so regions/steps with **larger perplexity** swing the trajectory more (e.g. amplitude weight \(w_i\) increasing in \(\mathrm{PPL}_i\) before cumsum / before Higuchi).  
   - State the formula in `MISSION` follow-up in `STATE.md` / module docstring.

4. **Fractal dimension**  
   - Higuchi (or box-counting) on the **final** 1D series derived in step 3.

5. **Classifier + eval**  
   - Same as before: train a simple threshold (or linear rule) on FD using 80/20 split on `raid_sample.jsonl`, report test accuracy.  
   - **Cache** expensive LLM perplexity calls (e.g. `cache/perplexity_cache.sqlite` or JSONL keyed by text hash) so `evaluate` can be re-run.

6. **Viz**  
   - HTML under `results/`: plot **perplexity series** and/or **weighted walk** for one human vs one AI sample; label axes.

7. **Demo**  
   - `python3 demo.py "paragraph"` → calls LLM for perplexities, builds series, FD, prediction, refreshes viz path.

## Env (suggested)

- `OPENAI_API_BASE` / `LM_STUDIO_API_BASE` — LM Studio server  
- `OPENAI_API_KEY` — dummy if unused  
- `PERPLEXITY_MODEL` — model id as exposed by `/v1/models` (e.g. Gemma)

## Constraints

- **numpy** ok; **openai** client or **httpx** for API calls ok.  
- **Update `STATE.md` every episode** with commands, cache paths, and accuracy.

## Reference

- RAID: [liamdugan/raid](https://huggingface.co/datasets/liamdugan/raid)
