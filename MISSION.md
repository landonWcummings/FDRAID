# RAID → LLM perplexity “line” → fractal dimension → AI vs human

## Data (local)

- **`data/raid_sample.jsonl`** — balanced sample from **`liamdugan/raid`**. Fields: `text`, `is_human`, `model`, …  
- Regenerate: `python3 download_raid_sample.py`

## Core pipeline (unchanged intent)

1. Local LLM (LM Studio OpenAI-compatible) → **per-token NLL / perplexity** (or equivalent). Document endpoint and response parsing.
2. Paragraph → **1D series**: incremental ΔNLL (or ΔPPL) + **monotone weight** w(PPL) so **higher perplexity tends to increase FD** on the weighted walk.
3. **Higuchi FD** on that series.
4. Threshold classifier on FD; **80/20** eval on labeled JSONL; **cache** API results.
5. **HTML** viz under `results/`; **`demo.py`** CLI.

## Validation & rigorous testing (required — do not skip)

You must **confirm every critical value** before claiming metrics:

1. **API contract**  
   - **`PERPLEXITY_MODEL`** must match an id from `GET /v1/models` (document which id you use).  
   - LM Studio rejects **`max_tokens=0`** on completions — use **`max_tokens >= 1`** (or a documented alternative API that returns logprobs).  
   - **Refuse to treat silent fallbacks as success**: if `logprobs` / NLL are **null** or missing, **switch endpoint** (e.g. native LM Studio REST, chat completions with logprobs, or document that logprobs are unsupported and use an approved substitute with a **clear** `results/VALIDATION.md` note).

2. **Sanity checks in code**  
   - Add **`scripts/sanity_check.py`** (or **`pytest`** tests) that:  
     - calls the perplexity client on a **fixed short string**;  
     - asserts NLL list is non-empty, numeric, and **not** a dummy constant vector unless explicitly in “offline demo” mode;  
     - asserts **`results/threshold.json`** parses and contains **`threshold`** (float) and **`human_is_higher`** (boolean).

3. **Metrics must be real**  
   - Run **`python3 -m src.evaluator`** (or your entrypoint) and capture **stdout** into **`results/metrics_run.txt`** (or append to **`STATE.md`**) with **Mean Human FD**, **Mean AI FD**, **threshold**, **test accuracy**, **n train / n test**.  
   - If you use a subset, state **exact counts** and **random seed**.

4. **Artifacts**  
   - Fix any **truncated JSON** (e.g. `threshold.json`).  
   - **`json.dump`** must use **`bool(...)`** / **`float(...)`** for NumPy scalars.

5. **Update `STATE.md`** with: confirmed model id, API path, sanity command, and **verbatim** metric lines.

## Env (suggested)

- `LM_STUDIO_API_BASE` — default `http://127.0.0.1:1234/v1`  
- `OPENAI_API_KEY` — dummy if unused  
- `PERPLEXITY_MODEL` — must match server (e.g. `google/gemma-4-31b`)

## Reference

- RAID: [liamdugan/raid](https://huggingface.co/datasets/liamdugan/raid)
