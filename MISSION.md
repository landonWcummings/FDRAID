# RAID → GPT-2 perplexity “line” → fractal dimension → AI vs human

## Data (local)

- **`data/raid_sample.jsonl`** — balanced sample from **`liamdugan/raid`**.  
- Regenerate: `python3 download_raid_sample.py`

## Perplexity source (required): **GPT-2 locally**

**LM Studio does not reliably expose token logprobs** for this project. Do **not** depend on OpenAI-compatible `logprobs` from LM Studio.

Instead, compute per-token **negative log-likelihood (NLL)** using **Hugging Face `transformers`** with a **GPT-2** checkpoint (default **`gpt2`**; optional `GPT2_PERPLEXITY_MODEL` env e.g. `gpt2-medium`).

- Load **`GPT2LMHeadModel`** + **`GPT2Tokenizer`**, encode text, run forward passes to get logits, compute **NLL of each observed token** given prior context (standard causal LM scoring).
- Document in code: formula, handling of BPE boundaries if you aggregate to “word-level” series.
- **Cache** computed NLL sequences to disk (e.g. `cache/gpt2_nll_cache.jsonl` keyed by text hash) so `evaluate()` is repeatable.

Dependencies: `torch`, `transformers` (pin loosely in `requirements-perplexity.txt` or comment in README).

## Core pipeline

1. **Paragraph → per-token NLL** via **GPT-2** (above).
2. **1D series**: incremental ΔNLL (or ΔPPL) + **monotone weight** w(PPL) so **higher perplexity tends to increase FD** on the weighted walk (same design intent as before).
3. **Higuchi FD** on that series.
4. Threshold classifier; **80/20** eval on `raid_sample.jsonl`; save **`results/metrics_run.txt`** and valid **`results/threshold.json`**.
5. **HTML** viz in `results/`; **`demo.py`** uses GPT-2 path for the input paragraph.

## Validation (required)

1. **`scripts/sanity_check.py`**: run from repo root (`PYTHONPATH=. python3 scripts/sanity_check.py` or `python3 -m` if you add `__main__`): assert GPT-2 returns **varying** NLLs on a fixed string; assert `threshold.json` parses.
2. **No fake constant NLL vectors** unless a clearly named **mock** used only in tests.
3. **Update `STATE.md`** with exact commands, `gpt2` variant, and **verbatim** metric lines.

## Aider / LM Studio

- **Aider** may still use **LM Studio** (Gemma) only as the **coding assistant** — that is separate from **perplexity scoring**, which must be **GPT-2 in-process**.

## Reference

- RAID: [liamdugan/raid](https://huggingface.co/datasets/liamdugan/raid)
