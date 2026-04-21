# RAID → 1D line → fractal dimension → AI vs human (heuristic)

## Data (local)

- **`data/raid_sample.jsonl`** — balanced sample from Hugging Face **`liamdugan/raid`** (train split, streamed). Each line is JSON with at least:
  - `text` — paragraph-length body (`generation` in RAID)
  - `is_human` — `true` if `model == "human"`, else machine-generated
  - `model`, `domain`, `attack` — metadata

If missing, run: `python3 download_raid_sample.py`

## Goal

Build a **small, testable system** that:

1. **Paragraph → 1D series (“the line”)**  
   Turn an input paragraph into a numeric sequence (you choose the encoding: e.g. word-length walk, cumulative character code mod, rolling entropy of tokens, etc.). Document the mapping in code comments.

2. **Visualize**  
   Produce **at least one** self-contained **HTML** report (preferred) or exported image under `results/` that plots example series for **human vs AI** excerpts from the sample. The human should see the difference visually.

3. **Fractal dimension**  
   Implement **one** standard estimator on the 1D series (e.g. **Higuchi fractal dimension** or **box-counting** on an embedded curve). Reuse a minimal numpy/scipy implementation or cite the algorithm in comments.

4. **Classifier (heuristic)**  
   From labeled rows in `raid_sample.jsonl`, learn simple **thresholds or a linear rule** on fractal dimension (optionally plus 1–2 cheap features) to guess **AI vs human**. Report approximate accuracy on a **held-out slice** of the JSONL (e.g. last 20% as test).

5. **End-to-end demo**  
   A single command (e.g. `python3 -m ...` or `python3 demo.py "Your paragraph..."`) that prints **predicted label + FD + path to latest HTML viz**.

## Constraints

- Keep dependencies light: **numpy** ok; **matplotlib** optional if HTML viz is primary.
- **Test** on real rows from `raid_sample.jsonl`; log or plot outcomes.
- **Update `STATE.md`** each episode with commands run, file paths, and what’s left.

## Reference

- RAID: [liamdugan/raid](https://huggingface.co/datasets/liamdugan/raid) · [paper](https://aclanthology.org/2024.acl-long.674/)
