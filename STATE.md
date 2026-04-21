# State (handoff)

## Before episode 1

- `data/raid_sample.jsonl` is present (4k rows: human + AI).
- `results/viz_gemma_smoke.html` — preflight SVG line plot (proves browser viz works).
- **Next:** implement `paragraph → series → FD → rule` with tests and a `results/` report HTML.

## Commands

- Download / refresh sample: `python3 download_raid_sample.py`
- Viz preflight: `python3 verify_viz.py` then `open results/viz_gemma_smoke.html`
