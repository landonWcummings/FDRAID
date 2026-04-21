#!/usr/bin/env python3
"""Smoke test: write a self-contained HTML that draws a line plot (no LLM). Run before aider sprint."""
from __future__ import annotations

from pathlib import Path

OUT = Path(__file__).resolve().parent / "results" / "viz_gemma_smoke.html"


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    # Simple series: paragraph → fake 1D "profile" (char code cumulative)
    paragraph = "The quick brown fox jumps over the lazy dog. " * 3
    vals = []
    s = 0
    for i, c in enumerate(paragraph):
        s += ord(c) % 97
        vals.append(s + (i % 7) * 3)
    w, h = 800, 400
    xs = [i / max(1, len(vals) - 1) * (w - 40) + 20 for i in range(len(vals))]
    ys = [h - 20 - (v % (h - 40)) for v in vals]
    pts = ", ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"/><title>Viz smoke test</title></head>
<body style="font-family:system-ui;margin:20px;">
<h2>Visualization smoke test (pre–aider run)</h2>
<p>If you see a blue polyline below, HTML/SVG plotting works. Gemma is not required for this file.</p>
<svg width="{w}" height="{h}" style="background:#111;border-radius:8px;">
  <polyline fill="none" stroke="#4af" stroke-width="2" points="{pts}"/>
</svg>
<p style="color:#666;font-size:12px;">Points: {len(vals)}</p>
</body></html>"""
    OUT.write_text(html, encoding="utf-8")
    print(f"Wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
