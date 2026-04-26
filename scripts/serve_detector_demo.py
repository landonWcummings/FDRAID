#!/usr/bin/env python3
"""
Local web demo for the RAID fractal detector.

Usage (from repo root):
  PYTHONPATH=. python3 scripts/serve_detector_demo.py

Then open http://127.0.0.1:8010/
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import anyio
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from src.classifier import LogisticModel
from src.demo_features import combined_baseline_medianp_boxfd_angle
from src.features import vectorize_feature_dicts
from src.fractal_analysis import nll_to_angle_walk
from src.perplexity_llm import PerplexityClient


ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "web"
BUNDLE_PATH = Path(os.environ.get("WEB_DETECTOR_BUNDLE", str(WEB_DIR / "detector_bundle.json")))


_client: Optional[PerplexityClient] = None
_model: Optional[LogisticModel] = None
_bundle_meta: Dict[str, Any] = {}
_nll_global_mean: float = 0.0
_nll_global_std: float = 1.0
_threshold: float = 0.5
_lock = asyncio.Lock()


def _load_bundle() -> None:
    global _model, _bundle_meta, _nll_global_mean, _nll_global_std, _threshold, _client
    if not BUNDLE_PATH.exists():
        raise FileNotFoundError(
            f"Missing detector bundle at {BUNDLE_PATH}. "
            "Run: PYTHONPATH=. python3 scripts/train_web_detector_model.py"
        )
    payload = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))
    _model = LogisticModel.from_dict(payload["model"])
    _bundle_meta = payload.get("meta", {})
    _threshold = float(_bundle_meta.get("threshold", 0.5))
    stats = payload.get("nll_global", {}) or {}
    _nll_global_mean = float(stats.get("mean", 0.0))
    _nll_global_std = float(stats.get("std", 1.0)) or 1.0

    # Ensure the live scorer matches the bundle training configuration.
    bundle_max_tokens = int(_bundle_meta.get("gpt2_max_tokens") or os.environ.get("GPT2_MAX_TOKENS", "768"))
    if os.environ.get("GPT2_MAX_TOKENS") != str(bundle_max_tokens):
        os.environ["GPT2_MAX_TOKENS"] = str(bundle_max_tokens)
        _client = None


def _get_client() -> PerplexityClient:
    global _client
    if _client is None:
        _client = PerplexityClient()
    return _client


def _global_z_nlls(nlls: List[float]) -> List[float]:
    std = _nll_global_std if _nll_global_std > 1e-12 else 1.0
    return [float((n - _nll_global_mean) / std) for n in nlls]


def _analyze_sync(text: str) -> Dict[str, Any]:
    client = _get_client()
    if _model is None:
        raise RuntimeError("Model not loaded")

    full_encoding = client.tokenizer(text, add_special_tokens=False)
    full_token_count = int(len(full_encoding.get("input_ids", []) or []))

    scores = client.get_token_scores(text)
    nlls = scores.get("nlls", [])
    tokens = scores.get("tokens", [])

    feats = combined_baseline_medianp_boxfd_angle(scores)
    x, names = vectorize_feature_dicts([feats], _model.feature_names)
    p_ai = float(_model.predict_proba(x)[0])
    pred = "AI" if p_ai >= _threshold else "Human"

    gz = _global_z_nlls(nlls)
    angle = nll_to_angle_walk(nlls)
    angle_x = angle[:, 0].astype(float).tolist()
    angle_y = angle[:, 1].astype(float).tolist()

    return {
        "meta": {
            "gpt2_model": client.model_name,
            "gpt2_max_tokens": client.max_tokens,
            "threshold": _threshold,
            "bundle_meta": _bundle_meta,
            "full_token_count": full_token_count,
            "scored_token_count": int(len(nlls)),
            "truncated": bool(full_token_count > client.max_tokens),
        },
        "prediction": {"label": pred, "p_ai": p_ai},
        "series": {
            "token_index": list(range(len(gz))),
            "global_z_nll": gz,
            "tokens": tokens,
            "angle_walk_x": angle_x,
            "angle_walk_y": angle_y,
        },
    }


async def analyze_endpoint(request: Request) -> Response:
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Expected JSON body"}, status_code=400)
    text = (body.get("text") or "").strip()
    if not text:
        return JSONResponse({"error": "text is empty"}, status_code=400)

    async with _lock:
        result = await anyio.to_thread.run_sync(_analyze_sync, text)

    return JSONResponse(result)


async def health_endpoint(_: Request) -> Response:
    client = _get_client()
    return JSONResponse(
        {
            "ok": True,
            "bundle_path": str(BUNDLE_PATH),
            "gpt2_model": client.model_name,
            "gpt2_max_tokens": client.max_tokens,
            "feature_count": len(_model.feature_names) if _model else None,
        }
    )


routes = [
    Route("/api/analyze", analyze_endpoint, methods=["POST"]),
    Route("/api/health", health_endpoint, methods=["GET"]),
    Mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web"),
]

app = Starlette(routes=routes)


def main() -> None:
    import uvicorn

    _load_bundle()
    host = os.environ.get("WEB_HOST", "127.0.0.1")
    port = int(os.environ.get("WEB_PORT", "8010"))
    print(f"Serving demo on http://{host}:{port}/")
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
