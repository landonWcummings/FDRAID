#!/usr/bin/env python3
"""Download a balanced sample from liamdugan/raid for local experiments (streaming)."""
from __future__ import annotations

import json
import os
from pathlib import Path

TARGET_HUMAN = int(os.environ.get("RAID_SAMPLE_HUMAN", "2000"))
TARGET_AI = int(os.environ.get("RAID_SAMPLE_AI", "2000"))

OUT = Path(__file__).resolve().parent / "data" / "raid_sample.jsonl"


def main() -> int:
    from datasets import load_dataset

    OUT.parent.mkdir(parents=True, exist_ok=True)
    human, ai = 0, 0
    ds = load_dataset("liamdugan/raid", split="train", streaming=True)
    tmp = OUT.with_suffix(".jsonl.part")
    with tmp.open("w", encoding="utf-8") as f:
        for row in ds:
            text = (row.get("generation") or "").strip()
            if len(text) < 80:
                continue
            is_human = (row.get("model") == "human")
            if is_human and human >= TARGET_HUMAN:
                continue
            if not is_human and ai >= TARGET_AI:
                continue
            rec = {
                "id": row.get("id"),
                "is_human": is_human,
                "model": row.get("model"),
                "domain": row.get("domain"),
                "attack": row.get("attack"),
                "decoding": row.get("decoding") or row.get("decoding_strategy"),
                "text": text,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if is_human:
                human += 1
            else:
                ai += 1
            if human >= TARGET_HUMAN and ai >= TARGET_AI:
                break
    tmp.replace(OUT)
    print(f"Wrote {OUT} (human={human}, ai={ai}, lines={human+ai})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
