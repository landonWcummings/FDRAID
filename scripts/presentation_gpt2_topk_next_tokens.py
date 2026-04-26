#!/usr/bin/env python3
"""
Build a Matplotlib figure for talks:

1) For a given *prefix* string, show GPT-2's next-token distribution (softmax) at the
   final timestep: bar chart of top-10, bar chart of top-100.
2) For a *full* sentence, plot per-token surprisal (NLL) for each predicted token
   t_i, defined as -log p(t_i | t_<i) under GPT-2.

This matches the idea used in the detector: surprisal is a property of the *realized*
next token, while "top-k plots" show what the model thought was likely *before* the
next token is chosen (here: we do not actually sample; we only visualize the model).
"""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer


def _load(model_name: str) -> tuple[GPT2Tokenizer, GPT2LMHeadModel, torch.device]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name)
    model.eval()
    model.to(device)
    return tok, model, device


def _ascii_label(s: str) -> str:
    """Render arbitrary strings in pure ASCII (avoids font glyph issues in PNGs)."""
    return s.encode("unicode_escape", errors="backslashreplace").decode("ascii")


def prettify_gpt2_bpe_token(tok: str) -> str:
    """
    Make GPT-2 BPE output easier to read in figures.

    GPT-2 BPE often uses "Ġ" to indicate a space boundary and "Ċ" for newline-ish pieces.
    We also force ASCII for matplotlib tick labels to avoid missing-font issues.
    """
    t = tok.replace("Ċ", "<newline>")
    # Drop GPT-2's leading space marker rather than printing an explicit "<space>" tag.
    while t.startswith("Ġ"):
        t = t[1:]

    if "\ufffd" in t:
        t = t.replace("\ufffd", "<U+FFFD>")

    if not t.isprintable() or not all(ord(c) < 128 for c in t):
        t = _ascii_label(t)

    t = re.sub(r"\s+", " ", t).strip()
    if not t:
        t = "<empty>"
    if len(t) > 40:
        t = t[:37] + "..."
    return t


@torch.no_grad()
def next_token_topk(
    model: GPT2LMHeadModel,
    tokenizer: GPT2Tokenizer,
    device: torch.device,
    text: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (top_ids, top_probs) for the distribution over the *next* token after `text`."""
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024).to(device)
    logits = model(**inputs).logits[0, -1]  # (V,)
    probs = torch.softmax(logits, dim=-1)
    p = probs.cpu().numpy()
    idx = np.argsort(-p)
    return idx, p[idx], logits.cpu().numpy()[idx], np.arange(p.size, dtype=int)[idx]


@torch.no_grad()
def per_token_nlls(
    model: GPT2LMHeadModel,
    tokenizer: GPT2Tokenizer,
    device: torch.device,
    text: str,
) -> tuple[list[str], np.ndarray]:
    """
    NLL for each *observed* token (standard causal LM scoring; aligned with the detector):
      NLL(t_i) = -log p(t_i | t_<i) for i>=1
    The first BPE token has no in-string prior context, so the implementation drops it.
    """
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024).to(device)
    input_ids = inputs["input_ids"]
    logits = model(input_ids).logits
    shift_logits = logits[0, :-1, :]
    shift_labels = input_ids[0, 1:]
    log_probs = torch.log_softmax(shift_logits, dim=-1)
    nlls = (-log_probs[range(len(shift_labels)), shift_labels]).cpu().numpy()
    toks = tokenizer.convert_ids_to_tokens(shift_labels.cpu().tolist())
    return toks, nlls


def _barh(ax, labels: list[str], values: np.ndarray, title: str) -> None:
    y = np.arange(len(labels))
    ax.barh(y, values, color="#1f6feb")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Probability (softmax)")
    ax.set_title(title, fontsize=11)
    ax.grid(True, axis="x", alpha=0.3)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default=os.environ.get("GPT2_PERPLEXITY_MODEL", "gpt2"),
        help="HF model id, e.g. gpt2, gpt2-medium",
    )
    parser.add_argument(
        "--prefix",
        default="The quick brown fox jumps over the",
        help="String whose *next* token distribution is plotted (top-10 and top-100).",
    )
    parser.add_argument(
        "--full",
        default="The quick brown fox jumps over the lazy dog, and the numbers 123 are easy for language models to score token-by-token.",
        help="Full string used for the per-token surprisal (NLL) line plot below.",
    )
    parser.add_argument(
        "--out",
        default="results/presentation_gpt2_topk_and_surprisal.png",
        help="Output PNG path (relative to repo or absolute).",
    )
    parser.add_argument(
        "--no-prettify",
        action="store_true",
        help="If set, label bars with raw GPT-2 BPE tokens (may include Ġ, bytes, etc.).",
    )
    args = parser.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    tok, model, device = _load(args.model)
    all_ids, all_desc_probs, all_desc_logits, all_rank = next_token_topk(
        model, tok, device, args.prefix
    )
    if all_desc_probs[0] <= 0:
        raise RuntimeError("Invalid probability mass")

    top10_ids = all_ids[:10]
    top10_toks = tok.convert_ids_to_tokens(top10_ids.tolist())
    top10_p = all_desc_probs[:10]

    top100_ids = all_ids[:100]
    top100_toks = tok.convert_ids_to_tokens(top100_ids.tolist())
    top100_p = all_desc_probs[:100]

    def label_for_bar(t: str) -> str:
        if args.no_prettify:
            return _ascii_label(t)
        return prettify_gpt2_bpe_token(t)

    toks, nlls = per_token_nlls(model, tok, device, args.full)

    fig = plt.figure(figsize=(14, 10), dpi=200)
    gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 2.2, 1.1], hspace=0.45)

    ax0 = fig.add_subplot(gs[0, 0])
    _barh(
        ax0,
        [label_for_bar(t) for t in top10_toks],
        top10_p,
        title="GPT-2 next-token distribution: top-10 (after the prefix text on the suptitle)",
    )

    ax1 = fig.add_subplot(gs[1, 0])
    y = np.arange(len(top100_toks))
    ax1.barh(y, top100_p, color="#1f6feb", linewidth=0)
    ax1.set_yticks(y)
    ax1.set_yticklabels([label_for_bar(t) for t in top100_toks], fontsize=6)
    ax1.invert_yaxis()
    ax1.set_xlabel("Probability (softmax)")
    ax1.set_title("GPT-2 next-token distribution: top-100", fontsize=11)
    ax1.grid(True, axis="x", alpha=0.3)

    ax2 = fig.add_subplot(gs[2, 0])
    ax2.plot(nlls, color="#0c7c59", linewidth=1.6)
    ax2.set_xlabel("Index i of predicted token t_i in the full string (BPE tokens, not words)")
    ax2.set_ylabel("NLL = -log p(t_i | t_<i)  (nats)")
    ax2.set_title("Per-token surprisal along the full sentence (for tokens with prior context)", fontsize=11)
    ax2.grid(True, alpha=0.3)

    fig.suptitle(
        f"Model: {args.model} | Next-token position is right after: {args.prefix!r}\n"
        f"Y-axis labels are GPT-2 BPE token strings (leading 'Ġ' space markers are stripped for display).\n"
        f"(Top-100 plot is the same timestep as top-10.)",
        fontsize=10,
    )
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(out.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
