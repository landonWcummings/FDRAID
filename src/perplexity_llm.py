import os
import json
import hashlib
from pathlib import Path
from typing import Dict, List
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

class PerplexityClient:
    """
    Handles per-token perplexity (NLL) extraction using a local GPT-2 model.
    Computes Negative Log Likelihood (NLL) for each token given the preceding context.
    
    Formula:
        For a sequence of tokens [t_0, t_1, ..., t_n], we compute:
        NLL(t_i) = -log P(t_i | t_0, ..., t_{i-1})
        
        The resulting series is a 1D vector of length N-1 (since the first token has no context).
    
    BPE Boundaries:
        This implementation operates on raw BPE tokens provided by the GPT-2 tokenizer.
        No aggregation to word-level is performed; the fractal dimension is calculated
        directly on the per-token NLL sequence.
    """
    def __init__(self):
        # Model selection from environment or default to 'gpt2'
        self.model_name = os.environ.get("GPT2_PERPLEXITY_MODEL", "gpt2")
        self.max_tokens = int(os.environ.get("GPT2_MAX_TOKENS", "768"))
        self.compute_token_stats = os.environ.get("GPT2_TOKEN_STATS", "1") != "0"
        self.cache_path = Path("cache/gpt2_nll_cache.jsonl")
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        
        print(f"[PerplexityClient] Loading local model: {self.model_name}...")
        try:
            self.tokenizer = GPT2Tokenizer.from_pretrained(self.model_name)
            self.model = GPT2LMHeadModel.from_pretrained(self.model_name)
            self.model.eval()
            # Move to GPU if available
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model.to(self.device)
        except Exception as e:
            raise RuntimeError(f"Failed to load GPT-2 model {self.model_name}: {e}")

        print(f"[PerplexityClient] Initialized on device: {self.device}")
        
        # Load cache into memory
        self._cache = self._load_cache()

    def _get_text_hash(self, text: str) -> str:
        payload = f"{self.model_name}\0{self.max_tokens}\0{text}"
        return hashlib.sha256(payload.encode('utf-8')).hexdigest()

    def _load_cache(self) -> dict:
        cache = {}
        if self.cache_path.exists():
            with open(self.cache_path, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        entry = json.loads(line)
                        if "hash" not in entry:
                            continue
                        if "scores" in entry:
                            cache[entry["hash"]] = entry["scores"]
                        elif "nlls" in entry:
                            cache[entry["hash"]] = {"nlls": entry["nlls"]}
                    except json.JSONDecodeError:
                        continue
        return cache

    def _save_to_cache(self, text_hash: str, scores: Dict[str, List[float]]):
        self._cache[text_hash] = scores
        with open(self.cache_path, 'a', encoding='utf-8') as f:
            f.write(
                json.dumps(
                    {
                        "hash": text_hash,
                        "model": self.model_name,
                        "max_tokens": self.max_tokens,
                        "scores": scores,
                    }
                )
                + "\n"
            )

    def get_per_token_nll(self, text: str) -> List[float]:
        """
        Returns a list of Negative Log Likelihoods (NLL) for each token in the text.
        For a sequence of N tokens, this returns N-1 values as the first token 
        has no prior context within the string.
        """
        if not text.strip():
            return []

        return self.get_token_scores(text)["nlls"]

    def get_token_scores(self, text: str) -> Dict[str, List[float]]:
        """Return per-token NLL plus GPT-2 rank/entropy features when enabled."""
        if not text.strip():
            return {"nlls": [], "ranks": [], "entropies": [], "tokens": []}

        text_hash = self._get_text_hash(text)
        cached = self._cache.get(text_hash)
        if cached and "nlls" in cached:
            if not self.compute_token_stats or ("ranks" in cached and "entropies" in cached):
                return cached

        try:
            # Tokenize input
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_tokens,
            ).to(self.device)
            input_ids = inputs["input_ids"]

            with torch.no_grad():
                outputs = self.model(input_ids)
                logits = outputs.logits

            # Shift logits and labels to align prediction with target
            # Logits at index i predict token at index i+1
            shift_logits = logits[0, :-1, :].contiguous()
            shift_labels = input_ids[0, 1:].contiguous()

            # Compute log-softmax for the vocabulary dimension
            log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)
            
            # Extract the log-probability of the actual token that occurred
            # gather(dim=1, index=labels) picks the value at the label's index
            token_log_probs = log_probs[range(len(shift_labels)), shift_labels]
            
            # NLL is -log(P)
            nlls = (-token_log_probs).cpu().tolist()

            scores: Dict[str, List[float]] = {
                "nlls": [float(x) for x in nlls],
                "tokens": self.tokenizer.convert_ids_to_tokens(shift_labels.cpu().tolist()),
            }

            if self.compute_token_stats:
                actual_logits = shift_logits[range(len(shift_labels)), shift_labels].unsqueeze(1)
                ranks = (shift_logits > actual_logits).sum(dim=1) + 1
                probs = torch.softmax(shift_logits, dim=-1)
                entropies = -(probs * log_probs).sum(dim=-1)
                scores["ranks"] = [int(x) for x in ranks.cpu().tolist()]
                scores["entropies"] = [float(x) for x in entropies.cpu().tolist()]
            
            if not nlls:
                raise RuntimeError("Computed NLL list is empty.")

            self._save_to_cache(text_hash, scores)
            return scores

        except Exception as e:
            raise RuntimeError(f"Local GPT-2 Error fetching PPL for text: {e}")
