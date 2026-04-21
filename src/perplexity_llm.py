import os
import json
import hashlib
from pathlib import Path
from typing import List, Tuple
from openai import OpenAI

class PerplexityClient:
    """
    Handles per-token perplexity (NLL) extraction from a local LLM via 
    an OpenAI-compatible API (e.g., LM Studio).
    """
    def __init__(self):
        self.api_base = os.environ.get("LM_STUDIO_API_BASE", "http://127.0.0.1:1234/v1")
        self.api_key = os.environ.get("OPENAI_API_KEY", "lm-studio")
        self.model = os.environ.get("PERPLEXITY_MODEL", "model-identifier")
        self.cache_path = Path("cache/perplexity_cache.jsonl")
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Confirm critical values on initialization
        print(f"[PerplexityClient] Initialized with Model: {self.model}")
        print(f"[PerplexityClient] API Base: {self.api_base}")
        
        self.client = OpenAI(base_url=self.api_base, api_key=self.api_key)
        
        # Load cache into memory once to avoid O(N^2) disk reads during evaluation
        self._cache = self._load_cache()

    def _get_text_hash(self, text: str) -> str:
        return hashlib.sha256(text.encode('utf-8')).hexdigest()

    def _load_cache(self) -> dict:
        cache = {}
        if self.cache_path.exists():
            with open(self.cache_path, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        entry = json.loads(line)
                        cache[entry['hash']] = entry['nlls']
                    except json.JSONDecodeError:
                        continue
        return cache

    def _save_to_cache(self, text_hash: str, nlls: List[float]):
        # Update memory cache
        self._cache[text_hash] = nlls
        # Append to disk cache
        with open(self.cache_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps({"hash": text_hash, "nlls": nlls}) + "\n")

    def get_per_token_nll(self, text: str) -> List[float]:
        """
        Returns a list of Negative Log Likelihoods (NLL) for each token in the text.
        PPL = exp(NLL).
        """
        if not text.strip():
            return []

        text_hash = self._get_text_hash(text)
        if text_hash in self._cache:
            return self._cache[text_hash]

        try:
            # We use completions endpoint to get logprobs for the input sequence.
            # max_tokens=0 is rejected by LM Studio; using 1 as a safe minimum.
            response = self.client.completions.create(
                model=self.model,
                prompt=text,
                max_tokens=1, 
                echo=True, 
                logprobs=1
            )

            # Extract the logprob of the token that was actually present in the text
            if not response.choices or not response.choices[0].logprobs:
                raise RuntimeError("API returned no logprobs. Ensure the model supports them.")

            logprobs_data = response.choices[0].logprobs.token_logprobs
            
            # Filter out None values (which occur at the start or end sometimes)
            nlls = [-lp for lp in logprobs_data if lp is not None]
            
            if not nlls:
                raise RuntimeError("Extracted NLL list is empty.")

            self._save_to_cache(text_hash, nlls)
            return nlls

        except Exception as e:
            # Refuse to treat silent fallbacks as success. 
            # Raise the error so it's visible in logs/sanity checks.
            raise RuntimeError(f"API Error fetching PPL for text: {e}")
