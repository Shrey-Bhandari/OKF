"""
LLM client for answer generation.

Supports:
  - Ollama (default, local, free)
  - None / mock mode (when Ollama is unavailable)

Never calls a paid API.
Never automatically falls back to a paid provider.
Never assumes free-tier quotas are unlimited.

If Ollama is unavailable:
  - Ingestion, indexing, and retrieval still run.
  - Generation returns a placeholder with a clear "generation unavailable" message.
  - The experiment reports generation_available=False.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import requests

logger = logging.getLogger(__name__)


GENERATION_UNAVAILABLE_MSG = "[GENERATION UNAVAILABLE: Ollama not reachable]"


@dataclass
class GenerationResult:
    answer: str
    model: str
    prompt_tokens: int        # approximate
    completion_tokens: int    # approximate
    generation_latency: float
    generation_available: bool
    api_cost_usd: float = 0.0  # always 0 for local Ollama


class OllamaClient:
    """
    Thin client for the Ollama local LLM server.

    API endpoint: POST /api/generate
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "qwen2.5:3b",
        temperature: float = 0.0,
        max_new_tokens: int = 256,
        timeout: int = 120,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.timeout = timeout
        self._available: bool | None = None  # cached availability check

    def is_available(self) -> bool:
        """Check whether Ollama is reachable and the model is available."""
        if self._available is not None:
            return self._available
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if resp.status_code == 200:
                models = [m["name"] for m in resp.json().get("models", [])]
                # Accept exact match or model without tag
                base_model = self.model.split(":")[0]
                self._available = any(
                    m == self.model or m.startswith(base_model + ":") or m == base_model
                    for m in models
                )
                if not self._available:
                    logger.warning(
                        "Ollama is running but model '%s' not found. "
                        "Available: %s. Run: ollama pull %s",
                        self.model, models, self.model,
                    )
            else:
                self._available = False
        except Exception as exc:
            logger.warning("Ollama not reachable at %s: %s", self.base_url, exc)
            self._available = False
        return self._available

    def generate(self, prompt: str) -> GenerationResult:
        """
        Generate an answer given a fully-formed prompt.

        Returns GenerationResult; if Ollama is unavailable, returns a
        result with generation_available=False and a clear placeholder answer.
        """
        if not self.is_available():
            return GenerationResult(
                answer=GENERATION_UNAVAILABLE_MSG,
                model=self.model,
                prompt_tokens=len(prompt.split()),
                completion_tokens=0,
                generation_latency=0.0,
                generation_available=False,
                api_cost_usd=0.0,
            )

        t0 = time.perf_counter()
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_new_tokens,
            },
        }

        try:
            resp = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            answer = data.get("response", "").strip()
            latency = time.perf_counter() - t0

            return GenerationResult(
                answer=answer,
                model=self.model,
                prompt_tokens=data.get("prompt_eval_count", len(prompt.split())),
                completion_tokens=data.get("eval_count", len(answer.split())),
                generation_latency=latency,
                generation_available=True,
                api_cost_usd=0.0,
            )
        except Exception as exc:
            logger.error("Ollama generation failed: %s", exc)
            self._available = None  # reset cache for next check
            return GenerationResult(
                answer=GENERATION_UNAVAILABLE_MSG,
                model=self.model,
                prompt_tokens=len(prompt.split()),
                completion_tokens=0,
                generation_latency=time.perf_counter() - t0,
                generation_available=False,
                api_cost_usd=0.0,
            )


def build_llm_client(config: dict) -> OllamaClient:
    """Construct an OllamaClient from an experiment config dict."""
    gen_cfg = config.get("generation", {})
    return OllamaClient(
        base_url=gen_cfg.get("ollama_base_url", "http://localhost:11434"),
        model=gen_cfg.get("model", "qwen2.5:3b"),
        temperature=float(gen_cfg.get("temperature", 0.0)),
        max_new_tokens=int(gen_cfg.get("max_new_tokens", 256)),
        timeout=int(gen_cfg.get("timeout_seconds", 120)),
    )
