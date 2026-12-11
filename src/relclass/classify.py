"""LLM relationship classifier with structured output, caching, abstention and cost tracking.

Each record is (corporate, startup, text). The model returns JSON:
    {"label": ..., "confidence": 0-1, "evidence": "...", "event_date": "YYYY-MM-DD" | null}

Design choices
--------------
* Definitions + edge rules live in taxonomy.py, so the prompt and the docs never drift apart.
* Below a confidence threshold the record is labelled `unclear` and routed to a human
  review queue instead of being written to the database. Precision over coverage.
* Responses are cached on a hash of (model, prompt version, input) so re-runs are free
  and results are reproducible.
* Token usage is recorded per call; cost per record = tokens x the prices you pass in.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Protocol

from .taxonomy import ABSTAIN, DEFINITIONS, EDGE_RULES, LABELS

PROMPT_VERSION = "v1"


def build_system_prompt() -> str:
    defs = "\n".join(f"- {k}: {v}" for k, v in DEFINITIONS.items())
    rules = "\n".join(f"- {r}" for r in EDGE_RULES)
    return (
        "You classify the business relationship between a CORPORATE and a STARTUP, "
        "based only on the TEXT provided.\n\n"
        f"Labels (choose exactly one):\n{defs}\n\n"
        f"Rules for hard cases:\n{rules}\n\n"
        "Return only a JSON object with keys: label (one of "
        f"{', '.join(LABELS)}), confidence (0 to 1), evidence (the shortest quote from the "
        "text that supports the label), event_date (YYYY-MM-DD if the text states when the "
        "relationship happened, else null)."
    )


def build_user_prompt(corporate: str, startup: str, text: str) -> str:
    return f"CORPORATE: {corporate}\nSTARTUP: {startup}\nTEXT: {text}"


@dataclass
class Prediction:
    record_id: str
    label: str            # final label after abstention
    raw_label: str        # what the model said
    confidence: float
    evidence: str
    event_date: str | None
    input_tokens: int
    output_tokens: int


class LLMClient(Protocol):
    model: str

    def complete(self, system: str, user: str) -> tuple[str, int, int]:
        """Return (text, input_tokens, output_tokens)."""


class AnthropicClient:
    def __init__(self, model: str | None = None) -> None:
        import anthropic  # imported lazily so tests do not need the SDK

        self.model = model or os.environ.get("RELCLASS_MODEL", "claude-haiku-5-5")
        self._client = anthropic.Anthropic()

    def complete(self, system: str, user: str) -> tuple[str, int, int]:
        resp = self._client.messages.create(
            model=self.model, max_tokens=300, temperature=0, system=system,
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        return text, resp.usage.input_tokens, resp.usage.output_tokens


class OpenAIClient:
    def __init__(self, model: str | None = None) -> None:
        from openai import OpenAI

        self.model = model or os.environ["RELCLASS_MODEL"]
        self._client = OpenAI()

    def complete(self, system: str, user: str) -> tuple[str, int, int]:
        resp = self._client.chat.completions.create(
            model=self.model, temperature=0, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        return (resp.choices[0].message.content or "",
                resp.usage.prompt_tokens, resp.usage.completion_tokens)


def parse_response(text: str) -> dict:
    """Pull the first JSON object out of a model response and validate it."""
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError(f"no JSON object in response: {text[:200]!r}")
    data = json.loads(match.group(0))
    label = str(data.get("label", "")).strip().lower()
    if label not in LABELS:
        raise ValueError(f"unknown label {label!r}")
    conf = float(data.get("confidence", 0))
    return {
        "label": label,
        "confidence": max(0.0, min(1.0, conf)),
        "evidence": str(data.get("evidence") or ""),
        "event_date": data.get("event_date") or None,
    }


class Classifier:
    def __init__(self, client: LLMClient, threshold: float = 0.7,
                 cache_path: str | Path | None = "data/cache/llm_cache.jsonl") -> None:
        self.client = client
        self.threshold = threshold
        self.system = build_system_prompt()
        self.cache_path = Path(cache_path) if cache_path else None
        self._cache: dict[str, dict] = {}
        if self.cache_path and self.cache_path.exists():
            for line in self.cache_path.read_text().splitlines():
                row = json.loads(line)
                self._cache[row["key"]] = row

    def _key(self, user: str) -> str:
        raw = f"{self.client.model}|{PROMPT_VERSION}|{user}"
        return hashlib.sha256(raw.encode()).hexdigest()

    def classify(self, record_id: str, corporate: str, startup: str, text: str) -> Prediction:
        user = build_user_prompt(corporate, startup, text)
        key = self._key(user)
        hit = self._cache.get(key)
        if hit:
            raw, tin, tout = hit["response"], 0, 0  # cached: no new spend
        else:
            raw, tin, tout = self.client.complete(self.system, user)
            row = {"key": key, "response": raw, "input_tokens": tin, "output_tokens": tout}
            self._cache[key] = row
            if self.cache_path:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                with self.cache_path.open("a") as fh:
                    fh.write(json.dumps(row) + "\n")
        try:
            parsed = parse_response(raw)
        except (ValueError, json.JSONDecodeError):
            parsed = {"label": ABSTAIN, "confidence": 0.0, "evidence": "", "event_date": None}
        final = parsed["label"] if parsed["confidence"] >= self.threshold else ABSTAIN
        return Prediction(record_id, final, parsed["label"], parsed["confidence"],
                          parsed["evidence"], parsed["event_date"], tin, tout)


def make_client(provider: str, model: str | None = None) -> LLMClient:
    factories: dict[str, Callable[[], LLMClient]] = {
        "anthropic": lambda: AnthropicClient(model),
        "openai": lambda: OpenAIClient(model),
    }
    if provider not in factories:
        raise ValueError(f"provider must be one of {sorted(factories)}")
    return factories[provider]()


def to_row(p: Prediction) -> dict:
    return asdict(p)
