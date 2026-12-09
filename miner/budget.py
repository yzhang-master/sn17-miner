"""Per-prompt spending guard.

A call starts only if its worst case still fits the prompt's limits (Round 10 challengers: $3 and
60 calls per prompt, from pricing.json). Actual usage is charged when the call returns, exactly
as the validator charges it: input tokens and output tokens at the model's rates, long-context
rates above the threshold.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PRICING: dict[str, Any] = json.loads((Path(__file__).resolve().parents[1] / "pricing.json").read_text())
CREDIT_LIMIT = float(PRICING["credits_per_prompt"])
CALL_LIMIT = int(PRICING["calls_per_prompt"])
LONG_CONTEXT = int(PRICING["long_context_above_input_tokens"])
SAFETY = 0.05  # never plan past 95% of the limit
TOKENS_PER_IMAGE = 3000  # generous for a high-detail image
CHARS_PER_TOKEN = 3.0


def credits(model: str, input_tokens: int, output_tokens: int) -> float:
    rates = PRICING["models"][model]
    long = input_tokens > LONG_CONTEXT
    return (input_tokens * rates["long_input_credits_per_token" if long else "input_credits_per_token"]
            + output_tokens * rates["long_output_credits_per_token" if long else "output_credits_per_token"])  # fmt: skip


def worst_case(model: str, text_chars: int, images: int, max_output_tokens: int) -> float:
    return credits(model, int(text_chars / CHARS_PER_TOKEN) + images * TOKENS_PER_IMAGE, max_output_tokens)


@dataclass
class Budget:
    spent: float = 0.0
    calls: int = 0
    reserved: float = 0.0
    reserved_calls: int = 0
    log: list[dict[str, Any]] = field(default_factory=list)

    @property
    def usable(self) -> float:
        return CREDIT_LIMIT * (1 - SAFETY)

    def free(self) -> float:
        return self.usable - self.spent - self.reserved

    def affords(self, estimates: list[float]) -> bool:
        """Whether all of these calls could still run, at their worst case."""
        return (self.calls + self.reserved_calls + len(estimates) <= CALL_LIMIT
                and sum(estimates) <= self.free())  # fmt: skip

    def reserve(self, estimate: float) -> bool:
        if not self.affords([estimate]):
            return False
        self.reserved += estimate
        self.reserved_calls += 1
        return True

    def release(self, estimate: float) -> None:
        self.reserved -= estimate
        self.reserved_calls -= 1

    def charge(self, estimate: float, model: str, usage: Any, request_id: int) -> None:
        """Replace the reservation with what the call actually cost."""
        self.release(estimate)
        input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
        # A response without usage still cost something: count the worst case reserved for it, never zero.
        cost = credits(model, input_tokens, output_tokens) if input_tokens or output_tokens else estimate
        self.spent += cost
        self.calls += 1
        self.log.append({"request_id": request_id, "model": model, "in": input_tokens, "out": output_tokens, "credits": cost})
