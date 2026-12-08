"""Model calls through the witness, with the budget guard and outage-tolerant retries.

Connection resets from the provider come in bursts that cut every open connection for a minute or
two. Three quick retries all land inside such a burst, so a failed call waits 15 s, 45 s, 90 s and
150 s before trying again. If it still fails, the error is raised: the miner runtime then retries
the whole prompt in its next pass, and calls that already succeeded are reused.
"""

from __future__ import annotations

import asyncio
from typing import Any, cast

from openai import APIConnectionError, APIError, APITimeoutError
from openai.types.responses import Response, ResponseInputParam
from witness_client import WitnessError

from .budget import Budget, worst_case

CONNECTION_WAITS = (15, 45, 90, 150)
PROVIDER_WAITS = (10, 30)  # overloaded / rate limited answers


class OutOfBudget(Exception):
    """The next call would not fit the prompt's remaining budget."""


def _chars(instructions: str, content: list[dict[str, Any]]) -> int:
    return len(instructions) + sum(len(c.get("text", "")) for c in content)


def _images(content: list[dict[str, Any]]) -> int:
    return sum(1 for c in content if c.get("type") == "input_image")


def estimate(model: str, instructions: str, content: list[dict[str, Any]], max_output_tokens: int) -> float:
    return worst_case(model, _chars(instructions, content), _images(content), max_output_tokens)


async def ask(
    witness: Any,
    budget: Budget,
    *,
    request_id: int,
    model: str,
    effort: str,
    instructions: str,
    content: list[dict[str, Any]],
    max_output_tokens: int,
    text: dict[str, Any] | None = None,
) -> Response | None:
    """One completed response, or None when the provider refused or answered unusably."""
    cost = estimate(model, instructions, content, max_output_tokens)
    if not budget.reserve(cost):
        raise OutOfBudget(f"request {request_id} needs up to {cost:.0f} credits")
    params: dict[str, Any] = {
        "request_id": request_id, "model": model, "store": False, "service_tier": "default",
        "reasoning": {"effort": effort}, "max_output_tokens": max_output_tokens, "instructions": instructions,
        "input": cast(ResponseInputParam, [{"role": "user", "content": content}]),
    }  # fmt: skip
    if text is not None:
        params["text"] = text
    connection_waits, provider_waits = list(CONNECTION_WAITS), list(PROVIDER_WAITS)
    try:
        while True:
            try:
                result = await witness.responses.create(**params)
            except (APIConnectionError, APITimeoutError):
                if not connection_waits:
                    raise  # the runtime's next pass retries the prompt
                await asyncio.sleep(connection_waits.pop(0))
                continue
            except (WitnessError, APIError) as error:
                if isinstance(error, WitnessError) and error.source != "provider":
                    raise
                if provider_waits:
                    await asyncio.sleep(provider_waits.pop(0))
                    continue
                return None
            budget.charge(cost, model, getattr(result, "usage", None), request_id)
            cost = 0.0
            return result if result.status == "completed" else None
    finally:
        if cost:
            budget.release(cost)
