"""Model calls through the witness, with the budget guard and outage-tolerant retries.

Failures are sorted by whether trying again can help:

- Connection resets come in bursts that cut every open connection for a minute or two, so a failed
  connection waits 15 s, 45 s, 90 s and 150 s before trying again.
- Rate limits, provider outages (5xx), timeouts and refused credentials (401/403) are transient too: they wait
  20 s, 60 s, 120 s and 240 s.
- If either still fails, the error is raised. The miner runtime retries the whole prompt in its next pass,
  and calls that already succeeded are reused. A transient failure never turns into a skipped step or the
  fallback module, so nothing about the submitted result depends on a passing outage.
- A provider answer that no retry can change (400, 404, 422, an unusable or incomplete response) is final:
  the call returns None at once, and the caller skips that step. One attempt only, so a replay finds exactly
  one recorded outcome for the request.

Requests are kept under the witness's 8 MiB body limit: if the serialized body would exceed it, every image
in the request is scaled down (768, then 640, 512, 384 px on the longer side) until it fits.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, cast

from openai import APIConnectionError, APIError, APITimeoutError
from openai.types.responses import Response, ResponseInputParam
from witness_client import WitnessError

from .budget import Budget, worst_case
from .views import shrink_part

CONNECTION_WAITS = (15, 45, 90, 150)
TRANSIENT_WAITS = (20, 60, 120, 240)
TRANSIENT_STATUS = frozenset({401, 403, 408, 409, 429})  # and every 5xx
BODY_LIMIT = 8 * 1024 * 1024 - 16 * 1024  # the witness refuses bodies over 8 MiB; keep 16 KiB of headroom
SHRINK_SIDES = (768, 640, 512, 384)


class OutOfBudget(Exception):
    """The next call would not fit the prompt's remaining budget."""


def _chars(instructions: str, content: list[dict[str, Any]]) -> int:
    return len(instructions) + sum(len(c.get("text", "")) for c in content)


def _images(content: list[dict[str, Any]]) -> int:
    return sum(1 for c in content if c.get("type") == "input_image")


def estimate(model: str, instructions: str, content: list[dict[str, Any]], max_output_tokens: int) -> float:
    return worst_case(model, _chars(instructions, content), _images(content), max_output_tokens)


def body_size(params: dict[str, Any]) -> int:
    """Bytes of the body the witness client serializes for these parameters (witness_client._core and
    witness_client.request.serialize_body: compact JSON, non-ASCII kept, `tools` and `stream` added)."""
    body = {"tools": [], "service_tier": "default", **{k: v for k, v in params.items() if k != "request_id"},
            "stream": True}  # fmt: skip
    return len(json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode())


def fit_body(params: dict[str, Any], content: list[dict[str, Any]]) -> None:
    """Shrink the request's images, deterministically, until the body fits the witness's limit."""
    for side in SHRINK_SIDES:
        if body_size(params) <= BODY_LIMIT:
            return
        smaller = [shrink_part(part, side) if part.get("type") == "input_image" else part for part in content]
        params["input"] = cast(ResponseInputParam, [{"role": "user", "content": smaller}])


def transient(error: BaseException) -> bool:
    """Whether trying the same request again later can succeed."""
    status = getattr(error, "status_code", None)
    return isinstance(status, int) and (status in TRANSIENT_STATUS or status >= 500)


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
    """One completed response, or None when the provider's answer is final and unusable."""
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
    fit_body(params, content)
    connection_waits, transient_waits = list(CONNECTION_WAITS), list(TRANSIENT_WAITS)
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
                if transient(error):
                    if not transient_waits:
                        raise  # the runtime's next pass retries the prompt
                    await asyncio.sleep(transient_waits.pop(0))
                    continue
                return None  # final: no retry can change this answer
            budget.charge(cost, model, getattr(result, "usage", None), request_id)
            cost = 0.0
            return result if result.status == "completed" else None
    finally:
        if cost:
            budget.release(cost)
