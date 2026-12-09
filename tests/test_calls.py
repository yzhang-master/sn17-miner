"""Round 10 risk fixes: how failures are classified, the body-size guard, usage charging, the third draft."""

import asyncio
import base64
import io
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from miner import calls, pipeline  # noqa: E402
from miner.budget import Budget  # noqa: E402
from miner.views import image_part  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_pipeline import MODULE, FakeWitness, png  # noqa: E402


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    async def instant(_seconds):
        return None

    monkeypatch.setattr(calls.asyncio, "sleep", instant)


def status_error(status: int) -> openai.APIStatusError:
    classes = {400: openai.BadRequestError, 401: openai.AuthenticationError, 403: openai.PermissionDeniedError,
               404: openai.NotFoundError, 422: openai.UnprocessableEntityError, 429: openai.RateLimitError}  # fmt: skip
    cls = classes.get(status, openai.InternalServerError if status >= 500 else openai.APIStatusError)
    request = httpx.Request("POST", "https://chatgpt.com/backend-api/codex/responses")
    return cls(f"OpenAI returned HTTP {status}", response=httpx.Response(status, request=request), body=None)


class Scripted:
    """create() raises the scripted errors in order, then answers."""

    def __init__(self, errors: list[BaseException], usage=SimpleNamespace(input_tokens=1000, output_tokens=100)):
        self.errors, self.attempts, self.responses, self.usage = list(errors), 0, self, usage

    async def create(self, **_):
        self.attempts += 1
        if self.errors:
            raise self.errors.pop(0)
        return SimpleNamespace(output_text="ok", status="completed", usage=self.usage)


def ask(witness, budget=None):
    return asyncio.run(calls.ask(witness, budget or Budget(), request_id=7, model="gpt-6.2-sol", effort="high",
                                 instructions="x", content=[{"type": "input_text", "text": "hi"}], max_output_tokens=100))


@pytest.mark.parametrize("status", [429, 500, 502, 503, 401, 403, 408, 409])
def test_transient_errors_are_retried_then_raised(status):
    witness = Scripted([status_error(status)] * 10)
    with pytest.raises(openai.APIStatusError):
        ask(witness)
    assert witness.attempts == 1 + len(calls.TRANSIENT_WAITS)


def test_a_transient_error_then_success_returns_the_answer():
    witness = Scripted([status_error(429), status_error(503)])
    assert ask(witness).output_text == "ok"
    assert witness.attempts == 3


@pytest.mark.parametrize("status", [400, 404, 422])
def test_final_provider_errors_return_none_after_one_attempt(status):
    witness = Scripted([status_error(status)] * 10)
    assert ask(witness) is None
    assert witness.attempts == 1


def test_connection_errors_are_retried_then_raised():
    request = httpx.Request("POST", "https://x")
    witness = Scripted([openai.APIConnectionError(request=request)] * 10)
    with pytest.raises(openai.APIConnectionError):
        ask(witness)
    assert witness.attempts == 1 + len(calls.CONNECTION_WAITS)


def test_missing_usage_is_charged_at_the_reserved_worst_case():
    budget = Budget()
    ask(Scripted([], usage=None), budget)
    assert budget.spent > 0
    assert budget.spent == pytest.approx(calls.estimate("gpt-6.2-sol", "x", [{"type": "input_text", "text": "hi"}], 100))


def noise_png(side: int, seed: int) -> bytes:
    rng = random.Random(seed)
    picture = Image.frombytes("RGB", (side, side), bytes(rng.getrandbits(8) for _ in range(side * side * 3)))
    buffer = io.BytesIO()
    picture.save(buffer, "PNG")
    return buffer.getvalue()


def test_oversized_requests_shrink_their_images_until_they_fit_and_do_so_deterministically():
    content = [image_part(noise_png(1024, seed)) for seed in range(3)] + [{"type": "input_text", "text": "compare"}]
    params = {"model": "gpt-6.2-sol", "instructions": "x", "input": [{"role": "user", "content": content}]}
    assert calls.body_size(params) > calls.BODY_LIMIT  # three 1024 px noise PNGs: about 9 MiB as base64
    first, second = dict(params), dict(params)
    calls.fit_body(first, content)
    calls.fit_body(second, content)
    assert calls.body_size(first) <= calls.BODY_LIMIT
    assert json.dumps(first) == json.dumps(second)
    shrunk = first["input"][0]["content"][0]["image_url"].partition(",")[2]
    assert max(Image.open(io.BytesIO(base64.b64decode(shrunk))).size) <= 768


def test_requests_under_the_limit_are_left_byte_identical():
    content = [image_part(png(256)), {"type": "input_text", "text": "compare"}]
    params = {"model": "gpt-6.2-sol", "input": [{"role": "user", "content": content}]}
    before = json.dumps(params)
    calls.fit_body(params, content)
    assert json.dumps(params) == before


def test_body_size_matches_the_witness_client_serializer():
    from witness_client.request import serialize_body

    content = [image_part(png(64)), {"type": "input_text", "text": "héllo ✓"}]
    params = {"request_id": 3, "model": "gpt-6.2-sol", "store": False, "service_tier": "default",
              "reasoning": {"effort": "high"}, "max_output_tokens": 10, "instructions": "x",
              "input": [{"role": "user", "content": content}]}  # fmt: skip
    sdk_params = {"service_tier": "default", **{k: v for k, v in params.items() if k != "request_id"}, "stream": True}
    assert calls.body_size(params) == len(serialize_body(sdk_params, "codex"))


class OutageWitness(FakeWitness):
    """Every model call is rate limited."""

    async def create(self, **kwargs):
        self.calls.append(kwargs["request_id"])
        raise status_error(429)


def test_an_outage_never_submits_none_or_the_fallback():
    with pytest.raises(openai.RateLimitError):
        asyncio.run(pipeline.run(png(), 1, OutageWitness()))


class TwoBadDrafts(FakeWitness):
    """The first two drafts come back without a module; the third is fine."""

    async def create(self, *, request_id, **kwargs):
        if request_id in (10, 11, 12, 20, 21, 22):
            self.calls.append(request_id)
            usage = SimpleNamespace(input_tokens=1000, output_tokens=100, total_tokens=1100)
            return SimpleNamespace(output_text="no module here", status="completed", usage=usage)
        return await super().create(request_id=request_id, **kwargs)


def test_a_third_draft_attempt_comes_before_the_fallback():
    witness = TwoBadDrafts()
    out = asyncio.run(pipeline.run(png(), 1, witness))
    assert 30 in witness.calls
    assert "SphereGeometry(0.5, 48, 32)" not in out  # not the fallback module
    assert "BoxGeometry(1, 2, 1)" in out
    assert MODULE.splitlines()[1].strip() in out
