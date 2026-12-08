"""Pipeline flow with a fake witness: no model calls, no renderer."""

import asyncio
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from miner import edits, pipeline  # noqa: E402
from miner.budget import CALL_LIMIT, CREDIT_LIMIT  # noqa: E402
from miner.views import split_front  # noqa: E402

MODULE = ("export default function generate(THREE) {\n"
          "  return new THREE.Mesh(new THREE.BoxGeometry(1, 2, 1), new THREE.MeshStandardMaterial({ color: 0x336699 }));\n"
          "}\n")  # fmt: skip
EDIT_REPLY = ("- add a marker comment\n<<<<<<< SEARCH\nexport default function generate(THREE) {\n=======\n"
              "export default function generate(THREE) {\n  // edited\n>>>>>>> REPLACE\n")  # fmt: skip


def png(size: int = 64, colour: str = "white") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (size, size), colour).save(buffer, "PNG")
    return buffer.getvalue()


def _texts(input_) -> str:  # noqa: ANN001
    return " ".join(part.get("text", "") for message in (input_ or []) for part in message["content"])


class FakeWitness:
    def __init__(self, gate_prefers_new: bool = True, edits_ok: bool = True) -> None:
        self.calls: list[int] = []
        self.renders = 0
        self.responses = self
        self.gate_prefers_new = gate_prefers_new
        self.edits_ok = edits_ok
        self.images_per_call: dict[int, int] = {}

    async def create(self, *, request_id, text=None, input=None, max_output_tokens=0, **_):  # noqa: A002
        self.calls.append(request_id)
        self.images_per_call[request_id] = sum(1 for m in input for p in m["content"] if p["type"] == "input_image")
        if text and text["format"]["name"] == "visible_text":
            out = json.dumps({"items": [{"text": "ACME", "where": "front", "colour": "red on white", "size": "small"}]})
        elif text and text["format"]["name"] == "front_views":
            first_is_new = request_id % 10 == 4  # gate offset 1 shows the new module first
            better, worse = 2.0, 4.0
            p1, p2 = (better, worse) if (first_is_new == self.gate_prefers_new) else (worse, better)
            out = json.dumps({"views": [{"view": v, "penalty_1": p1, "penalty_2": p2} for v in ("left", "right", "below", "above")],
                              "issues_1": ["a"], "issues_2": ["b"]})
        elif "by editing it" in _texts(input):
            out = EDIT_REPLY if self.edits_ok else "- nothing\n<<<<<<< SEARCH\nnot in the module\n=======\nx\n>>>>>>> REPLACE\n"
        else:
            out = "- fixed things\n```javascript\n" + MODULE + "```"
        # token counts like the real calls: text reads tiny, gate small, edits mid, full modules large
        if text and text["format"]["name"] == "visible_text":
            tokens = (1500, 20)
        elif text:
            tokens = (8000, 2000)
        elif "by editing it" in _texts(input):
            tokens = (20000, 5000)
        else:
            tokens = (20000, 20000)
        usage = SimpleNamespace(input_tokens=tokens[0], output_tokens=tokens[1], total_tokens=sum(tokens))
        return SimpleNamespace(output_text=out, status="completed", usage=usage)

    async def render(self, source, options):
        self.renders += 1
        assert source.count("export default") == 1
        return png(2 * options.img_size // 16)


def test_runs_steps_until_budget_and_returns_wrapped_module():
    witness = FakeWitness()
    out = asyncio.run(pipeline.run(png(), 1, witness))
    assert out is not None and "function __model(" in out and out.count("export default") == 1
    assert len(witness.calls) == len(set(witness.calls)), "request ids must be unique within a prompt"
    assert 1 in witness.calls and 2 in witness.calls and 10 in witness.calls  # two text reads, one draft
    assert witness.images_per_call[100] == pipeline.STEP_IMAGES and witness.images_per_call[103] == pipeline.GATE_IMAGES


def test_budget_never_exceeded():
    p = pipeline.Pipeline(png(), 1, FakeWitness())
    asyncio.run(p.run())
    assert p.budget.spent <= CREDIT_LIMIT and p.budget.calls <= CALL_LIMIT
    assert len(p.trace.steps) >= 5  # full rewrites until the worst case no longer fits
    assert {s["mode"] for s in p.trace.steps} == {"full"}


def test_every_step_is_a_full_rewrite():
    p = pipeline.Pipeline(png(), 1, FakeWitness())
    asyncio.run(p.run())
    assert p.trace.steps and all(s["mode"] == "full" and s["effort"] == "xhigh" for s in p.trace.steps)


def test_unappliable_edits_leave_the_module_alone():
    p = pipeline.Pipeline(png(), 1, FakeWitness(edits_ok=False))
    asyncio.run(p.run())
    assert all(not s["child"] for s in p.trace.steps if s["mode"] == "edit")
    assert "// edited" not in p.current.source


def test_gate_keeps_old_module_when_new_is_worse():
    p = pipeline.Pipeline(png(), 1, FakeWitness(gate_prefers_new=False))
    asyncio.run(p.run())
    assert all(step.get("keep") is False for step in p.trace.steps if "keep" in step)


def test_split_front_returns_views_in_order():
    sheet = Image.new("RGB", (8, 8))
    for (x, y), colour in zip(((0, 0), (4, 0), (0, 4), (4, 4)), ("red", "green", "blue", "yellow")):
        sheet.paste(Image.new("RGB", (4, 4), colour), (x, y))
    buffer = io.BytesIO()
    sheet.save(buffer, "PNG")
    tiles = [Image.open(io.BytesIO(t)).convert("RGB") for t in split_front(buffer.getvalue())]
    assert [t.size for t in tiles] == [(4, 4)] * 4
    assert [t.getpixel((1, 1)) for t in tiles] == [(255, 0, 0), (0, 128, 0), (0, 0, 255), (255, 255, 0)]


def test_edits_apply_tolerates_whitespace_and_refuses_ambiguity():
    source = "function a() {\n  const x = 1;   \n  return x;\n}\nfunction b() {\n  return 2;\n}\n"
    out = edits.apply(source, edits.parse("<<<<<<< SEARCH\n  const x = 1;\n  return x;\n=======\n  const x = 3;\n  return x;\n>>>>>>> REPLACE"))
    assert "const x = 3;" in out and "const x = 1;" not in out
    out = edits.apply(source, edits.parse("<<<<<<< SEARCH\nconst x = 1;\n=======\n    const x = 4;\n>>>>>>> REPLACE"))
    assert "    const x = 4;" in out  # indentation-insensitive match
    with pytest.raises(edits.EditError):
        edits.apply(source, edits.parse("<<<<<<< SEARCH\n}\n=======\n};\n>>>>>>> REPLACE"))  # two places
    with pytest.raises(edits.EditError):
        edits.apply(source, [])
    out = edits.apply(source, edits.parse("<<<<<<< SEARCH\nfunction b() {\n  return 2;\n}\n=======\n>>>>>>> REPLACE"))
    assert "function b" not in out  # an empty REPLACE deletes


def test_dev_hook_saves_every_version_without_changing_requests(tmp_path, monkeypatch):
    plain = FakeWitness()
    asyncio.run(pipeline.run(png(), 1, plain))
    monkeypatch.setenv("SN17_MINER_VERSIONS", str(tmp_path))
    hooked = FakeWitness()
    asyncio.run(pipeline.run(png(), 1, hooked))
    assert hooked.calls == plain.calls  # the hook never changes what is asked
    saved = next(tmp_path.iterdir())
    names = {p.name for p in saved.iterdir()}
    assert {"draft.js", "final.js", "index.jsonl"} <= names
    assert any(n.startswith("step00_full_") for n in names) and any(n.startswith("step05_full_") for n in names)
