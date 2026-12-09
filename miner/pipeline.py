"""Miner s8 (s5 with Round 10 risk fixes): read the photo's text, draft one module, then improve it through judged
rewrites.

Per prompt:
1. Two independent reads of any visible text; only items both reads agree on are passed on.
2. One draft (gpt-6.2-sol, xhigh effort), rendered from the judge's four front cameras (1024 px each) and
   the gray grid. A module the renderer rejects gets up to two repairs.
3. Steps from STEPS while their worst case still fits the $3 and 60-call budget: full rewrites of the whole
   module at xhigh effort (shape, details, materials, then fine detail and colour), about six in $3. Every step sees the photo, the four views as
   separate images, the gray grid and the last judge notes. Its result is rendered and compared with the
   current module by our stand-in for the judge's first stage (gate.py); the better one becomes current.
4. The current module is returned in its wrapped form (centred, scaled, low objects tilted), which is exactly
   what was rendered.

Every decision depends only on model replies and renders, so a replay with recorded replies repeats it.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

from openai import APIConnectionError, APITimeoutError
from renderer_client import RenderRejected, RenderUnavailable
from witness_client import WitnessError

from . import edits, gate, prompts
from .allowlist import disallowed
from .budget import Budget
from .calls import OutOfBudget, ask, estimate
from .views import FRONT, GRID, as_png, image_part, split_front
from .wrap import extract, fallback, wrap

SOL = "gpt-6.2-sol"
DRAFT_EFFORT, DRAFT_MAX = "xhigh", 44000
REPAIR_EFFORT, REPAIR_MAX = "medium", 32768
MAX_OUTPUT = {("xhigh", "full"): 44000, ("high", "full"): 32768, ("xhigh", "edit"): 28000, ("high", "edit"): 16000}
# Step attribution on s3 (2026-12-08): the full xhigh rewrites carried the whole gain (+0.73 over the draft
# against the leader and top miners); the cheaper edit steps added nothing. So every step is a full rewrite;
# the budget guard stops after about six.
STEPS: tuple[tuple[str, str, str], ...] = (
    ("xhigh", "shape", "full"), ("xhigh", "details", "full"), ("xhigh", "materials", "full"),
    ("xhigh", "finish", "full"), ("xhigh", "colour", "full"), ("xhigh", "", "full"),
    ("xhigh", "finish", "full"), ("xhigh", "", "full"),
)  # fmt: skip
TEXT_EFFORT, TEXT_MAX = "low", 3000
STEP_IMAGES = 6  # photo, four views, gray grid
GATE_IMAGES = 9  # photo and four views of each model


@dataclass
class Version:
    source: str
    wrapped: str
    front: bytes
    grid: bytes
    views: list[bytes]


@dataclass
class Trace:
    steps: list[dict[str, Any]] = field(default_factory=list)


def trace(event: dict[str, Any]) -> None:
    """Development log: one JSON line per event when SN17_MINER_TRACE names a file; nothing otherwise."""
    path = os.environ.get("SN17_MINER_TRACE")
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, default=str) + "\n")


def save_version(prompt: str, label: str, version: Version | None, meta: dict[str, Any]) -> None:
    """Development hook: with SN17_MINER_VERSIONS set, keep every realized version so each step can be judged
    later. Writes files only; never changes a request, so replays and the competition run are unaffected."""
    root = os.environ.get("SN17_MINER_VERSIONS")
    if not root or version is None:
        return
    directory = os.path.join(root, prompt)
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, f"{label}.js"), "w", encoding="utf-8") as handle:
        handle.write(version.wrapped)
    with open(os.path.join(directory, "index.jsonl"), "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"label": label, **meta}, default=str) + "\n")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


class Pipeline:
    def __init__(self, image: bytes, seed: int, witness: Any) -> None:
        self.seed = seed
        self.witness = witness
        self.prompt = hashlib.sha256(image).hexdigest()  # the prompt's id, as the harness names it
        self.photo = image_part(as_png(image))
        self.budget = Budget()
        self.instructions = prompts.GENERATOR
        self.current: Version | None = None
        self.issues: list[str] = []
        self.trace = Trace()

    async def read_text(self) -> None:
        content = [self.photo, {"type": "input_text", "text": prompts.TEXT_USER}]
        replies = await asyncio.gather(*(
            ask(self.witness, self.budget, request_id=rid, model=SOL, effort=TEXT_EFFORT, instructions=prompts.TEXT_SYSTEM,
                content=content, max_output_tokens=TEXT_MAX, text=prompts.text_schema())
            for rid in (1, 2)))  # fmt: skip
        reads = []
        for reply in replies:
            try:
                reads.append(json.loads(reply.output_text)["items"] if reply is not None else None)
            except (ValueError, KeyError, TypeError, AttributeError):
                reads.append(None)
        if any(r is None for r in reads):
            return
        second = {_norm(item["text"]) for item in reads[1]}
        agreed = [item for item in reads[0] if _norm(item["text"]) in second and item["text"].strip()]
        if agreed:
            lines = "\n".join(f'- "{i["text"]}" on {i["where"]}, {i["colour"]}, {i["size"]}' for i in agreed[:12])
            self.instructions = prompts.GENERATOR + prompts.TEXT_NOTE.format(items=lines)

    async def reply(self, request_id: int, effort: str, max_output: int, content: list[dict[str, Any]]) -> str | None:
        reply = await ask(self.witness, self.budget, request_id=request_id, model=SOL, effort=effort,
                          instructions=self.instructions, content=content, max_output_tokens=max_output)  # fmt: skip
        return reply.output_text if reply is not None else None

    async def module(self, request_id: int, effort: str, max_output: int, content: list[dict[str, Any]]) -> str | None:
        text = await self.reply(request_id, effort, max_output, content)
        source = extract(text) if text is not None else None
        trace({"event": "module", "request_id": request_id, "reply": text is not None, "extracted": source is not None,
               "chars": len(text or ""), "tail": text[-300:] if text is not None and source is None else None})  # fmt: skip
        return source

    async def edited(self, request_id: int, effort: str, content: list[dict[str, Any]]) -> str | None:
        """The current module with the reply's SEARCH/REPLACE edits applied (a full module reply is accepted too)."""
        assert self.current is not None
        text = await self.reply(request_id, effort, MAX_OUTPUT[(effort, "edit")], content)
        if text is None:
            trace({"event": "edit", "request_id": request_id, "reply": False})
            return None
        blocks = edits.parse(text)
        try:
            source = edits.apply(self.current.source, blocks)
        except edits.EditError as error:
            source = extract(text) if not blocks else None
            trace({"event": "edit", "request_id": request_id, "blocks": len(blocks), "error": str(error),
                   "full_module": source is not None})  # fmt: skip
            return source
        trace({"event": "edit", "request_id": request_id, "blocks": len(blocks), "chars": len(text)})
        return source

    async def realize(self, source: str | None, request_id: int, repairs: int = 2) -> Version | None:
        """Wrap and render. A module with names outside the allowed API, or one the renderer rejects, gets up to
        `repairs` repair calls (request ids request_id, request_id + 1, ...)."""
        if source is None:
            return None
        bad = disallowed(source)
        try:
            if bad:
                raise ValueError("THREE names outside the allowed API: " + ", ".join(f"THREE.{b}" for b in bad))
            wrapped = wrap(source)
            front = await self.witness.render(wrapped, FRONT)
            grid = await self.witness.render(wrapped, GRID)
            return Version(source, wrapped, front, grid, split_front(front))
        except (ValueError, RenderRejected) as error:
            errors = error.detail_json if isinstance(error, RenderRejected) else str(error)
            trace({"event": "rejected", "request_id": request_id, "errors": errors[:1500], "repairs_left": repairs})
            if repairs <= 0:
                return None
            content = [{"type": "input_text", "text": prompts.REPAIR.format(errors=errors[:4000], source=source)}]
            fixed = await self.module(request_id, REPAIR_EFFORT, REPAIR_MAX, content)
            return await self.realize(fixed, request_id + 1, repairs - 1)

    async def draft(self) -> Version | None:
        for attempt in range(3):  # request ids 10, 20, 30 (repairs: base+1, base+2); the fallback only after all three
            base = 10 + 10 * attempt
            content = [self.photo, {"type": "input_text", "text": prompts.DRAFT}]
            version = await self.realize(await self.module(base, DRAFT_EFFORT, DRAFT_MAX, content), base + 1)  # repairs: base+1, base+2
            if version is not None:
                return version
        return None

    def step_costs(self, effort: str, mode: str) -> list[float]:
        """Worst cases of a step's three calls: the rewrite or edit, and the gate in both orders."""
        assert self.current is not None
        text = (prompts.edit if mode == "edit" else prompts.rewrite)(self.current.source, "finish", self.issues)
        change = estimate(SOL, self.instructions, [{"type": "input_text", "text": text}]
                          + [{"type": "input_image"}] * STEP_IMAGES, MAX_OUTPUT[(effort, mode)])  # fmt: skip
        judge = estimate(gate.GATE_MODEL, prompts.GATE_SYSTEM, [{"type": "input_text", "text": prompts.gate_user()}]
                         + [{"type": "input_image"}] * GATE_IMAGES, gate.GATE_MAX_OUTPUT)  # fmt: skip
        return [change, judge, judge]

    async def step(self, index: int, effort: str, focus: str, mode: str) -> None:
        assert self.current is not None
        base = 100 + 10 * index
        ask_text = (prompts.edit if mode == "edit" else prompts.rewrite)(self.current.source, focus, self.issues)
        content = [self.photo, *(image_part(v) for v in self.current.views), image_part(self.current.grid),
                   {"type": "input_text", "text": ask_text}]  # fmt: skip
        if mode == "edit":
            source = await self.edited(base, effort, content)
        else:
            source = await self.module(base, effort, MAX_OUTPUT[(effort, mode)], content)
        child = await self.realize(source, base + 1)  # repairs: base+1, base+2
        record: dict[str, Any] = {"step": index, "effort": effort, "focus": focus, "mode": mode, "child": child is not None}
        if child is not None:
            verdict = await gate.compare(self.witness, self.budget, self.photo, self.current.views, child.views, base + 3)
            record.update(keep=verdict.keep_new, old=verdict.mean_old, new=verdict.mean_new, views=verdict.views_used)
            if verdict.keep_new:
                self.current = child
                self.issues = verdict.issues_new
            else:
                self.issues = verdict.issues_old
        trace({"event": "step", **record, "spent": round(self.budget.spent), "calls": self.budget.calls})
        self.trace.steps.append(record)
        save_version(self.prompt, f"step{index:02d}_{mode}_{'kept' if record.get('keep') else 'dropped'}", child,
                     {**record, "spent": round(self.budget.spent), "calls": self.budget.calls})  # fmt: skip

    async def run(self) -> str:
        await self.read_text()
        self.current = await self.draft()
        if self.current is None:
            return fallback()
        save_version(self.prompt, "draft", self.current, {"spent": round(self.budget.spent), "calls": self.budget.calls})
        for index, (effort, focus, mode) in enumerate(STEPS):
            if not self.budget.affords(self.step_costs(effort, mode)):
                continue  # a later, cheaper step may still fit
            await self.step(index, effort, focus, mode)
        save_version(self.prompt, "final", self.current, {"spent": round(self.budget.spent), "calls": self.budget.calls})
        return self.current.wrapped


async def run(image: bytes, seed: int, witness: Any) -> str | None:
    pipeline = Pipeline(image, seed, witness)
    try:
        return await pipeline.run()
    except (APIConnectionError, APITimeoutError, RenderUnavailable):
        raise  # infrastructure: the runtime retries the prompt in its next pass
    except WitnessError:
        if pipeline.current is not None:
            return pipeline.current.wrapped
        raise  # never submit None: the runtime retries the prompt in its next pass
    except OutOfBudget:
        return pipeline.current.wrapped if pipeline.current else fallback()
