"""Our stand-in for the judge's first stage, used to accept or reject a rewrite.

Like the real stage 1, both models are shown in both orders and a view whose verdict flips with the order
is ignored. Each model is shown as four separate 1024 px views, as the judge sees them. The rewrite is kept
when its mean penalty over the remaining views is not worse than the current module's by more than
KEEP_MARGIN (a little slack keeps the chain moving through judge noise).
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any

from . import prompts
from .budget import Budget
from .calls import ask
from .views import image_part

GATE_MODEL = "gpt-6.2-sol"
GATE_EFFORT = "high"
GATE_MAX_OUTPUT = 8000
KEEP_MARGIN = 0.2
VIEWS = ("left", "right", "below", "above")


@dataclass
class Verdict:
    keep_new: bool
    mean_old: float | None = None
    mean_new: float | None = None
    views_used: int = 0
    issues_new: list[str] = field(default_factory=list)
    issues_old: list[str] = field(default_factory=list)


def _parse(reply: Any) -> dict[str, Any] | None:
    try:
        data = json.loads(reply.output_text)
        views = {v["view"]: (float(v["penalty_1"]), float(v["penalty_2"])) for v in data["views"]}
        return {"views": views, "issues_1": [str(i) for i in data["issues_1"]], "issues_2": [str(i) for i in data["issues_2"]]}
    except (ValueError, TypeError, KeyError, AttributeError):
        return None


def content(photo: dict, first: list[bytes], second: list[bytes]) -> list[dict[str, Any]]:
    return [photo, *(image_part(v) for v in first), *(image_part(v) for v in second),
            {"type": "input_text", "text": prompts.gate_user()}]  # fmt: skip


async def compare(witness: Any, budget: Budget, photo: dict, old_views: list[bytes], new_views: list[bytes],
                  request_id: int) -> Verdict:  # fmt: skip
    """Old vs new, both orders. Fails safe: anything unreadable keeps the old module."""

    def call(first: list[bytes], second: list[bytes], offset: int):  # noqa: ANN202
        return ask(witness, budget, request_id=request_id + offset, model=GATE_MODEL, effort=GATE_EFFORT,
                   instructions=prompts.GATE_SYSTEM, content=content(photo, first, second),
                   max_output_tokens=GATE_MAX_OUTPUT, text=prompts.gate_schema())  # fmt: skip

    old_first, new_first = await asyncio.gather(call(old_views, new_views, 0), call(new_views, old_views, 1))
    a, b = _parse(old_first), _parse(new_first)
    if a is None or b is None:
        return Verdict(keep_new=False)
    used_old, used_new = [], []
    for view in VIEWS:
        if view not in a["views"] or view not in b["views"]:
            continue
        old_1, new_1 = a["views"][view]  # old shown first
        new_2, old_2 = b["views"][view]  # new shown first
        d1, d2 = old_1 - new_1, old_2 - new_2  # > 0: new is better
        if (d1 > 0 > d2) or (d1 < 0 < d2):
            continue  # flips with the order: ignore this view, as the judge does
        used_old.append((old_1 + old_2) / 2)
        used_new.append((new_1 + new_2) / 2)
    if not used_old:
        return Verdict(keep_new=False)
    mean_old, mean_new = sum(used_old) / len(used_old), sum(used_new) / len(used_new)
    issues_new = b["issues_1"] + [i for i in a["issues_2"] if i not in b["issues_1"]]
    issues_old = a["issues_1"] + [i for i in b["issues_2"] if i not in a["issues_1"]]
    return Verdict(keep_new=mean_new <= mean_old + KEEP_MARGIN, mean_old=mean_old, mean_new=mean_new,
                   views_used=len(used_old), issues_new=issues_new, issues_old=issues_old)  # fmt: skip
