"""SN17 (404-GEN) miner entry point: one prompt photo in, one Three.js module out."""

from __future__ import annotations

from typing import Any

from miner.pipeline import run


async def generate(image: bytes, seed: int, witness: Any) -> str | None:
    return await run(image, seed, witness)
