# sn17-miner

A 404-GEN (Bittensor SN17) miner: one prompt photo in, one Three.js module out, within the Round 10 challenger budget
($3 and 60 calls per prompt, `pricing.json`).

Entry point: `main.py` -> `async generate(image, seed, witness) -> str | None`.

## Pipeline (`miner/pipeline.py`)

1. **Text.** Two independent reads of any visible text on the object. Only items both reads agree on are passed on.
2. **Draft.** gpt-6.2-sol at xhigh effort writes the module from the photo. It is rendered from the judge's four
   front cameras (1024 px each) and in the gray grid. A module the renderer rejects gets up to two repairs.
3. **Rewrites.** Up to eight full rewrites at xhigh effort (shape, details, materials, then finish and colour), while
   their worst case still fits the budget. Each sees the photo, the four views, the gray grid and the last notes.
   `miner/gate.py` compares the result with the current module the way the judge's first stage does: both models in
   both orders, views whose verdict flips with the order ignored. The better one becomes current.
4. **Budget.** `miner/budget.py` only starts a call or a step if its worst case still fits 95% of the limit.
5. **Output.** `miner/wrap.py` centres the module, scales it uniformly to fit the unit cube, and tilts a low object
   15 degrees toward the front cameras. The returned module is exactly what was rendered.

Every decision depends only on model replies and renders, so a replay with recorded replies repeats it.

## Failures (`miner/calls.py`)

- **Transient failures are retried, then raised.** These are connection resets and timeouts (waits of 15, 45, 90
  and 150 seconds) and rate limits, provider outages and refused credentials (waits of 20, 60, 120 and 240 seconds).
  When raised, the miner runtime retries the prompt in its next pass and reuses every call that already succeeded.
  A passing outage never becomes a skipped step, the fallback module or `None`.
- **A final provider answer gets one attempt.** That covers 400, 404, 422 and an unusable reply. The step is
  skipped, so a replay finds exactly one recorded outcome.
- **Requests stay under the witness's 8 MiB body limit.** If a request would exceed it, its images are scaled down
  deterministically until it fits.
- **Three draft attempts come before the fallback module.** A response without usage is charged at its reserved
  worst case.

## Tests

```sh
python -m pytest -q tests
```

Third-party notices: see `NOTICE.md`.
