# Elastic Batch-Synchronous Linear Classifier (local drill)

A FastAPI + NumPy training drill for a **batch-synchronous elastic** linear
classifier. It reproduces the scenario where a worker node is temporarily
reclaimed: the job keeps going, workers can be resized mid-batch, one result
slice can be withheld, and late/stale worker reports are ignored. Final
weights and per-step sample progress match a single-worker reference run.

## How it works

- **Built-in labelled data** – `app/dataset.py` holds 30 hard-coded samples
  (4 features, 2 classes, labels alternating). No randomness at runtime, so
  the global sample order is identical everywhere.
- **Fixed batch plan** – the global order is cut into 6 contiguous batches
  (4/5/4/5/5/7 samples). Each batch is split into 3 contiguous record slices
  (shards). A batch advances only when **all** of its slices have an accepted
  report; weights and sample progress are updated together in one atomic
  commit.
- **Workers** – 1–3 simulated workers, identified as `worker-0..2`. Every
  non-reported slice is leased to one worker with an `attempt` (lease
  generation) number. Gradients are computed per slice with mean
  cross-entropy loss; the coordinator combines slice gradients weighted by
  sample count, which is exactly the full-batch gradient (up to float
  summation order).
- **Resize mid-batch** – `POST /runs/{id}/workers` changes the pool without
  waiting for old workers. Unreported slices are re-leased to the new pool
  and the attempt is bumped, so a late report from an old lease is rejected
  as `stale_report` and never counted. Already-committed samples are never
  recomputed.
- **Withhold one slice** – `POST /runs/{id}/hold/{shard}` keeps at most one
  slice's result held. The batch cannot commit until it is released with
  `held=false`; then the whole batch commits in one step.
- **Verification** – `app/reference.py` replays the fixed order in a single
  worker with the same shards. `GET /runs/{id}/verify` compares every
  committed step's sample set and progress plus per-step/final weights
  (tolerance `1e-9`).
- **Compact weight-version dispatch** – every `POST /runs/{id}/assign` can
  opt into a compact envelope (`"compact": true`, and/or a
  `"cached_weight_version"` from the client, or `?compact=true`). The response
  names a per-run `weight_version` and never repeats weights per assignment:
  a matching cached version omits weights entirely; a miss with leases attaches
  the current weights **once** at the top level. The version starts at `1`
  (the initial weights for batch 0) and advances only when a batch commits
  and the next batch opens. A same-batch re-dispatch (resize / lease
  replacement) bumps the shard `attempt` only, so it stays a cache hit.
  Requests that do not opt in keep the original response format byte-for-byte
  (weights inline in every assignment). The drill client keeps only the most
  recent weight version in a single-slot cache and re-requests a
  weight-bearing dispatch if a response names a version it does not hold.

See the module docstrings in `app/coordinator.py` and `app/main.py` for details.

## Run with Docker Compose

```bash
docker compose up --build
# service `coordinator`   listens on http://localhost:8000
# service `drill`        runs the end-to-end hold/resize/stale scenario and exits 0 if verification passes
# service `compact-check` runs the compact cache-hit + two-job interleaving self-check and exits 0 on success
```

`drill` waits for the coordinator healthcheck, then drives: hold a slice, resize
3→1 workers, replay two late stale reports, release the slice, resize back to 3,
drive batches 1–5 over the compact weight-cache protocol, finish, and verify.

`compact-check` creates a 2-worker run and checks, over real HTTP with two
threads: a cold compact miss delivers one top-level weights copy with no
per-assignment weights; a warm assign with the cached version is a hit and
omits weights; six rounds of two jobs issuing assigns/reports concurrently all
succeed (18/18 shards accepted once, 0 stale), and the reference verification
passes with `max_abs_weight_diff=0.0`.

Run the two one-shot checks on demand against an already-started coordinator:

```bash
docker compose up --build -d coordinator
docker compose run --rm drill
docker compose run --rm compact-check
```

## Run locally (no Docker)

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt pytest
uvicorn app.main:app --port 8000
python -m app.drill_client --base-url http://127.0.0.1:8000          # full drill scenario
python -m app.drill_client --base-url http://127.0.0.1:8000 --selfcheck  # cache + interleaving only
python -m app.drill_client --base-url http://127.0.0.1:8000 --all      # both
pytest -q
```

## API examples

```bash
# 1. create a run with 3 workers
curl -s -X POST localhost:8000/runs \
  -H 'content-type: application/json' \
  -d '{"num_workers": 3, "learning_rate": 0.5}'

# 2. a simulated worker asks for its leases (legacy format: shard id + attempt + weights inline)
curl -s -X POST localhost:8000/runs/<run_id>/assign \
  -H 'content-type: application/json' -d '{"worker_id": "worker-1"}'

# 2b. compact cold assign (client holds no cached version): the response marks
#     weight_version and carries the current weights exactly once at top level;
#     each assignment omits weights.
curl -s -X POST localhost:8000/runs/<run_id>/assign \
  -H 'content-type: application/json' \
  -d '{"worker_id": "worker-0", "compact": true}'
# -> {"compact": true, "weight_version": 1, "cache_hit": false,
#     "weights_sent": true, "weights": [0,0,0,0,0],
#     "assignments": [{"shard_id": "b0-s0", "attempt": 1, ...}]}

# 2c. compact warm assign: report the cached version; a match omits weights.
curl -s -X POST localhost:8000/runs/<run_id>/assign \
  -H 'content-type: application/json' \
  -d '{"worker_id": "worker-0", "compact": true, "cached_weight_version": 1}'
# -> {"weight_version": 1, "cache_hit": true, "weights_sent": false,
#     (no "weights" key), "assignments": [...same leases...]}

# 2d. same-batch resize bumps attempt but NOT weight_version: the cached v1
#     still hits; after the batch commits the next assign reports v2 and the
#     server sends the new weights once (cache miss).  `?compact=true` and the
#     alias "cached_version" are accepted as well.
curl -s -X POST 'localhost:8000/runs/<run_id>/assign?compact=true' \
  -H 'content-type: application/json' -d '{"worker_id": "worker-0"}'

# 3. worker reports its slice gradient back (count-weighted, mean BCE gradient)
curl -s -X POST localhost:8000/runs/<run_id>/report \
  -H 'content-type: application/json' -d '{
    "batch_id": 0, "shard_id": "b0-s1", "worker_id": "worker-1", "attempt": 1,
    "sample_indices": [1, 2], "sample_count": 2,
    "gradient": [0.0, -0.9242, -0.48745, 0.53685, -0.0576]
  }'

# 4. withhold one slice result for the current batch
curl -s -X POST localhost:8000/runs/<run_id>/hold/b0-s1 \
  -H 'content-type: application/json' -d '{"held": true}'

# 5. release it -> batch commits atomically
curl -s -X POST localhost:8000/runs/<run_id>/hold/b0-s1 \
  -H 'content-type: application/json' -d '{"held": false}'

# 6. resize workers mid-batch (old leases become stale)
curl -s -X POST localhost:8000/runs/<run_id>/workers \
  -H 'content-type: application/json' -d '{"num_workers": 1}'

# 7. finish, inspect, and verify against the single-worker reference
curl -s -X POST localhost:8000/runs/<run_id>/run_to_completion
curl -s localhost:8000/runs/<run_id>
curl -s localhost:8000/runs/<run_id>/verify
```

Other endpoints: `GET /health`, `GET /dataset`, `GET /reference?learning_rate=0.5`,
`POST /runs/{id}/step` (one worker round-trip; returns the updated run state,
including `verification` once finished). `GET /runs/{id}` now also exposes the
per-run `weight_version` and cache counters
(`compact_assigns`, `weight_cache_hits`, `weight_cache_misses`,
`weight_payloads`).

## Verified behaviour

- `pytest -q` → **45 passed** (the original 28 plus 17 new
  `tests/test_weight_cache.py` checks), including reference equality for 1/2/3
  initial workers, resize-down (no wait), resize-up, hold/release, duplicate and
  wrong gradient rejection, concurrent reports committing once, 10 seeded random
  interleavings of resize/hold/stale-replay, and combined hold+resize+late
  scenarios. The new tests cover: legacy assign response key-for-key unchanged;
  compact cold miss with exactly one top-level weight vector and no inline
  weights; warm hit omitting `weights`; mismatch/`cached_version`/`?compact=`
  activation; 422 for `cached_weight_version=0`; version stability across a
  same-batch resize while `attempt` bumps; version advance + one re-delivery
  after a batch commit; per-run version isolation; the client's
  missing-local-weights re-fetch; a `/step` state/verification regression; and
  live (real uvicorn + threads) runs of both `drill` and
  `interleave_check`, plus a 3-thread concurrent assign/report smoke test.
- Live drill against uvicorn (final code, port 8010): 3 workers → initial
  compact dispatch **1 cold miss + 2 hits with one weights copy** → hold
  `b0-s1` → report worker-0 slice → resize 3→1 with two stale 409s
  (`stale_report`) → post-resize assign is `weight_version=1` cache hit with
  `weights_sent=false` and attempts `2` → report held slice + remaining slice
  → release commits batch 0 and version moves to 2 → compact tail over
  batches 1–5: end-to-end counters `compact_assigns=19, cache_hits=13,
  cache_misses=6, weight_payloads=6`; finish `committed_samples=30`,
  `stale_reports=2`, `max_abs_weight_diff=0.000e+00` (tolerance `1e-9`),
  CLI exit 0.
- Live `--selfcheck` against uvicorn: cold miss asserts one 5-float top-level
  weights copy and zero per-assignment weights; warm hit asserts the
  `weights` key is absent; two worker jobs drive 6 rounds through a
  `Barrier(2)`-synchronized concurrent assign/report each round —
  **6/6 rounds had overlapping assign in-flight intervals**,
  `accepted_reports=18`, `stale_reports=0`, both job caches end at
  `downloads=6, hits=6` (one miss+download per new batch, one warm hit per
  round), and `verify ok=True max_abs_weight_diff=0.000e+00`; CLI exit 0.
- `docker-compose.yml` parses as YAML with services `coordinator`, `drill`,
  `compact-check`; `pyflakes app tests` is clean and `compileall` passes.

## Known gaps / notes

- Simulated workers are in-process/HTTP clients (`app/drill_client.py`,
  `app/main.py::_roundtrip`); there is no separate worker service or queue.
  The lease/attempt protocol is the part that models reclamation.
- A slice is held by clamping it (`held`); the coordinator still accepts and
  stages a report for it if one arrives, but the batch commit is blocked until
  the hold is released. Only one slice may be held at a time.
- Run state is in memory: a coordinator restart drops runs; no persistence,
  no authentication, no rate limiting (local drill only).
- `num_workers` is capped at 3 (`MAX_WORKERS`); the API returns 422 beyond it.
- Docker/Compose files are included and the Compose YAML parses with all three
  services, but this sandbox has no Docker CLI or daemon (only a Node-base
  `docker-entrypoint.sh`), so `docker compose up` was not executed here. The
  image build is the unchanged `python:3.11-slim` + `pip install -r
  requirements.txt` + `COPY app` path, and the exact container commands
  (`uvicorn app.main:app ...`, `python -m app.drill_client --base-url
  http://coordinator:8000 [--selfcheck]`) were exercised against a locally
  started uvicorn with the same dependency set; all 45 tests pass.
- While adding the compact protocol, a pre-existing bug in `POST /runs/{id}/step`
  was fixed: it ran the round-trip but returned `null` (the helper returns
  `None` and the endpoint returned it; the finishing step would also have
  raised while attaching verification). It now returns `run.public_state()`
  with `verification` when finished, covered by
  `test_step_endpoint_returns_state_and_verifies`.
- Verification uses strict `1e-9` on weights; the theoretical float difference
  from summation order is far below that (the measured diff is exactly `0.0`
  for this deterministic order).
