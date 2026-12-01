"""FastAPI service for the elastic, batch-synchronous linear classifier drill."""

from __future__ import annotations

import itertools
import threading
import uuid
from typing import Annotated, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import AliasChoices, BaseModel, Field

from . import dataset, reference
from .coordinator import (
    MAX_WORKERS,
    Run,
    build_assign_response,
    resize_workers,
    set_hold,
    submit_report,
)
from .worker import Assignment, build_report

app = FastAPI(
    title="Elastic Batch-Synchronous Linear Classifier",
    description=(
        "Training drill: fixed global sample order, whole-batch gradient "
        "updates, simulated workers that can be resized mid-batch, one report "
        "slice may be withheld, and late/stale reports are ignored."
    ),
    version="1.0.0",
)

_runs: Dict[str, Run] = {}
_runs_lock = threading.Lock()
_run_ids = itertools.count(1)


# --------------------------------------------------------------------------
# Request / response models
# --------------------------------------------------------------------------


class CreateRunRequest(BaseModel):
    num_workers: int = Field(default=MAX_WORKERS, ge=1, le=MAX_WORKERS)
    learning_rate: float = Field(default=0.5, gt=0.0, le=2.0)


class ResizeRequest(BaseModel):
    num_workers: int = Field(ge=1, le=MAX_WORKERS)


class HoldRequest(BaseModel):
    held: bool = True


class AssignRequest(BaseModel):
    worker_id: str
    batch_id: Optional[int] = None
    # Opt into the compact weight-version envelope.  Compact mode is also
    # selected automatically when a cached_weight_version is supplied, and via
    # the ?compact=true query parameter.  Absent everywhere -> the original
    # response with weights inline in every assignment.
    compact: bool = Field(
        default=False,
        validation_alias=AliasChoices("compact", "compact_response"),
    )
    # Weight version the caller already holds (per run).  When it matches the
    # run's current weight_version the response omits weights; a mismatch is a
    # cache miss and the response carries the weights once at the top level.
    cached_weight_version: Optional[int] = Field(
        default=None,
        ge=1,
        validation_alias=AliasChoices(
            "cached_weight_version", "cached_version", "weight_version_cached"
        ),
    )


class ReportRequest(BaseModel):
    batch_id: int
    shard_id: str
    worker_id: str
    attempt: int
    sample_indices: Annotated[List[int], Field(min_length=1)]
    sample_count: Annotated[int, Field(ge=1)]
    gradient: Annotated[List[float], Field(min_length=5, max_length=5)]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _get_run(run_id: str) -> Run:
    run = _runs.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"unknown run {run_id!r}")
    return run


def _roundtrip(run: Run) -> None:
    """Simulated workers answer every outstanding lease for the current batch.

    A held slice is not answered by the simulated workers: its result stays
    withheld until the hold is released, so the batch cannot commit.  A lease
    whose attempt was superseded by a resize is skipped, and a rejected (409)
    report is dropped as a late reply.
    """
    if run.finished:
        return
    leases = [
        Assignment(
            batch_id=run.batch_index,
            shard_id=s.shard_id,
            worker_id=s.worker_id,
            attempt=s.attempt,
            sample_indices=s.sample_indices,
        )
        for s in run.shards
        if s.status == "assigned" and not s.held
    ]
    for assignment in leases:
        shard = run.shard(assignment.shard_id)
        if shard.status != "assigned" or shard.attempt != assignment.attempt:
            continue
        payload = build_report(assignment, run.weights.copy())
        try:
            submit_report(run, payload)
        except HTTPException as exc:
            if exc.status_code != 409:
                raise


@app.get("/health")
def health():
    return {"status": "ok", "max_workers": MAX_WORKERS}


@app.get("/dataset")
def get_dataset():
    return {
        "n_samples": dataset.N_SAMPLES,
        "feature_dim": dataset.FEATURES.shape[1],
        "classes": sorted({int(v) for v in dataset.LABELS}),
        "global_order": [
            {
                "index": i,
                "features": [float(v) for v in dataset.FEATURES[i]],
                "label": int(dataset.LABELS[i]),
            }
            for i in range(dataset.N_SAMPLES)
        ],
        "batches": [
            {
                "batch_id": b,
                "sample_indices": list(range(*dataset.BATCH_BOUNDARIES[b])),
                "shards": [
                    {
                        "shard_id": f"b{b}-s{k}",
                        "sample_indices": list(
                            range(dataset.BATCH_BOUNDARIES[b][0] + a,
                                  dataset.BATCH_BOUNDARIES[b][0] + b2)
                        ),
                    }
                    for k, (a, b2) in enumerate(dataset.BATCH_SHARDS[b])
                ],
            }
            for b in range(len(dataset.BATCH_BOUNDARIES))
        ],
    }


@app.get("/reference")
def get_reference(learning_rate: float = 0.5):
    if not 0.0 < learning_rate <= 2.0:
        raise HTTPException(status_code=422, detail="invalid learning_rate")
    return reference.reference_run(learning_rate)


@app.post("/runs", status_code=201)
def create_run(req: CreateRunRequest):
    with _runs_lock:
        run_id = f"run-{next(_run_ids):04d}-{uuid.uuid4().hex[:6]}"
        run = Run(
            run_id=run_id,
            num_workers=req.num_workers,
            learning_rate=req.learning_rate,
        )
        run.prepare_batch(0)
        _runs[run_id] = run
    return run.public_state()


@app.get("/runs/{run_id}")
def get_run(run_id: str):
    run = _get_run(run_id)
    with run.lock:
        return run.public_state()


@app.post("/runs/{run_id}/assign")
def assign(run_id: str, req: AssignRequest, compact: bool = False):
    """Return the lease (shard, worker, attempt, sample indices) for a worker.

    Leases are created by the coordinator when a batch is prepared or resized;
    this endpoint simply hands them back so simulated workers know what to
    compute.  Submitting a lease with a stale attempt is rejected by /report.

    Weight delivery has two formats:

    * Legacy (default): every assignment includes the current ``weights``.
    * Compact (``compact=true`` and/or ``cached_weight_version`` set, or
      ``?compact=true``): the response carries one per-run ``weight_version``
      and no per-assignment weights.  If the client's cached version matches,
      ``weights`` is omitted; on a miss with leases the weights are attached
      once at the top level.  The version only changes between batches, so
      same-batch re-dispatch (which bumps ``attempt``) stays a cache hit.
    """
    run = _get_run(run_id)
    compact_mode = (
        compact
        or req.compact
        or req.cached_weight_version is not None
    )
    with run.lock:
        if not run.finished:
            wanted = run.batch_index if req.batch_id is None else req.batch_id
            if wanted != run.batch_index:
                raise HTTPException(status_code=409, detail="stale batch")
        return build_assign_response(
            run,
            req.worker_id,
            compact_mode,
            req.cached_weight_version,
        )


@app.post("/runs/{run_id}/report")
def report(run_id: str, req: ReportRequest):
    run = _get_run(run_id)
    result = submit_report(
        run,
        {
            "batch_id": req.batch_id,
            "shard_id": req.shard_id,
            "worker_id": req.worker_id,
            "attempt": req.attempt,
            "sample_indices": req.sample_indices,
            "sample_count": req.sample_count,
            "gradient": req.gradient,
        },
    )
    if result["finished"]:
        with run.lock:
            run.verification = reference.verify(run)
    result["state"] = run.public_state()
    return result


@app.post("/runs/{run_id}/hold/{shard_id}")
def hold(run_id: str, shard_id: str, req: HoldRequest = HoldRequest()):
    run = _get_run(run_id)
    result = set_hold(run, shard_id, req.held)
    result["state"] = run.public_state()
    return result


@app.post("/runs/{run_id}/workers")
def resize(run_id: str, req: ResizeRequest):
    run = _get_run(run_id)
    result = resize_workers(run, req.num_workers)
    result["state"] = run.public_state()
    return result


@app.post("/runs/{run_id}/step")
def step(run_id: str):
    """Run one simulated worker round-trip (both worker types).

    Convenience for the drill / example scripts: all currently leased slices
    are computed and reported.  Slices held back are not reported; a stale
    lease produces a 409 that is silently dropped, exactly like a late reply.
    Returns the full run state (with ``verification`` once the run finishes).
    """
    run = _get_run(run_id)
    with run.lock:
        _roundtrip(run)
        if run.finished:
            run.verification = reference.verify(run)
        state = run.public_state()
        if run.finished:
            state["verification"] = run.verification
    return state


@app.post("/runs/{run_id}/run_to_completion")
def run_to_completion(run_id: str):
    run = _get_run(run_id)
    with run.lock:
        for _ in range(1000):
            if run.finished:
                break
            before = (run.batch_index, run.committed_samples, len(run.history))
            _roundtrip(run)
            after = (run.batch_index, run.committed_samples, len(run.history))
            if after == before:
                break  # blocked (held slice / no lease can progress)
        if run.finished:
            run.verification = reference.verify(run)
        state = run.public_state()
    state["blocked_by_hold"] = list(state["held_shards"])
    return state


@app.get("/runs/{run_id}/verify")
def verify_run(run_id: str):
    run = _get_run(run_id)
    with run.lock:
        if not run.finished:
            raise HTTPException(status_code=409, detail="run not finished")
        run.verification = reference.verify(run)
        return run.verification
