"""Tests for the compact weight-version assign protocol and interleaving.

Covers:

* legacy / non-opted requests keep the original wire format;
* compact cold miss delivers the weights exactly once at the top level and
  never inline per assignment;
* a matching ``cached_weight_version`` is a hit and omits weights;
* version is per run and advances only when a new batch opens (a resize inside
  the same batch only bumps ``attempt``);
* the drill client's single-slot cache negotiates the protocol and recovers by
  re-requesting weight-bearing dispatches when the local copy is missing;
* the live two-job interleaving self-check (real uvicorn + threads) drives the
  whole run and still passes the original reference verification.
"""

from __future__ import annotations

import threading
import time

import httpx
import numpy as np
import pytest
import uvicorn
from fastapi.testclient import TestClient

from app.drill_client import (
    WeightCache,
    drill,
    fetch_assignments,
    interleave_check,
    report_lease,
)
from app.main import app


@pytest.fixture()
def client():
    return TestClient(app)


def _new_run(client: TestClient, workers: int = 3, lr: float = 0.5) -> str:
    r = client.post("/runs", json={"num_workers": workers, "learning_rate": lr})
    assert r.status_code == 201, r.text
    return r.json()["run_id"]


# --------------------------------------------------------------------------
# Wire format compatibility
# --------------------------------------------------------------------------


def test_legacy_assign_format_is_unchanged(client):
    run_id = _new_run(client, workers=3)
    r = client.post(f"/runs/{run_id}/assign", json={"worker_id": "worker-0"})
    assert r.status_code == 200
    body = r.json()
    # Exactly the original envelope keys.
    assert set(body) == {"finished", "batch_id", "assignments"}
    assert body["finished"] is False
    assert body["batch_id"] == 0
    assert len(body["assignments"]) == 1
    lease = body["assignments"][0]
    assert set(lease) == {
        "batch_id",
        "shard_id",
        "worker_id",
        "attempt",
        "sample_indices",
        "weights",
    }
    assert lease["shard_id"] == "b0-s0"
    assert len(lease["weights"]) == 5
    assert lease["weights"] == [0.0] * 5  # initial weights
    # No compact markers leak into the legacy response.
    assert "compact" not in body
    assert "weight_version" not in body


def test_legacy_assign_for_finished_run_keeps_singleton_assignment_key(client):
    run_id = _new_run(client, workers=1)
    assert client.post(f"/runs/{run_id}/run_to_completion").json()["finished"] is True
    r = client.post(f"/runs/{run_id}/assign", json={"worker_id": "worker-0"})
    assert r.status_code == 200
    assert r.json() == {"finished": True, "assignment": None}


def test_compact_cold_miss_sends_one_top_level_weights_copy(client):
    run_id = _new_run(client, workers=1)  # all 3 shards -> worker-0
    r = client.post(
        f"/runs/{run_id}/assign",
        json={"worker_id": "worker-0", "compact": True},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["compact"] is True
    assert body["finished"] is False
    assert body["batch_id"] == 0
    assert body["weight_version"] == 1
    assert body["cache_hit"] is False
    assert body["weights_sent"] is True
    assert isinstance(body["weights"], list) and len(body["weights"]) == 5
    assert body["weights"] == [0.0] * 5
    assert len(body["assignments"]) == 3
    # Weights are not duplicated per assignment; the whole response has one
    # weight vector (the top-level copy).
    for lease in body["assignments"]:
        assert "weights" not in lease
        assert set(lease) == {
            "batch_id",
            "shard_id",
            "worker_id",
            "attempt",
            "sample_indices",
        }
    raw = r.content.decode()
    assert raw.count('"weights"') == 1  # only the top-level key


def test_compact_warm_hit_omits_weights(client):
    run_id = _new_run(client, workers=3)
    cold = client.post(
        f"/runs/{run_id}/assign",
        json={"worker_id": "worker-0", "compact": True},
    ).json()
    assert cold["weight_version"] == 1 and cold.get("weights")
    warm = client.post(
        f"/runs/{run_id}/assign",
        json={
            "worker_id": "worker-0",
            "compact": True,
            "cached_weight_version": 1,
        },
    )
    assert warm.status_code == 200
    body = warm.json()
    assert body["weight_version"] == 1
    assert body["cache_hit"] is True
    assert body["weights_sent"] is False
    assert "weights" not in body
    assert [l["shard_id"] for l in body["assignments"]] == ["b0-s0"]
    # Server-side hit counter.
    state = client.get(f"/runs/{run_id}").json()
    assert state["counters"]["weight_cache_hits"] == 1
    assert state["counters"]["weight_cache_misses"] == 1
    assert state["counters"]["weight_payloads"] == 1


def test_cached_version_mismatch_redelivers_weights_once(client):
    run_id = _new_run(client, workers=2)
    r = client.post(
        f"/runs/{run_id}/assign",
        json={"worker_id": "worker-0", "compact": True, "cached_weight_version": 99},
    )
    body = r.json()
    assert body["cache_hit"] is False
    assert body["weights_sent"] is True
    assert "weights" in body and len(body["weights"]) == 5
    # worker-0 owns two of the three batch-0 shards with workers=2.
    assert len(body["assignments"]) == 2
    assert all("weights" not in l for l in body["assignments"])


def test_compact_mode_activates_from_cached_version_alone_and_query(client):
    run_id = _new_run(client, workers=3)
    # Only the cached version is sent: compact envelope is implicit.
    r = client.post(
        f"/runs/{run_id}/assign",
        json={"worker_id": "worker-0", "cached_weight_version": 1},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["compact"] is True and body["cache_hit"] is True
    assert "weights" not in body

    # Query parameter opt-in with a plain legacy-shaped body.
    r = client.post(f"/runs/{run_id}/assign?compact=true", json={"worker_id": "worker-1"})
    assert r.status_code == 200
    body = r.json()
    assert body["compact"] is True and body["weight_version"] == 1
    assert body["cache_hit"] is False and body["weights_sent"] is True
    assert body["weights"] == [0.0] * 5


def test_alias_cached_version_is_accepted(client):
    run_id = _new_run(client, workers=3)
    r = client.post(
        f"/runs/{run_id}/assign",
        json={"worker_id": "worker-0", "compact": True, "cached_version": 1},
    )
    assert r.status_code == 200, r.text
    assert r.json()["cache_hit"] is True


def test_cached_version_must_be_positive(client):
    run_id = _new_run(client)
    r = client.post(
        f"/runs/{run_id}/assign",
        json={"worker_id": "worker-0", "compact": True, "cached_weight_version": 0},
    )
    assert r.status_code == 422


# --------------------------------------------------------------------------
# Version semantics: per run, batch-scoped vs attempt-scoped
# --------------------------------------------------------------------------


def test_weight_version_unchanged_by_same_batch_resize_but_attempt_bumps(client):
    run_id = _new_run(client, workers=3)
    cold = client.post(
        f"/runs/{run_id}/assign",
        json={"worker_id": "worker-0", "compact": True},
    ).json()
    assert cold["weight_version"] == 1
    assert cold["assignments"][0]["attempt"] == 1

    resized = client.post(
        f"/runs/{run_id}/workers", json={"num_workers": 1}
    ).json()
    for shard in resized["shards"]:
        if shard["status"] == "assigned":
            assert shard["attempt"] == 2  # re-dispatch generation

    # Nothing was reported before the resize, so every assigned slice is
    # re-leased to the single remaining worker at the bumped attempt.
    warm = client.post(
        f"/runs/{run_id}/assign",
        json={"worker_id": "worker-0", "compact": True, "cached_weight_version": 1},
    ).json()
    assert warm["weight_version"] == 1
    assert warm["cache_hit"] is True
    assert "weights" not in warm
    assert {l["shard_id"]: l["attempt"] for l in warm["assignments"]} == {
        "b0-s0": 2,
        "b0-s1": 2,
        "b0-s2": 2,
    }


def test_weight_version_advances_after_batch_commit_and_redelivers(client):
    run_id = _new_run(client, workers=1)
    cold = client.post(
        f"/runs/{run_id}/assign",
        json={"worker_id": "worker-0", "compact": True},
    ).json()
    weights_v1 = cold["weights"]
    assert cold["weight_version"] == 1

    # Report all three batch-0 slices using the v1 weights from the response.
    from app.model import slice_gradient
    from app import dataset

    for lease in cold["assignments"]:
        idx = lease["sample_indices"]
        g = slice_gradient(
            np.asarray(weights_v1, dtype=np.float64),
            dataset.FEATURES[idx],
            dataset.LABELS[idx],
        )
        resp = client.post(
            f"/runs/{run_id}/report",
            json={
                "batch_id": lease["batch_id"],
                "shard_id": lease["shard_id"],
                "worker_id": lease["worker_id"],
                "attempt": lease["attempt"],
                "sample_indices": idx,
                "sample_count": len(idx),
                "gradient": [float(v) for v in g],
            },
        )
        assert resp.status_code == 200, resp.text

    state = client.get(f"/runs/{run_id}").json()
    assert state["committed_samples"] == 4
    assert state["weight_version"] == 2
    assert state["weights"] != weights_v1  # weights actually updated

    # Stale v1 cache -> miss; the new weights are delivered once.
    nxt = client.post(
        f"/runs/{run_id}/assign",
        json={"worker_id": "worker-0", "compact": True, "cached_weight_version": 1},
    ).json()
    assert nxt["weight_version"] == 2
    assert nxt["cache_hit"] is False
    assert nxt["weights_sent"] is True
    assert nxt["weights"] == state["weights"]
    assert [l["shard_id"] for l in nxt["assignments"]] == ["b1-s0", "b1-s1", "b1-s2"]

    # Finish and verify against the untouched reference.
    final = client.post(f"/runs/{run_id}/run_to_completion").json()
    assert final["verification"]["ok"] is True


def test_weight_versions_are_scoped_per_run(client):
    run_a = _new_run(client, workers=1)
    run_b = _new_run(client, workers=1)
    a0 = client.post(
        f"/runs/{run_a}/assign",
        json={"worker_id": "worker-0", "compact": True},
    ).json()
    b0 = client.post(
        f"/runs/{run_b}/assign",
        json={"worker_id": "worker-0", "compact": True},
    ).json()
    assert a0["weight_version"] == b0["weight_version"] == 1

    # Advance run A by one batch only.
    r = client.post(f"/runs/{run_a}/run_to_completion")  # drives all the way
    assert r.json()["finished"] is True
    assert client.get(f"/runs/{run_a}").json()["weight_version"] == 6

    # Run B is untouched: its v1 cache is still current for its own batch 0.
    warm_b = client.post(
        f"/runs/{run_b}/assign",
        json={"worker_id": "worker-0", "compact": True, "cached_weight_version": 1},
    ).json()
    assert warm_b["weight_version"] == 1 and warm_b["cache_hit"] is True


def test_stale_batch_assign_still_conflicts(client):
    run_id = _new_run(client, workers=3)
    r = client.post(
        f"/runs/{run_id}/assign",
        json={"worker_id": "worker-0", "compact": True, "batch_id": 7},
    )
    assert r.status_code == 409
    assert r.json()["detail"] == "stale batch"


def test_step_endpoint_returns_state_and_verifies(client):
    """Regression: /step used to return null because _roundtrip returns None."""
    run_id = _new_run(client, workers=1)
    body = None
    for expected_samples in (4, 9, 13, 18, 23, 30):
        r = client.post(f"/runs/{run_id}/step")
        assert r.status_code == 200, r.text
        body = r.json()
        assert isinstance(body, dict) and "weights" in body
        assert body["committed_samples"] == expected_samples
    assert body["finished"] is True
    assert body["verification"]["ok"] is True
    assert body["verification"]["max_abs_weight_diff"] <= 1e-9


# --------------------------------------------------------------------------
# Real uvicorn + threads: drill client and two-job interleaving self-check
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def live_url():
    config = uvicorn.Config(
        app, host="127.0.0.1", port=0, log_level="error", lifespan="off"
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name="uvicorn-compact-test", daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.02)
    assert server.started, "test uvicorn server failed to start"
    port = server.servers[0].sockets[0].getsockname()[1]
    base_url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            if httpx.get(base_url + "/health", timeout=1.0).status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.05)
    else:  # pragma: no cover
        raise RuntimeError("test uvicorn healthcheck never succeeded")
    yield base_url
    server.should_exit = True
    thread.join(timeout=10)


def test_drill_client_compact_scenario_passes_reference(live_url):
    verification = drill(live_url, workers=3)
    assert verification["ok"] is True, verification["problems"]
    assert verification["max_abs_weight_diff"] <= 1e-9
    cache_stats = verification["compact_cache"]
    # One initial cold download (shared by all three simulated workers), one
    # new-weight download per later batch (batches 1..5).
    assert cache_stats["downloads"] == 6
    assert cache_stats["refetches"] == 0
    # Initial dispatch: 2 warm hits; post-resize re-lease: 1 hit; the compact
    # tail over batches 1..5 gives 2 hits per round (the other two workers).
    assert cache_stats["hits"] == 13
    server_counters = verification["server_cache_counters"]
    assert server_counters["weight_payloads"] == 6
    assert server_counters["weight_cache_hits"] == 13


def test_interleave_two_jobs_concurrent_leasing_and_reports(live_url):
    report = interleave_check(live_url)
    assert report["ok"] is True, report["errors"]
    assert report["cache_hit_observed"] is True
    assert report["weights_omitted_on_hit"] is True
    assert report["rounds"] == 6
    assert report["finished"] is True
    assert report["committed_samples"] == 30
    assert report["counters"]["accepted_reports"] == 18
    assert report["counters"]["stale_reports"] == 0
    assert report["verification"]["ok"] is True
    # Both jobs saw one cold miss per batch (6) and one warm hit per round (6).
    for worker, stats in report["caches"].items():
        assert stats["downloads"] == 6, (worker, stats)
        assert stats["hits"] == 6, (worker, stats)
    # Concurrency evidence is collected; on localhost the barrier-released
    # assign intervals normally overlap.
    assert isinstance(report["overlapping_assign_pairs"], int)


def test_client_refetches_weights_when_local_copy_missing(live_url):
    """Response names a matching version but the client lost the weights."""
    with httpx.Client(base_url=live_url, timeout=10.0) as http:
        run_id = http.post("/runs", json={"num_workers": 3}).json()["run_id"]
        # Remember version 1 but hold no weight vector.
        cache = WeightCache(version=1, weights=None)
        leases, weights, body = fetch_assignments(http, run_id, "worker-0", cache)
        # The first negotiate was a server-side hit (version matched); the
        # helper noticed the missing local vector and cold-refetched, so the
        # returned body is the weight-bearing cold response.
        assert cache.refetches == 1
        assert cache.downloads == 1
        assert cache.version == 1
        assert cache.weights is not None
        assert body["cache_hit"] is False
        assert body["weights_sent"] is True
        assert len(leases) == 1 and leases[0]["shard_id"] == "b0-s0"
        assert weights == pytest.approx([0.0] * 5)
        counters = http.get(f"/runs/{run_id}").json()["counters"]
        assert counters["weight_cache_hits"] == 1  # first matching request
        assert counters["weight_cache_misses"] == 1  # cold re-request
        assert counters["weight_payloads"] == 1


def test_two_concurrent_assigns_and_reports_from_threads(live_url):
    """Direct concurrency smoke: while one job's assign is in flight, another
    job leases and reports; the run still verifies."""
    with httpx.Client(base_url=live_url, timeout=30.0) as http:
        run_id = http.post("/runs", json={"num_workers": 3}).json()["run_id"]
        errors: list[Exception] = []
        barrier = threading.Barrier(3)

        def job(worker_id: str) -> None:
            try:
                cache = WeightCache()
                barrier.wait(timeout=10)
                leases, weights, _ = fetch_assignments(http, run_id, worker_id, cache)
                for lease in leases:
                    resp = report_lease(http, run_id, lease, weights)
                    assert resp.status_code == 200, resp.text
            except Exception as exc:  # pragma: no cover - failure path
                errors.append(exc)

        threads = [
            threading.Thread(target=job, args=(f"worker-{i}",)) for i in range(3)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        assert not errors, errors
        final = http.post(f"/runs/{run_id}/run_to_completion").json()
        assert final["verification"]["ok"] is True
