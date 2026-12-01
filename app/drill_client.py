"""End-to-end drill client: drives an elastic run against the live API.

This is the "一批分给 1~3 个模拟工作者 / 暂扣一片 / 中途缩容 / 迟到回报"
scenario, exercised over HTTP against the FastAPI service.  It uses only
httpx and NumPy; gradients are computed by the simulated worker locally from
its lease and the weight version named by the latest /assign response, then
POSTed back.

Weight caching (compact assign protocol)
---------------------------------------
Every POST /runs/{id}/assign now supports a compact envelope: the response
names a per-run ``weight_version`` and carries the weights at most once at the
top level.  The drill client keeps **only the most recent weight version**
(``WeightCache``) and reports its cached version on every assign:

* matching version  -> the response omits weights and the cached copy is used;
* mismatch/cold     -> the response carries the one shared weights copy and the
                       cache is replaced (old weights are dropped);
* if a response names a version the cache does not actually hold weights for,
                       the client re-requests a cold, weight-bearing dispatch.

Versions are per run and move only when a new batch opens; a same-batch
re-dispatch (resize) only bumps the lease attempt, so it stays a cache hit.

Usage:
    python -m app.drill_client --base-url http://localhost:8000
    python -m app.drill_client --base-url http://localhost:8000 --selfcheck
    python -m app.drill_client --base-url http://localhost:8000 --all
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import httpx
import numpy as np

from . import dataset
from .model import slice_gradient


# --------------------------------------------------------------------------
# Client-side weight cache: only the latest version is retained.
# --------------------------------------------------------------------------


@dataclass
class WeightCache:
    """The drill client's single-slot weight cache.

    ``version`` is the weight version currently held in ``weights``.  Storing a
    new version replaces the previous weights outright -- the drill never needs
    older weights because every report is for the batch the coordinator is
    currently dispatching.
    """

    version: Optional[int] = None
    weights: Optional[np.ndarray] = None
    downloads: int = 0
    hits: int = 0
    misses: int = 0
    refetches: int = 0

    def store(self, version: int, weights: Any) -> None:
        self.version = int(version)
        self.weights = np.asarray(weights, dtype=np.float64).copy()
        self.downloads += 1

    def stats(self) -> Dict[str, int]:
        return {
            "version": self.version if self.version is not None else -1,
            "downloads": self.downloads,
            "hits": self.hits,
            "misses": self.misses,
            "refetches": self.refetches,
        }


def gradient_for(lease: dict, weights: Any) -> np.ndarray:
    idx = lease["sample_indices"]
    return slice_gradient(
        np.asarray(weights, dtype=np.float64),
        dataset.FEATURES[idx],
        dataset.LABELS[idx],
    )


def assign_once(
    client: httpx.Client,
    run_id: str,
    worker_id: str,
    cached_version: Optional[int] = None,
    *,
    compact: bool = True,
) -> dict:
    """One POST /assign; ``compact=False`` requests the legacy format."""
    payload: Dict[str, Any] = {"worker_id": worker_id}
    if compact:
        payload["compact"] = True
    if cached_version is not None:
        payload["cached_weight_version"] = int(cached_version)
    r = client.post(f"/runs/{run_id}/assign", json=payload)
    r.raise_for_status()
    return r.json()


def fetch_assignments(
    client: httpx.Client,
    run_id: str,
    worker_id: str,
    cache: WeightCache,
) -> Tuple[List[dict], np.ndarray, dict]:
    """Compact assign with cache negotiation.

    Returns ``(leases, weights_for_these_leases, raw_response)``.  The weights
    always correspond to the response's ``weight_version``: a delivered copy
    replaces the single cache slot; a hit reuses it.  If the response says the
    cached version matched but the local slot has no weights (or names a
    version we do not hold), a cold re-request is issued so the dispatch carries
    the one weights copy again.
    """
    body = assign_once(client, run_id, worker_id, cache.version)

    # Defensive fallback for a legacy (non-compact) server response: weights
    # ride inline on every assignment and all leases of one batch share them.
    if not body.get("compact"):
        leases = body.get("assignments", [])
        if leases and "weights" in leases[0] and cache.weights is None:
            cache.weights = np.asarray(leases[0]["weights"], dtype=np.float64)
        if cache.weights is None:
            raise RuntimeError(f"legacy assign for {worker_id} carried no weights")
        return leases, cache.weights, body

    version = int(body["weight_version"])
    if body.get("cache_hit"):
        cache.hits += 1
    else:
        cache.misses += 1
    if body.get("weights") is not None:
        cache.store(version, body["weights"])

    if cache.version != version or cache.weights is None:
        # We must compute at `version` but do not have those weights at hand:
        # re-request as a cold client to obtain a weight-bearing dispatch.
        cache.refetches += 1
        body = assign_once(client, run_id, worker_id, None)
        version = int(body["weight_version"])
        if body.get("weights") is not None:
            cache.store(version, body["weights"])
        elif body.get("assignments"):
            raise RuntimeError(
                f"weight re-fetch for {worker_id} returned leases without weights"
            )

    if cache.weights is None:
        raise RuntimeError(f"no weights available for weight_version {version}")
    return list(body.get("assignments", [])), cache.weights, body


def report_lease(
    client: httpx.Client,
    run_id: str,
    lease: dict,
    weights: Any,
    *,
    stale_worker: Optional[Tuple[str, int]] = None,
) -> httpx.Response:
    """Compute the slice gradient at ``weights`` and POST the report."""
    if stale_worker is not None:
        worker_id, attempt = stale_worker
    else:
        worker_id, attempt = lease["worker_id"], lease["attempt"]
    payload = {
        "batch_id": lease["batch_id"],
        "shard_id": lease["shard_id"],
        "worker_id": worker_id,
        "attempt": attempt,
        "sample_indices": lease["sample_indices"],
        "sample_count": len(lease["sample_indices"]),
        "gradient": [float(v) for v in gradient_for(lease, weights)],
    }
    return client.post(f"/runs/{run_id}/report", json=payload)


def drive_compact_to_completion(
    client: httpx.Client,
    run_id: str,
    cache: WeightCache,
    *,
    max_rounds: int = 200,
    echo: bool = True,
) -> dict:
    """Drive every remaining batch with compact assigns and cached weights.

    Workers are walked in active order each round; every lease is reported with
    the weights version its assign response named.  The coordinator commits a
    batch atomically once all slices are accepted, which advances the weight
    version for the next round's assigns (a cache miss + one weight download).
    """
    for round_no in range(max_rounds):
        state = client.get(f"/runs/{run_id}").json()
        if state["finished"]:
            return state
        for worker_id in state["active_workers"]:
            leases, weights, _body = fetch_assignments(
                client, run_id, worker_id, cache
            )
            for lease in leases:
                resp = report_lease(client, run_id, lease, weights)
                if resp.status_code != 200:
                    raise RuntimeError(
                        f"report {lease['shard_id']} by {worker_id} -> "
                        f"{resp.status_code}: {resp.text[:300]}"
                    )
                if echo:
                    print(
                        f"[drive]  r{round_no} {lease['shard_id']} by "
                        f"{lease['worker_id']} attempt={lease['attempt']} "
                        f"wv={cache.version} -> {resp.status_code}"
                    )
        state = client.get(f"/runs/{run_id}").json()
        if echo and round_no < 10:
            print(
                f"[drive] round {round_no} done: batch={state['current_batch']} "
                f"samples={state['committed_samples']} wv={state['weight_version']} "
                f"cache={cache.stats()}"
            )
        if state["finished"]:
            return state
    raise RuntimeError(f"compact drive stalled after {max_rounds} rounds")


# --------------------------------------------------------------------------
# Classic end-to-end scenario (hold / resize / stale replay), now on compact
# assigns with one shared latest-weight cache.
# --------------------------------------------------------------------------


def drill(base_url: str, workers: int = 3) -> dict:
    client = httpx.Client(base_url=base_url, timeout=30.0)
    try:
        client.get("/health").raise_for_status()

        created = client.post("/runs", json={"num_workers": workers}).json()
        run_id = created["run_id"]
        print(f"[run] {run_id} workers={workers} (compact weight cache)")

        cache = WeightCache()

        # ---- batch 0: every worker leases through the compact protocol ----
        leases: Dict[str, dict] = {}
        for w in created["active_workers"]:
            wl, _weights, body = fetch_assignments(client, run_id, w, cache)
            tag = "MISS+weights" if not body.get("cache_hit") else "HIT"
            print(
                f"[assign] {w}: wv={body['weight_version']} {tag} "
                f"leases={[l['shard_id'] for l in wl]}"
            )
            for l in wl:
                leases[l["shard_id"]] = l
        print(
            f"[cache] initial dispatch shared one weights copy: "
            f"downloads={cache.downloads} hits={cache.hits} misses={cache.misses}"
        )

        # ---- hold one slice, shrink workers mid-batch, late reply ---------
        held = "b0-s1"
        client.post(f"/runs/{run_id}/hold/{held}", json={"held": True})
        print(f"[hold] withheld {held}")

        # Keep the old worker-1/worker-2 leases to replay them after resize.
        old = {
            l["shard_id"]: l
            for w in ("worker-1", "worker-2")
            for l in leases.values()
            if l["worker_id"] == w
        }

        # Report the slices handled by worker-0 only, then shrink to 1 worker.
        for shard_id, lease in leases.items():
            if lease["worker_id"] == "worker-0":
                resp = report_lease(client, run_id, lease, cache.weights)
                print(f"[report] {shard_id} by worker-0 -> {resp.status_code}")

        resized = client.post(f"/runs/{run_id}/workers", json={"num_workers": 1}).json()
        print(
            f"[resize] -> {resized['num_workers']} worker(s), "
            f"removed={resized['removed_workers']}"
        )
        for s in resized["shards"]:
            print(
                f"         {s['shard_id']} -> {s['worker_id']} attempt={s['attempt']} "
                f"status={s['status']}"
            )

        # Late replies from the removed workers are rejected as stale.  They
        # were computed with the same batch-0 weights still in the cache.
        for shard_id, lease in old.items():
            resp = report_lease(client, run_id, lease, cache.weights)
            detail = resp.json().get("detail", {})
            reason = detail.get("reason", resp.reason_phrase) if isinstance(detail, dict) else detail
            print(
                f"[late]  {shard_id} from {lease['worker_id']} -> "
                f"{resp.status_code} ({reason})"
            )

        # The single remaining worker answers all outstanding leases.  The
        # resize only bumped attempts: weight_version is still 1, so this is a
        # cache hit and no weights travel on the wire.
        wl, weights, body = fetch_assignments(client, run_id, "worker-0", cache)
        print(
            f"[assign] worker-0 after resize: wv={body['weight_version']} "
            f"cache_hit={body['cache_hit']} weights_sent={body['weights_sent']} "
            f"attempts={[l['attempt'] for l in wl]}"
        )
        assert body["weight_version"] == 1, "same-batch re-dispatch must keep wv=1"
        assert body["cache_hit"] is True, "cached batch-0 weights must match"
        for lease in wl:
            if lease["shard_id"] == held:
                resp = report_lease(client, run_id, lease, weights)
                print(f"[report] {held} by worker-0 -> {resp.status_code} (held)")
            else:
                resp = report_lease(client, run_id, lease, weights)
                print(
                    f"[report] {lease['shard_id']} by worker-0 -> {resp.status_code}"
                )
        state = client.get(f"/runs/{run_id}").json()
        print(
            f"[state] committed_samples={state['committed_samples']} "
            f"held={state['held_shards']} weights={np.round(state['weights'], 6).tolist()}"
        )
        assert state["committed_samples"] == 0, "held slice must block the batch commit"

        # Release the held slice: whole batch commits atomically; the weight
        # version advances to 2 for batch 1 (the compact drive observes the
        # mismatch on its next assign and downloads the new weights once).
        released = client.post(
            f"/runs/{run_id}/hold/{held}", json={"held": False}
        ).json()
        print(
            f"[release] {held} -> committed={released['committed']} "
            f"samples={released['committed_samples']} "
            f"next_weight_version=2"
        )

        # Grow back to 3 workers for the rest of the run.
        client.post(f"/runs/{run_id}/workers", json={"num_workers": 3})

        # Drive batches 1..5 over the compact protocol: each new batch is a
        # cache miss that downloads the new weights exactly once per client
        # cache; the other workers' matching assigns are hits.
        final_state = drive_compact_to_completion(client, run_id, cache)
        print(
            f"[done] finished={final_state['finished']} "
            f"samples={final_state['committed_samples']} "
            f"stale={final_state['counters']['stale_reports']} "
            f"compact={final_state['counters']['compact_assigns']} "
            f"hits={final_state['counters']['weight_cache_hits']} "
            f"misses={final_state['counters']['weight_cache_misses']} "
            f"weight_payloads={final_state['counters']['weight_payloads']}"
        )
        print(f"[cache] client cache end state: {cache.stats()}")

        verification = client.get(f"/runs/{run_id}/verify").json()
        verification["compact_cache"] = cache.stats()
        verification["server_cache_counters"] = final_state["counters"]
        print(
            f"[verify] ok={verification['ok']} "
            f"max_abs_weight_diff={verification['max_abs_weight_diff']:.3e} "
            f"steps={verification['steps_compared']}"
        )
        for problem in verification["problems"]:
            print(f"  ! {problem}")
        return verification
    finally:
        client.close()


# --------------------------------------------------------------------------
# Self-check: cache-hit protocol + two jobs interleaved leasing/reporting.
# --------------------------------------------------------------------------


def interleave_check(base_url: str) -> dict:
    """Deterministic-ish live self-check for the compact cache and concurrency.

    Two worker jobs run as threads against one run.  Each round both jobs issue
    their compact assign simultaneously (Barrier), probe a warm cache hit,
    then report their slices concurrently.  The run is driven to completion and
    the original reference verification must pass.  Returns a structured report;
    ``ok`` is False if any protocol/concurrency/verification assertion fails.
    """
    client = httpx.Client(base_url=base_url, timeout=30.0)
    report: Dict[str, Any] = {
        "ok": False,
        "errors": [],
        "events": [],
        "rounds": 0,
        "cache_hit_observed": False,
        "weights_omitted_on_hit": False,
        "overlapping_assign_pairs": 0,
        "assign_intervals": [],
    }
    try:
        client.get("/health").raise_for_status()
        run_id = client.post("/runs", json={"num_workers": 2}).json()["run_id"]
        report["run_id"] = run_id
        print(f"[selfcheck] run={run_id}")

        # ---- 1. compact protocol lifecycle on worker-0 / worker-1 --------
        cold = assign_once(client, run_id, "worker-0")
        assert cold.get("compact") is True, "compact flag must be echoed"
        assert cold["weight_version"] == 1
        assert cold.get("cache_hit") is False
        assert cold.get("weights_sent") is True
        assert isinstance(cold.get("weights"), list) and len(cold["weights"]) == 5
        assert cold["weights"] is not None
        assert all("weights" not in lease for lease in cold["assignments"]), (
            "compact assignments must not inline weights"
        )
        assert len(cold["assignments"]) == 2, "2-worker plan: w0 owns b0-s0+b0-s2"
        print(
            f"[selfcheck] cold miss: wv={cold['weight_version']} "
            f"top-level weights=1 copy, leases={[l['shard_id'] for l in cold['assignments']]}"
        )

        warm = assign_once(client, run_id, "worker-0", cold["weight_version"])
        assert warm.get("cache_hit") is True, "matching cached version must hit"
        assert warm.get("weights_sent") is False
        assert "weights" not in warm, "cache hit must omit the weights key"
        assert warm["weight_version"] == 1
        report["cache_hit_observed"] = True
        report["weights_omitted_on_hit"] = True
        print("[selfcheck] warm hit: weights omitted, assignments still returned")

        cold_b = assign_once(client, run_id, "worker-1")
        assert cold_b.get("weights") is not None and len(cold_b["assignments"]) == 1
        print(
            f"[selfcheck] worker-1 cold miss: leases="
            f"{[l['shard_id'] for l in cold_b['assignments']]}"
        )

        # ---- 2. two jobs interleaved, round by round -----------------------
        caches = {"worker-0": WeightCache(), "worker-1": WeightCache()}
        intervals: List[Tuple[str, int, float, float, int]] = []
        interval_lock = threading.Lock()
        overlap_pairs = 0

        def run_round(round_no: int, barrier: threading.Barrier) -> List[str]:
            def job(worker_id: str) -> List[str]:
                cache = caches[worker_id]
                barrier.wait()  # release both assigns at once -> real overlap
                t0 = time.monotonic()
                leases, weights, body = fetch_assignments(
                    client, run_id, worker_id, cache
                )
                t1 = time.monotonic()
                with interval_lock:
                    intervals.append(
                        (worker_id, round_no, t0, t1, int(body["weight_version"]))
                    )
                # Second assign in the same batch: the cache now matches the
                # server version -> hit and no weights must be sent.
                _warm_leases, _warm_weights, warm_body = fetch_assignments(
                    client, run_id, worker_id, cache
                )
                if not warm_body.get("cache_hit") or "weights" in warm_body:
                    raise AssertionError(
                        f"{worker_id} round {round_no}: warm assign did not hit "
                        f"({warm_body.get('cache_hit')}, weights key="
                        f"{'weights' in warm_body})"
                    )
                events = []
                for lease in leases:
                    resp = report_lease(client, run_id, lease, weights)
                    if resp.status_code != 200:
                        raise AssertionError(
                            f"{worker_id} report {lease['shard_id']} -> "
                            f"{resp.status_code}: {resp.text[:200]}"
                        )
                    events.append(
                        f"r{round_no} {worker_id}:{lease['shard_id']} "
                        f"wv={body['weight_version']} ok"
                    )
                return events

            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [
                    pool.submit(job, "worker-0"),
                    pool.submit(job, "worker-1"),
                ]
                events: List[str] = []
                for fut in futures:
                    events.extend(fut.result())
            return events

        for round_no in range(64):
            state = client.get(f"/runs/{run_id}").json()
            if state["finished"]:
                break
            barrier = threading.Barrier(2)
            events = run_round(round_no, barrier)
            report["events"].extend(events)
            report["rounds"] += 1
            # Wait for the atomic batch commit (the last concurrent report).
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                state = client.get(f"/runs/{run_id}").json()
                if state["finished"] or state["current_batch"] > round_no:
                    break
                time.sleep(0.01)
            else:
                raise AssertionError(f"round {round_no}: batch did not commit")
            print(
                f"[selfcheck] round {round_no}: "
                f"{len(events)} reports accepted; "
                f"samples={state['committed_samples']} wv={state['weight_version']}"
            )

        # Count overlapping assign intervals as concurrency evidence.
        for i, a in enumerate(intervals):
            for b in intervals[i + 1 :]:
                if a[1] == b[1] and max(a[2], b[2]) < min(a[3], b[3]):
                    overlap_pairs += 1
        report["overlapping_assign_pairs"] = overlap_pairs
        report["assign_intervals"] = [
            {"worker": w, "round": r, "start": s, "end": e, "version": v}
            for w, r, s, e, v in intervals
        ]
        report["caches"] = {w: c.stats() for w, c in caches.items()}

        state = client.get(f"/runs/{run_id}").json()
        verification = client.get(f"/runs/{run_id}/verify").json()
        report["verification"] = {
            "ok": verification["ok"],
            "max_abs_weight_diff": verification["max_abs_weight_diff"],
            "steps_compared": verification["steps_compared"],
            "problems": verification["problems"],
        }
        report["counters"] = state["counters"]
        report["finished"] = state["finished"]
        report["committed_samples"] = state["committed_samples"]

        assert state["finished"] is True, "interleave run did not finish"
        assert state["committed_samples"] == 30
        assert state["counters"]["accepted_reports"] == 18, (
            "each of the 18 shards must be accepted exactly once"
        )
        assert state["counters"]["stale_reports"] == 0
        assert verification["ok"] is True, verification["problems"]
        # Every job cache observed one miss+download per new batch (6 each)
        # and one warm hit per round (6 each).
        for w, cache in caches.items():
            assert cache.downloads == 6, (w, cache.stats())
            assert cache.hits == 6, (w, cache.stats())
        report["ok"] = True
        print(
            f"[selfcheck] PASS rounds={report['rounds']} "
            f"overlapping_assign_pairs={overlap_pairs} "
            f"accepted=18 stale=0 max_diff="
            f"{verification['max_abs_weight_diff']:.3e} "
            f"cache={report['caches']}"
        )
        return report
    except Exception as exc:  # noqa: BLE001 - reported to the CLI caller
        report["errors"].append(repr(exc))
        print(f"[selfcheck] FAIL: {exc!r}", file=sys.stderr)
        return report
    finally:
        client.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--workers", type=int, default=3, choices=(1, 2, 3))
    parser.add_argument(
        "--selfcheck",
        action="store_true",
        help="run only the compact-cache + two-job interleaving self-check",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="run the classic drill scenario and then the interleaving self-check",
    )
    args = parser.parse_args(argv)

    if args.selfcheck and not args.all:
        report = interleave_check(args.base_url)
        return 0 if report["ok"] else 1

    verification = drill(args.base_url, args.workers)
    if not verification["ok"]:
        return 1
    if args.all:
        report = interleave_check(args.base_url)
        if not report["ok"]:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
