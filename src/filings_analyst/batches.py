"""Shared Message Batches helpers: submit, wait, collect. The client is injected."""

from __future__ import annotations

import datetime
import itertools
import json
import os
import time
import uuid
from collections.abc import Callable, Collection, Sequence
from pathlib import Path
from typing import Any, TypedDict

from filings_analyst.env import load_env_var

RECENT_BATCHES = 20  # how far back a crash-recovery lookup scans the account's batch list
CLOCK_SKEW_S = 300


class Request(TypedDict):
    custom_id: str
    params: dict[str, Any]


def make_client() -> Any:
    """The one place an Anthropic client is built (key from the environment or .env). Lazy import: dry runs never reach it."""
    import anthropic

    load_env_var("ANTHROPIC_API_KEY")
    return anthropic.Anthropic()


SYNC_PREFIX = "sync_"
SYNC_WORKERS = 8
_sync_results: dict[str, tuple[dict[str, Any], list[str]]] = {}


def no_batch() -> bool:
    """FA_NO_BATCH=1: send each request as a direct Messages call (fast, full price) instead of a batch."""
    return os.environ.get("FA_NO_BATCH") == "1"


def _submit_sync(client: Any, requests: Sequence[Request], on_created: Callable[[str], None] | None) -> str:
    """Run every request now, SYNC_WORKERS at a time, under a local ``sync_`` id that ``wait``/``results`` understand.
    The id is only valid in this process: an interrupted sync run cannot be resumed (delete the sidecar and rerun)."""
    from concurrent.futures import ThreadPoolExecutor

    run_id = f"{SYNC_PREFIX}{uuid.uuid4().hex}"
    print(f"direct Messages calls (no batch): {len(requests)} requests, id {run_id}")
    if on_created is not None:
        on_created(run_id)

    def one(r: Request) -> tuple[str, Any, str | None]:
        try:
            return r["custom_id"], client.messages.create(**r["params"]), None
        except Exception as e:  # noqa: BLE001 -- recorded as a failure, like an errored batch entry
            return r["custom_id"], None, f"{type(e).__name__}: {e}"

    messages: dict[str, Any] = {}
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=SYNC_WORKERS) as pool:
        for i, (cid, msg, err) in enumerate(pool.map(one, requests), 1):
            if err is None:
                messages[cid] = msg
            else:
                failures.append(f"{cid}: errored ({err})")
            if i % 25 == 0 or i == len(requests):
                print(f"  {i}/{len(requests)} done, {len(failures)} failed", flush=True)
    _sync_results[run_id] = (messages, failures)
    return run_id


def submit(client: Any, requests: Sequence[Request], on_created: Callable[[str], None] | None = None) -> str:
    """Create the (paid) batch; ``on_created(batch_id)`` runs right after, before any polling."""
    if no_batch():
        return _submit_sync(client, requests, on_created)
    batch = client.messages.batches.create(requests=requests)
    print(f"batch id: {batch.id}")
    if on_created is not None:
        on_created(batch.id)
    return batch.id


def wait(
    client: Any, batch_id: str, poll_s: float = 30, timeout_s: float = 86400,
    sleep: Callable = time.sleep, now: Callable = time.monotonic,
) -> None:
    if batch_id.startswith(SYNC_PREFIX):
        return
    start = now()
    while client.messages.batches.retrieve(batch_id).processing_status != "ended":
        if now() - start > timeout_s:
            raise TimeoutError(f"batch {batch_id} not ended after {timeout_s}s; resume with this batch id")
        sleep(poll_s)


def results(client: Any, batch_id: str, expected_ids: Collection[str]) -> tuple[dict[str, Any], list[str]]:
    """(custom_id -> succeeded message, failure strings); results may arrive in any order."""
    if batch_id.startswith(SYNC_PREFIX):
        if batch_id not in _sync_results:
            raise SystemExit(f"{batch_id} was a direct (no-batch) run in another process and cannot be resumed; "
                             "delete the .batch.json sidecar and rerun")
        sync_messages, sync_failures = _sync_results[batch_id]
        return dict(sync_messages), list(sync_failures)
    messages: dict[str, Any] = {}
    failures: list[str] = []
    seen: set[str] = set()
    for entry in client.messages.batches.results(batch_id):
        cid = entry.custom_id
        if cid not in expected_ids:
            failures.append(f"{cid}: unexpected custom_id (not submitted)")
            continue
        seen.add(cid)
        if entry.result.type != "succeeded":
            failures.append(f"{cid}: {entry.result.type}")
            continue
        messages[cid] = entry.result.message
    failures.extend(f"{cid}: no result returned" for cid in expected_ids if cid not in seen)
    return messages, failures


def read_pending(sidecar: Path) -> list[dict]:
    """Batches created but not yet collected. Each entry has ``batch_id`` (None while only the intent is
    recorded), ``custom_ids``, ``created`` and the caller's payload. A lone JSON object is read as one entry."""
    if not sidecar.exists():
        return []
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    return data if isinstance(data, list) else [data]


def write_pending(sidecar: Path, entries: list[dict]) -> None:
    if not entries:
        sidecar.unlink(missing_ok=True)
        return
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    tmp = sidecar.with_suffix(".tmp")
    tmp.write_text(json.dumps(entries) + "\n", encoding="utf-8")
    tmp.replace(sidecar)


def remove_pending(sidecar: Path, batch_id: str) -> None:
    write_pending(sidecar, [e for e in read_pending(sidecar) if e["batch_id"] != batch_id])


def submit_tracked(client: Any, requests: Sequence[Request], sidecar: Path, payload: dict) -> str:
    """Create one paid batch with crash-safe bookkeeping: an intent entry (custom_ids, no batch_id) hits the
    sidecar BEFORE ``create``; the batch id is filled in right after, before any polling."""
    intent = {
        **payload, "batch_id": None, "custom_ids": [r["custom_id"] for r in requests],
        "created": datetime.datetime.now(datetime.UTC).isoformat(),
    }
    write_pending(sidecar, [*read_pending(sidecar), intent])

    def fill(batch_id: str) -> None:
        write_pending(sidecar, [
            {**e, "batch_id": batch_id} if e["batch_id"] is None and e["custom_ids"] == intent["custom_ids"] else e
            for e in read_pending(sidecar)
        ])

    return submit(client, requests, fill)


def find_batch(client: Any, entry: dict) -> str | None:
    """Id of the recent batch that holds the intent's first custom_id, else None (the create never happened)."""
    since = datetime.datetime.fromisoformat(entry["created"]) - datetime.timedelta(seconds=CLOCK_SKEW_S)
    probe = entry["custom_ids"][0]
    for b in itertools.islice(client.messages.batches.list(limit=RECENT_BATCHES), RECENT_BATCHES):
        if b.created_at < since:
            continue
        wait(client, b.id)
        if any(r.custom_id == probe for r in client.messages.batches.results(b.id)):
            return b.id
    return None


def resolve_pending(client: Any, sidecar: Path) -> list[dict]:
    """Pending entries that have a batch id. An intent-only entry is matched against the account's recent
    batches; if none holds it the create never happened, so it is dropped from the sidecar (the caller resubmits)."""
    out = []
    for e in read_pending(sidecar):
        if e["batch_id"] is None:
            found = find_batch(client, e)
            if found is None:
                print(f"{sidecar}: a planned batch of {len(e['custom_ids'])} requests was never created; it will be resubmitted")
                continue
            e = {**e, "batch_id": found}
        out.append(e)
    write_pending(sidecar, out)
    return out
