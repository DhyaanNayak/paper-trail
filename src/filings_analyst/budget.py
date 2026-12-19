"""Project-wide Claude API spend cap, backed by an append-only ledger.

Every paid run calls ``check`` with its dry-run estimate before it creates a batch, and ``record``
with its measured cost once results are collected. The ledger is tracked at ``results/spend.jsonl``
so spend is auditable from a clean checkout.
The Console spend limit on the API organization is the backstop; this is the first line.
"""

from __future__ import annotations

import datetime
import json
import os
from dataclasses import dataclass
from pathlib import Path

CAP_USD = 60.0  # raised from $50 by the operator on 2026-12-11
DEFAULT_LEDGER = Path("results/spend.jsonl")
# chars/4 under-counted the naive run by ~25%; check with headroom so a run cannot overshoot the cap.
ESTIMATE_MARGIN = 1.5


@dataclass(frozen=True)
class Entry:
    ts: str
    kind: str
    run: str
    usd: float
    batch_id: str | None


def ledger_path() -> Path:
    return Path(os.environ.get("FA_SPEND_LEDGER", DEFAULT_LEDGER))


def cap_usd() -> float:
    return float(os.environ.get("FA_BUDGET_USD", CAP_USD))


def load(path: Path | None = None) -> list[Entry]:
    path = path or ledger_path()
    if not path.exists():
        return []
    out = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            d = json.loads(line)
            out.append(Entry(d["ts"], d["kind"], d["run"], float(d["usd"]), d.get("batch_id")))
        except (ValueError, KeyError, TypeError) as e:
            raise SystemExit(f"{path}:{n}: unreadable ledger line ({e}); fix it before spending") from e
    return out


def spent(path: Path | None = None) -> float:
    return sum(e.usd for e in load(path))


def check(estimate_usd: float, path: Path | None = None, cap: float | None = None) -> float:
    """Refuse (SystemExit) if spent + margin * estimate exceeds the cap. Returns the remaining budget."""
    cap = cap_usd() if cap is None else cap
    used = spent(path)
    need = estimate_usd * ESTIMATE_MARGIN
    remaining = cap - used
    if need > remaining:
        raise SystemExit(
            f"budget: estimate ${estimate_usd:.4f} (x{ESTIMATE_MARGIN} = ${need:.4f}) exceeds remaining "
            f"${remaining:.4f} of the ${cap:.2f} project cap (spent ${used:.4f}; ledger {path or ledger_path()})"
        )
    print(f"budget: spent ${used:.4f} of ${cap:.2f}; this run needs <= ${need:.4f}; ok")
    return remaining


def record(kind: str, run: str, usd: float, batch_id: str | None = None, path: Path | None = None) -> bool:
    """Append one spend line. Idempotent on batch_id: a re-collected batch is not counted twice."""
    path = path or ledger_path()
    if batch_id is not None and any(e.batch_id == batch_id for e in load(path)):
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "ts": datetime.datetime.now(datetime.UTC).isoformat(), "kind": kind, "run": run,
        "usd": round(usd, 6), "batch_id": batch_id,
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return True


def summary(path: Path | None = None) -> str:
    entries = load(path)
    by_kind: dict[str, float] = {}
    for e in entries:
        by_kind[e.kind] = by_kind.get(e.kind, 0.0) + e.usd
    total = sum(by_kind.values())
    lines = [f"spent ${total:.4f} of ${cap_usd():.2f} ({len(entries)} entries)"]
    lines += [f"  {k}: ${v:.4f}" for k, v in sorted(by_kind.items())]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """fa-budget: show the spend ledger against the project cap."""
    import argparse

    ap = argparse.ArgumentParser(prog="fa-budget", description=main.__doc__)
    ap.parse_args(argv)
    print(summary())
