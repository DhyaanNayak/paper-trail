"""Milestone gate: status is computed from docs/milestones.toml, never hand-written.

Each check is a machine test over tracked evidence (results JSON, tests, the spend ledger, document text)
or a human sign-off recorded in docs/signoffs.jsonl. Evidence must be committed, so the gate answers
the same on any checkout. Run as ``python -m filings_analyst.gate {week N|all|status|signoff}``;
``status --write`` regenerates the status table in docs/milestones.md.
"""

from __future__ import annotations

import argparse
import datetime
import json
import operator
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

from filings_analyst import budget

ROOT = Path(__file__).resolve().parents[2]
CRITERIA = "docs/milestones.toml"
SIGNOFFS = "docs/signoffs.jsonl"
STATUS = "docs/milestones.md"  # the generated status block lives here
BEGIN, END = "<!-- gate:begin -->", "<!-- gate:end -->"
BLOCK_RE = re.compile(re.escape(BEGIN) + r".*?" + re.escape(END), re.DOTALL)
WEEKS = range(1, 9)
GIT_TIMEOUT_S = 30
TEST_TIMEOUT_S = 900

OPS = {
    ">=": operator.ge, "<=": operator.le, "<": operator.lt, ">": operator.gt, "==": operator.eq,
}
COMMON = {"id", "week", "requirement", "type"}
# type -> (required fields, optional fields)
FIELDS: dict[str, tuple[set[str], set[str]]] = {
    "metric": ({"file", "path", "op"}, {"value", "waiver"}),
    "metric_delta": ({"file_a", "file_b", "op", "value"}, {"path", "path_a", "path_b", "abs"}),
    "tracked": ({"path"}, set()),
    "tests": ({"paths"}, set()),
    "ledger": ({"file", "value"}, set()),
    "text_absent": ({"file", "text"}, set()),
    "text_present": ({"file", "text"}, set()),
    "signoff": (set(), set()),
}


class CriteriaError(Exception):
    """Malformed criteria or signoff file: a hard error (exit 2), never a skipped check."""


class _Fail(Exception):
    """A check cannot pass; the message is its reason."""


@dataclass(frozen=True)
class Check:
    id: str
    week: int
    requirement: str
    type: str
    spec: dict

    @property
    def waiver_id(self) -> str | None:
        return f"{self.id}-waiver" if self.spec.get("waiver") else None


@dataclass(frozen=True)
class Result:
    check: Check
    status: str  # PASS | FAIL | WAIVED
    reason: str


# ---- criteria and sign-offs -------------------------------------------------------------------

def load_criteria(path: Path) -> list[Check]:
    entries = tomllib.loads(path.read_text(encoding="utf-8")).get("check", [])
    checks: list[Check] = []
    seen: set[str] = set()
    for n, e in enumerate(entries, 1):
        cid = e.get("id")
        if not isinstance(cid, str) or not cid:
            raise CriteriaError(f"entry #{n}: missing or non-string id")
        if cid in seen:
            raise CriteriaError(f"{cid}: duplicate id")
        seen.add(cid)
        for f in ("week", "requirement", "type"):
            if f not in e:
                raise CriteriaError(f"{cid}: missing field {f}")
        if e["type"] not in FIELDS:
            raise CriteriaError(f"{cid}: unknown check type {e['type']!r}")
        if isinstance(e["week"], bool) or e["week"] not in WEEKS:
            raise CriteriaError(f"{cid}: week must be an integer 1-8, got {e['week']!r}")
        required, optional = FIELDS[e["type"]]
        missing = required - e.keys()
        if missing:
            raise CriteriaError(f"{cid}: missing field {sorted(missing)[0]}")
        extra = e.keys() - COMMON - required - optional
        if extra:
            raise CriteriaError(f"{cid}: unknown field {sorted(extra)[0]}")
        spec = {k: v for k, v in e.items() if k not in COMMON}
        _validate_spec(cid, e["type"], spec)
        checks.append(Check(cid, e["week"], e["requirement"], e["type"], spec))
    waivers = {c.waiver_id for c in checks if c.waiver_id}
    for dup in waivers & seen:
        raise CriteriaError(f"{dup}: id collides with a waiver id")
    return checks


def _validate_spec(cid: str, kind: str, spec: dict) -> None:
    if "op" in spec:
        allowed = set(OPS) | ({"exists"} if kind == "metric" else set())
        if spec["op"] not in allowed:
            raise CriteriaError(f"{cid}: op must be one of {sorted(allowed)}, got {spec['op']!r}")
        if spec["op"] != "exists" and "value" not in spec:
            raise CriteriaError(f"{cid}: missing field value")
    if "value" in spec and (isinstance(spec["value"], bool) or not isinstance(spec["value"], int | float)):
        raise CriteriaError(f"{cid}: value must be a number")
    if kind == "metric_delta" and not ("path" in spec or ("path_a" in spec and "path_b" in spec)):
        raise CriteriaError(f"{cid}: needs path, or both path_a and path_b")
    if kind == "tests" and not (isinstance(spec["paths"], list) and spec["paths"]
                                and all(isinstance(p, str) for p in spec["paths"])):
        raise CriteriaError(f"{cid}: paths must be a non-empty list of strings")
    for f in ("file", "file_a", "file_b"):
        if f in spec and kind.startswith("metric") and not str(spec[f]).startswith("results/"):
            raise CriteriaError(f"{cid}: {f} must be under results/")


def load_signoffs(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not path.exists():
        return out
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            d = json.loads(line)
            sid, _ = d["id"], d["by"]
        except (ValueError, KeyError, TypeError) as e:
            raise CriteriaError(f"{path}:{n}: unreadable signoff line ({e})") from e
        if sid in out:
            raise CriteriaError(f"{path}:{n}: duplicate signoff for {sid}")
        out[sid] = d
    return out


# ---- evaluation -------------------------------------------------------------------------------

def _tracked(root: Path, rel: str) -> bool:
    return subprocess.run(
        ["git", "ls-files", "--error-unmatch", "--", rel], cwd=root, capture_output=True,
        timeout=GIT_TIMEOUT_S,
    ).returncode == 0


def _evidence(root: Path, rel: str) -> Path:
    p = root / rel
    if not p.is_file():
        raise _Fail(f"evidence missing: {rel}")
    if not _tracked(root, rel):
        raise _Fail(f"not tracked by git: {rel}")
    return p


def _number(root: Path, rel: str, path: str) -> float:
    try:
        node = json.loads(_evidence(root, rel).read_text(encoding="utf-8"))
    except ValueError as e:
        raise _Fail(f"unreadable JSON: {rel} ({e})") from e
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            raise _Fail(f"path {path} absent in {rel}")
        node = node[part]
    if isinstance(node, bool) or not isinstance(node, int | float):
        raise _Fail(f"{path} in {rel} is {node!r}, not a number")
    return node


def _metric(c: Check, root: Path, signoffs: dict) -> Result:
    s = c.spec
    v = _number(root, s["file"], s["path"])
    if s["op"] == "exists":
        return Result(c, "PASS", f"{s['path']} = {v}")
    text = f"{s['path']} = {v} {s['op']} {s['value']}"
    if OPS[s["op"]](v, s["value"]):
        return Result(c, "PASS", text)
    w = signoffs.get(c.waiver_id) if c.waiver_id else None
    if w:
        return Result(c, "WAIVED", f"{s['path']} = {v}, not {s['op']} {s['value']}; waived by {w['by']}: {w.get('note', '')}")
    return Result(c, "FAIL", f"{s['path']} = {v}, need {s['op']} {s['value']}")


def _metric_delta(c: Check, root: Path, signoffs: dict) -> Result:
    s = c.spec
    a = _number(root, s["file_a"], s.get("path_a", s.get("path")))
    b = _number(root, s["file_b"], s.get("path_b", s.get("path")))
    d = round(a - b, 9)
    label = "|a - b|" if s.get("abs") else "a - b"
    if s.get("abs"):
        d = abs(d)
    ok = OPS[s["op"]](d, s["value"])
    return Result(c, "PASS" if ok else "FAIL", f"{label} = {d:.6g} (a={a}, b={b}), {'' if ok else 'need '}{s['op']} {s['value']}")


def _tracked_check(c: Check, root: Path, signoffs: dict) -> Result:
    p = _evidence(root, c.spec["path"])
    if p.stat().st_size == 0:
        raise _Fail(f"empty file: {c.spec['path']}")
    return Result(c, "PASS", f"{c.spec['path']} tracked, {p.stat().st_size} bytes")


def _tests(c: Check, root: Path, signoffs: dict) -> Result:
    try:
        p = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "--no-header", "-p", "no:cacheprovider", *c.spec["paths"]],
            cwd=root, capture_output=True, text=True, timeout=TEST_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as e:
        raise _Fail(f"pytest timed out after {TEST_TIMEOUT_S}s") from e
    counts = {w: int(n) for n, w in re.findall(r"(\d+) (passed|failed|errors?|skipped|deselected)", p.stdout)}
    summary = ", ".join(f"{n} {w}" for w, n in counts.items()) or "no tests ran"
    if p.returncode == 0 and counts.get("passed", 0) > 0:
        return Result(c, "PASS", summary)
    raise _Fail(f"pytest exit {p.returncode}: {summary}")


def _ledger(c: Check, root: Path, signoffs: dict) -> Result:
    total = budget.spent(_evidence(root, c.spec["file"]))
    ok = total <= c.spec["value"]
    return Result(c, "PASS" if ok else "FAIL", f"spent ${total:.4f} {'<=' if ok else 'exceeds'} ${c.spec['value']}")


def _text(c: Check, root: Path, signoffs: dict) -> Result:
    body = BLOCK_RE.sub("", _evidence(root, c.spec["file"]).read_text(encoding="utf-8"))
    present = c.spec["text"] in body
    want = c.type == "text_present"
    word = "present" if present else "absent"
    return Result(c, "PASS" if present == want else "FAIL", f"text {word} in {c.spec['file']}")


def _signoff(c: Check, root: Path, signoffs: dict) -> Result:
    s = signoffs.get(c.id)
    if s:
        return Result(c, "PASS", f"signed off by {s['by']}")
    return Result(c, "FAIL", "no sign-off recorded")


HANDLERS = {
    "metric": _metric, "metric_delta": _metric_delta, "tracked": _tracked_check, "tests": _tests,
    "ledger": _ledger, "text_absent": _text, "text_present": _text, "signoff": _signoff,
}


def evaluate(c: Check, root: Path, signoffs: dict) -> Result:
    try:
        return HANDLERS[c.type](c, root, signoffs)
    except _Fail as e:
        return Result(c, "FAIL", str(e))


def run_checks(root: Path, weeks: list[int]) -> list[Result]:
    checks = load_criteria(root / CRITERIA)
    signoffs = load_signoffs(root / SIGNOFFS)
    return [evaluate(c, root, signoffs) for c in checks if c.week in weeks]


# ---- status block -----------------------------------------------------------------------------

def _cell(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ")


def render_block(results: list[Result]) -> str:
    lines = [BEGIN, "<!-- generated by `gate status --write`; do not edit by hand -->", ""]
    for w in WEEKS:
        rs = [r for r in results if r.check.week == w]
        ok = sum(r.status in ("PASS", "WAIVED") for r in rs)
        waived = sum(r.status == "WAIVED" for r in rs)
        done = bool(rs) and ok == len(rs)
        note = f" ({waived} waived)" if waived else ""
        lines += [f"**week {w}: {ok}/{len(rs)} passing{note} — {'DONE' if done else 'NOT DONE'}**", ""]
        if rs:
            lines += ["| Check | Requirement | Result | Reason |", "| --- | --- | --- | --- |"]
            lines += [f"| `{r.check.id}` | {_cell(r.check.requirement)} | {r.status} | {_cell(r.reason)} |" for r in rs]
            lines.append("")
    return "\n".join(lines + [END])


def _with_block(text: str, block: str) -> str:
    if (BEGIN in text) != (END in text):
        raise CriteriaError(f"{STATUS}: unbalanced gate markers")
    if BEGIN in text:
        return BLOCK_RE.sub(lambda _: block, text, count=1)
    return text.rstrip("\n") + "\n\n" + block + "\n"


def cmd_status(root: Path, write: bool) -> int:
    block = render_block(run_checks(root, list(WEEKS)))
    doc = root / STATUS
    text = doc.read_text(encoding="utf-8")
    new = _with_block(text, block)
    if write:
        doc.write_text(new, encoding="utf-8")
        return 0
    if new != text:
        print(f"{STATUS}: gate status block is stale; run `gate status --write` and commit", file=sys.stderr)
        return 1
    return 0


# ---- sign-off ---------------------------------------------------------------------------------

def cmd_signoff(root: Path, sid: str, by: str, note: str) -> None:
    if not sys.stdin.isatty():
        raise SystemExit("signoff: refused, stdin is not a TTY (sign-offs are made by the repo owner)")
    checks = load_criteria(root / CRITERIA)
    valid = {c.id for c in checks if c.type == "signoff"} | {c.waiver_id for c in checks if c.waiver_id}
    if sid not in valid:
        raise SystemExit(f"signoff: {sid} is not a signoff check or declared waiver id in {CRITERIA}")
    if sid in load_signoffs(root / SIGNOFFS):
        raise SystemExit(f"signoff: {sid} is already signed off")
    entry = {"id": sid, "by": by, "date": datetime.date.today().isoformat(), "note": note}
    with (root / SIGNOFFS).open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    print(f"signed off {sid} by {by}")


# ---- CLI --------------------------------------------------------------------------------------

def _print(results: list[Result]) -> int:
    for r in results:
        print(f"{r.status}  {r.check.id}  — {r.reason}")
    return 1 if any(r.status == "FAIL" for r in results) else 0


def main(argv: list[str] | None = None) -> int:
    """fa-gate: compute milestone status from docs/milestones.toml."""
    ap = argparse.ArgumentParser(prog="fa-gate", description=main.__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("week").add_argument("n", type=int, choices=WEEKS)
    sub.add_parser("all")
    st = sub.add_parser("status")
    g = st.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--verify", action="store_true")
    so = sub.add_parser("signoff")
    so.add_argument("id")
    so.add_argument("--by", required=True)
    so.add_argument("--note", default="")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "signoff":
            cmd_signoff(ROOT, a.id, a.by, a.note)
            return 0
        if a.cmd == "status":
            return cmd_status(ROOT, a.write)
        weeks = [a.n] if a.cmd == "week" else list(WEEKS)
        results = run_checks(ROOT, weeks)
        if not results:
            raise CriteriaError(f"no checks for weeks {weeks}")
        return _print(results)
    except CriteriaError as e:
        print(f"criteria error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
