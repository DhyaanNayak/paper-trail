import json
import subprocess
import sys

import pytest

from filings_analyst import gate


@pytest.fixture
def repo(tmp_path):
    """A tmp git repo shaped like the project; tests add and commit files with ``put``."""
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "docs").mkdir()
    (tmp_path / "results").mkdir()
    (tmp_path / gate.SIGNOFFS).write_text("")
    return tmp_path


def put(root, rel, content, track=True):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content if isinstance(content, str) else json.dumps(content))
    if track:
        subprocess.run(["git", "add", rel], cwd=root, check=True)
    return p


def criteria(root, *entries):
    body = ""
    for e in entries:
        body += "[[check]]\n" + "".join(f"{k} = {json.dumps(v)}\n" for k, v in e.items()) + "\n"
    (root / gate.CRITERIA).write_text(body)


def check(**kw):
    return {"id": "c", "week": 1, "requirement": "r", **kw}


def run(root, **kw):
    (r,) = gate.run_checks(root, [1])
    return r


def sign(root, sid, by="me", note="n"):
    with (root / gate.SIGNOFFS).open("a") as f:
        f.write(json.dumps({"id": sid, "by": by, "date": "2026-01-01", "note": note}) + "\n")


# ---- metric ----

def metric(**kw):
    return check(type="metric", file="results/a.json", path="overall.x", op=">=", value=0.5, **kw)


def test_metric_pass_and_fail(repo):
    put(repo, "results/a.json", {"overall": {"x": 0.6}})
    criteria(repo, metric())
    assert run(repo).status == "PASS"
    put(repo, "results/a.json", {"overall": {"x": 0.4}})
    assert run(repo).status == "FAIL"


def test_metric_missing_file(repo):
    criteria(repo, metric())
    r = run(repo)
    assert r.status == "FAIL" and "evidence missing" in r.reason


def test_metric_untracked_file_fails(repo):
    put(repo, "results/a.json", {"overall": {"x": 0.9}}, track=False)
    criteria(repo, metric())
    r = run(repo)
    assert r.status == "FAIL" and "not tracked" in r.reason


@pytest.mark.parametrize("doc", [{"overall": {"x": None}}, {"overall": {"x": "0.9"}}, {"overall": {}}])
def test_metric_null_nonnumeric_or_absent_fails(repo, doc):
    put(repo, "results/a.json", doc)
    criteria(repo, metric())
    assert run(repo).status == "FAIL"


def test_metric_exists_rejects_null(repo):
    put(repo, "results/a.json", {"overall": {"x": None}})
    criteria(repo, check(type="metric", file="results/a.json", path="overall.x", op="exists"))
    assert run(repo).status == "FAIL"
    put(repo, "results/a.json", {"overall": {"x": 0}})
    assert run(repo).status == "PASS"


def test_waiver_gives_waived_not_pass(repo):
    put(repo, "results/a.json", {"overall": {"x": 0.1}})
    criteria(repo, metric(waiver=True))
    assert run(repo).status == "FAIL"
    sign(repo, "c-waiver", by="owner", note="gap explained")
    r = run(repo)
    assert r.status == "WAIVED" and "owner" in r.reason and "gap explained" in r.reason


def test_waiver_does_not_override_a_pass(repo):
    put(repo, "results/a.json", {"overall": {"x": 0.9}})
    criteria(repo, metric(waiver=True))
    sign(repo, "c-waiver")
    assert run(repo).status == "PASS"


def test_waiver_cannot_cover_missing_file(repo):
    criteria(repo, metric(waiver=True))
    sign(repo, "c-waiver")
    assert run(repo).status == "FAIL"


# ---- metric_delta ----

def delta(**kw):
    return check(type="metric_delta", file_a="results/a.json", file_b="results/b.json",
                 path="overall.x", op=">=", value=0.2, **kw)


def test_metric_delta(repo):
    put(repo, "results/a.json", {"overall": {"x": 0.6}})
    put(repo, "results/b.json", {"overall": {"x": 0.4}})
    criteria(repo, delta())  # 0.6 - 0.4 is 0.19999999999999996 in floats; still meets >= 0.2
    assert run(repo).status == "PASS"
    criteria(repo, delta() | {"value": 0.5})
    assert run(repo).status == "FAIL"


def test_metric_delta_abs_and_untracked(repo):
    put(repo, "results/a.json", {"overall": {"x": 0.4}})
    put(repo, "results/b.json", {"overall": {"x": 0.6}})
    criteria(repo, check(type="metric_delta", file_a="results/a.json", file_b="results/b.json",
                         path="overall.x", op="<=", value=0.25, abs=True))
    assert run(repo).status == "PASS"
    put(repo, "results/b.json", {"overall": {"x": 0.6}}, track=False)
    subprocess.run(["git", "rm", "-q", "--cached", "results/b.json"], cwd=repo, check=True)
    assert run(repo).status == "FAIL"


# ---- tracked / text / ledger / signoff ----

def test_tracked(repo):
    criteria(repo, check(type="tracked", path="results/t.json"))
    assert run(repo).status == "FAIL"
    put(repo, "results/t.json", "x", track=False)
    assert "not tracked" in run(repo).reason
    put(repo, "results/t.json", "")
    assert "empty" in run(repo).reason
    put(repo, "results/t.json", "x")
    assert run(repo).status == "PASS"


@pytest.mark.parametrize("kind,text,expected", [
    ("text_absent", "needle", "FAIL"), ("text_absent", "other", "PASS"),
    ("text_present", "needle", "PASS"), ("text_present", "other", "FAIL"),
])
def test_text_checks(repo, kind, text, expected):
    put(repo, "docs/p.md", "has needle here")
    criteria(repo, check(type=kind, file="docs/p.md", text=text))
    assert run(repo).status == expected


def test_text_check_ignores_generated_block(repo):
    put(repo, "docs/p.md", f"a\n{gate.BEGIN}\nneedle\n{gate.END}\n")
    criteria(repo, check(type="text_absent", file="docs/p.md", text="needle"))
    assert run(repo).status == "PASS"


def test_ledger(repo):
    put(repo, "results/spend.jsonl",
        json.dumps({"ts": "t", "kind": "k", "run": "r", "usd": 3.0, "batch_id": None}) + "\n")
    criteria(repo, check(type="ledger", file="results/spend.jsonl", value=5))
    assert run(repo).status == "PASS"
    criteria(repo, check(type="ledger", file="results/spend.jsonl", value=2))
    assert run(repo).status == "FAIL"


def test_signoff_check(repo):
    criteria(repo, check(type="signoff"))
    assert run(repo).status == "FAIL"
    sign(repo, "c")
    assert run(repo).status == "PASS"


# ---- tests check ----

def test_tests_check_pass_fail_and_zero_collected(repo):
    put(repo, "tests/test_ok.py", "def test_a():\n    assert True\n")
    put(repo, "tests/test_bad.py", "def test_a():\n    assert False\n")
    put(repo, "tests/test_none.py", "x = 1\n")
    put(repo, "tests/test_skip.py", "import pytest\n\n@pytest.mark.skip\ndef test_a():\n    pass\n")
    for path, expected in [("tests/test_ok.py", "PASS"), ("tests/test_bad.py", "FAIL"),
                           ("tests/test_none.py", "FAIL"), ("tests/test_skip.py", "FAIL"),
                           ("tests/test_missing.py", "FAIL")]:
        criteria(repo, check(type="tests", paths=[path]))
        assert run(repo).status == expected, path


# ---- criteria errors ----

@pytest.mark.parametrize("entry,msg", [
    (check(type="nope"), "unknown check type"),
    (check(type="signoff", week=9), "week"),
    (check(type="signoff", week=0), "week"),
    ({"id": "c", "week": 1, "type": "signoff"}, "missing field requirement"),
    (check(type="tracked"), "missing field path"),
    (check(type="signoff", extra=1), "unknown field"),
    (check(type="metric", file="results/a.json", path="p", op="~"), "op must be"),
    (check(type="metric", file="results/a.json", path="p", op=">="), "missing field value"),
    (check(type="tests", paths=[]), "paths"),
])
def test_malformed_criteria_names_the_id(repo, entry, msg):
    criteria(repo, entry)
    with pytest.raises(gate.CriteriaError, match=msg) as e:
        gate.load_criteria(repo / gate.CRITERIA)
    assert "c:" in str(e.value) or "entry" in str(e.value)


def test_duplicate_id(repo):
    criteria(repo, check(type="signoff"), check(type="signoff"))
    with pytest.raises(gate.CriteriaError, match="c: duplicate id"):
        gate.load_criteria(repo / gate.CRITERIA)


def test_main_exits_2_on_bad_criteria(repo, monkeypatch, capsys):
    criteria(repo, check(type="nope"))
    monkeypatch.setattr(gate, "ROOT", repo)
    assert gate.main(["week", "1"]) == 2
    assert "c:" in capsys.readouterr().err


def test_main_week_exit_codes(repo, monkeypatch, capsys):
    criteria(repo, check(type="signoff"))
    monkeypatch.setattr(gate, "ROOT", repo)
    assert gate.main(["week", "1"]) == 1
    assert "FAIL  c" in capsys.readouterr().out
    sign(repo, "c")
    assert gate.main(["all"]) == 0


# ---- signoff command ----

class _Tty:
    def isatty(self):
        return True


@pytest.fixture
def tty(monkeypatch):
    monkeypatch.setattr(sys, "stdin", _Tty())


def test_signoff_appends(repo, tty):
    criteria(repo, check(type="signoff"))
    gate.cmd_signoff(repo, "c", "me", "ok")
    (line,) = (repo / gate.SIGNOFFS).read_text().splitlines()
    d = json.loads(line)
    assert d["id"] == "c" and d["by"] == "me" and d["note"] == "ok" and d["date"]
    assert run(repo).status == "PASS"


def test_signoff_accepts_declared_waiver_id(repo, tty):
    criteria(repo, metric(waiver=True))
    gate.cmd_signoff(repo, "c-waiver", "me", "")


def test_signoff_refuses_unknown_id_and_non_waivable(repo, tty):
    criteria(repo, metric())
    for sid in ("nope", "c", "c-waiver"):
        with pytest.raises(SystemExit, match="not a signoff"):
            gate.cmd_signoff(repo, sid, "me", "")


def test_signoff_refuses_duplicate(repo, tty):
    criteria(repo, check(type="signoff"))
    gate.cmd_signoff(repo, "c", "me", "")
    with pytest.raises(SystemExit, match="already"):
        gate.cmd_signoff(repo, "c", "me", "")


def test_signoff_refuses_non_tty(repo):
    criteria(repo, check(type="signoff"))
    with pytest.raises(SystemExit, match="TTY"):
        gate.cmd_signoff(repo, "c", "me", "")
    assert (repo / gate.SIGNOFFS).read_text() == ""


# ---- status block ----

DOC = "# Milestones\n\nintro\n"


def test_status_write_is_deterministic_and_verify_detects_stale(repo, monkeypatch):
    put(repo, gate.STATUS, DOC)
    put(repo, "results/a.json", {"overall": {"x": 0.6}})
    criteria(repo, metric(), check(id="d", type="signoff", week=2))
    assert gate.cmd_status(repo, write=False) == 1  # no block yet
    assert gate.cmd_status(repo, write=True) == 0
    first = (repo / gate.STATUS).read_text()
    assert gate.cmd_status(repo, write=True) == 0
    assert (repo / gate.STATUS).read_text() == first
    assert gate.cmd_status(repo, write=False) == 0
    assert "week 1: 1/1 passing — DONE" in first and "week 2: 0/1 passing — NOT DONE" in first
    assert first.startswith(DOC) and first.endswith(gate.END + "\n")
    put(repo, "results/a.json", {"overall": {"x": 0.1}})
    assert gate.cmd_status(repo, write=False) == 1  # evidence changed, block stale


def test_status_marks_waived(repo):
    put(repo, gate.STATUS, DOC)
    put(repo, "results/a.json", {"overall": {"x": 0.1}})
    criteria(repo, metric(waiver=True))
    sign(repo, "c-waiver")
    gate.cmd_status(repo, write=True)
    assert "WAIVED" in (repo / gate.STATUS).read_text() and "(1 waived)" in (repo / gate.STATUS).read_text()


# ---- the real criteria file ----

def test_real_criteria_load_with_unique_ids():
    checks = gate.load_criteria(gate.ROOT / gate.CRITERIA)
    ids = [c.id for c in checks]
    assert len(ids) == len(set(ids)) > 0
    assert {c.week for c in checks} == set(gate.WEEKS)
