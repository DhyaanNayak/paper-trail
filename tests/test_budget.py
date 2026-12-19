import pytest

from filings_analyst import budget


def test_empty_ledger_spends_nothing(tmp_path):
    assert budget.spent(tmp_path / "s.jsonl") == 0.0


def test_check_passes_under_cap(tmp_path):
    p = tmp_path / "s.jsonl"
    budget.record("rag-answer", "r", 10.0, "b1", p)
    assert budget.check(1.0, p, cap=50.0) == pytest.approx(40.0)


def test_check_refuses_with_margin(tmp_path):
    p = tmp_path / "s.jsonl"
    budget.record("rag-answer", "r", 45.0, "b1", p)
    # 4.0 fits the raw remaining 5.0, but not with the 1.5x estimate margin
    with pytest.raises(SystemExit, match="exceeds remaining"):
        budget.check(4.0, p, cap=50.0)


def test_record_is_idempotent_on_batch_id(tmp_path):
    p = tmp_path / "s.jsonl"
    assert budget.record("judge", "j", 0.5, "b1", p)
    assert not budget.record("judge", "j", 0.5, "b1", p)
    assert budget.record("manual", "m", 0.25, None, p)
    assert budget.spent(p) == pytest.approx(0.75)


def test_corrupt_ledger_refuses(tmp_path):
    p = tmp_path / "s.jsonl"
    p.write_text("{not json\n")
    with pytest.raises(SystemExit, match="unreadable"):
        budget.check(0.01, p, cap=50.0)


def test_env_overrides(tmp_path, monkeypatch):
    p = tmp_path / "s.jsonl"
    monkeypatch.setenv("FA_SPEND_LEDGER", str(p))
    monkeypatch.setenv("FA_BUDGET_USD", "1")
    budget.record("judge", "j", 0.9, "b", None)
    assert budget.ledger_path() == p
    with pytest.raises(SystemExit):
        budget.check(0.1)


def test_project_cap_is_60_since_2026_12_11(monkeypatch):
    monkeypatch.delenv("FA_BUDGET_USD", raising=False)
    assert budget.CAP_USD == 60.0 and budget.cap_usd() == 60.0
