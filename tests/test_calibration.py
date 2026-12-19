"""Calibration tests. All questions synthetic (no FinanceBench data); no API."""

import csv

import pytest

from filings_analyst.eval import calibration, cli, judge
from filings_analyst.eval.calibration import agreement, perturb, stratified_sample
from filings_analyst.eval.financebench import Evidence, Question
from filings_analyst.eval.predictions import Prediction

M = judge.DEFAULT_MODEL
GOLDS = [
    "Yes. The company paid a dividend of $1,200.50 million in 2021. It was steady.",
    "No, margins fell by 4.5% because of input costs.",
    "NO the firm did not grow.",
    "Revenue growth came from cloud demand and pricing across all regions",
    "The segment is mainly driven by enterprise software subscriptions in 2019.",
    "Capital intensity is low because the firm leases most of its assets.",
]


def q(qid, gold):
    return Question(qid, "Co", "d", "t", "r", f"Why {qid}?", gold, "j", (Evidence("d", 1, "t"),))


def qs(n=60):
    out = [q(f"n{i}", "100") for i in range(5)]
    return out + [q(f"f{i}", f"{GOLDS[i % len(GOLDS)]} v{i}.") for i in range(n)]


def run(seed, questions=None):
    return [(p.answer, k) for p, k in perturb(questions or qs(), seed)]


def test_determinism_and_seed_sensitivity():
    assert run(0) == run(0)
    assert run(0) != run(1)


def test_numeric_golds_untouched_and_wrong_kinds_differ():
    questions = qs()
    out = perturb(questions, 0)
    assert len(out) == len(questions)
    assert {k for _, k in out} == set(calibration.KINDS)
    for (p, kind), question in zip(out, questions, strict=True):
        assert p.id == question.id and p.retrieved == (("d", 1),) and p.cost_usd is None and not p.abstained
        if question.id.startswith("n"):
            assert (p.answer, kind) == (question.answer, "gold")
        elif kind == "gold":
            assert p.answer == question.answer
        else:
            assert p.answer != question.answer


def test_numeric_keeps_format_and_skips_years():
    bump = calibration._bump_number
    assert bump("Paid $1,200.50 million in 2021") == "Paid $1,500.62 million in 2021"
    assert bump("Fell 4.5% in 2020") == "Fell 5.6% in 2020"
    assert bump("Up 8% on 2019 sales") == "Up 11% on 2019 sales"
    assert bump("Revenue was $2,000 in 2019") == "Revenue was $2,500 in 2019"
    assert bump("Only the year 2019") is None
    assert bump("Grew more than 20% to $5 million") == "Grew more than 20% to $8 million"
    assert bump("It has 3 segments and 3M units") is None
    assert bump("Sales were over $100 and 7%") == "Sales were over $100 and 10%"
    assert bump("no numbers") is None


def test_numeric_result_differs_for_zero_and_rounding():
    assert calibration._bump_number("0% items") == "3% items"
    assert calibration._bump_number("0.1% items") != "0.1% items"


def test_polarity_case():
    flip = calibration._flip_polarity
    assert flip("Yes. It did.") == "No. It did."
    assert flip("No, it fell.") == "Yes, it fell."
    assert flip("NO it fell") == "YES it fell"
    assert flip("yes indeed") == "no indeed"
    assert flip("Nothing changed") is None


def test_truncate():
    assert calibration._truncate("One. Two three.") == "One."
    assert calibration._truncate("a b c d") == "a b"
    assert calibration._truncate("single") is None


def test_swap_never_self_and_fallback_to_swap():
    questions = [q("a", "Margins fell 3 points"), q("b", "Costs rose sharply"), q("c", "Costs rose sharply")]
    for seed in range(30):
        for (p, kind), question in zip(perturb(questions, seed), questions, strict=True):
            if kind == "swap":
                assert p.answer != question.answer
    # No yes/no, no number, one word: only swap applies.
    words = [q("a", "alpha"), q("b", "beta")]
    kinds = {k for s in range(30) for _, k in perturb(words, s)}
    assert kinds == {"gold", "swap"}
    with pytest.raises(ValueError, match="no wrong answer"):
        for s in range(30):
            perturb([q("a", "alpha")], s)


def test_kinds_roundtrip(tmp_path):
    entry = {"kind": "gold", "answer_sha": "abc"}
    calibration.write_kinds(tmp_path / "k.json", {"a": entry})
    assert calibration.load_kinds(tmp_path / "k.json") == {"a": entry}
    (tmp_path / "old.json").write_text('{"a": "swap"}')
    assert calibration.load_kinds(tmp_path / "old.json") == {"a": {"kind": "swap", "answer_sha": None}}
    (tmp_path / "bad.json").write_text('{"a": "nope"}')
    with pytest.raises(ValueError):
        calibration.load_kinds(tmp_path / "bad.json")


def test_stratified_sample():
    items = [("x", i) for i in range(20)] + [("y", i) for i in range(3)] + [("z", i) for i in range(10)]
    out = stratified_sample(items, 9, 0, lambda it: it[0])
    assert out == stratified_sample(items, 9, 0, lambda it: it[0])
    assert out != stratified_sample(items, 9, 1, lambda it: it[0])
    assert [sum(s == k for s, _ in out) for k in "xyz"] == [3, 3, 3]
    out = stratified_sample(items, 12, 0, lambda it: it[0])
    assert sum(s == "y" for s, _ in out) == 3 and len(out) == 12
    assert len(stratified_sample(items, 100, 0, lambda it: it[0])) == len(items)


def test_agreement_maths():
    a = agreement([(True, True)] * 4 + [(True, False)] + [(False, True)] * 2 + [(False, False)] * 3)
    assert (a.n, a.tp, a.fp, a.fn, a.tn) == (10, 4, 1, 2, 3)
    assert a.accuracy == 0.7 and a.precision == 0.8 and a.recall == pytest.approx(4 / 6)
    assert a.kappa == pytest.approx(0.4)
    same = agreement([(True, True)] * 3)
    assert same.kappa is None and same.accuracy == 1.0 and same.precision == 1.0
    none = agreement([(False, False)] * 2)
    assert none.precision is None and none.recall is None


@pytest.fixture
def sample_env(tmp_path, monkeypatch):
    questions = [q(f"f{i}", f"Gold answer number {i} about growth.") for i in range(8)]
    preds = {x.id: Prediction(x.id, x.answer if i % 2 else "wrong", False, (("d", 1),), None, None)
             for i, x in enumerate(questions)}
    cache = tmp_path / "j.jsonl"
    judge.append_judgments(cache, [
        judge.Judgment(judge.judge_key(M, x.question, x.answer, preds[x.id].answer), x.id, i % 2 == 1, "r", M,
                       judge.PROMPT_VERSION, 1, 1)
        for i, x in enumerate(questions)
    ])
    kinds = {x.id: "gold" if i % 2 else "swap" for i, x in enumerate(questions)}
    calibration.write_kinds(tmp_path / "kinds.json", {
        i: {"kind": k, "answer_sha": calibration.answer_sha(preds[i].answer)} for i, k in kinds.items()
    })
    monkeypatch.setattr(cli, "load_questions", lambda root: questions)
    monkeypatch.setattr(cli, "load_documents", lambda root: [])
    monkeypatch.setattr(cli, "load_predictions", lambda *a: preds)
    return tmp_path


def sample(env, *extra):
    cli.main(["judge-sample", "--predictions", "p", "--cache", str(env / "j.jsonl"), "--n", "6",
              "--out", str(env / "labels.csv"), *extra])


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_judge_sample_default_unchanged_and_kinds_column(sample_env):
    sample(sample_env)
    assert list(read(sample_env / "labels.csv")[0]) == ["id", "question", "gold", "answer", "judge_verdict", "human_verdict"]
    sample(sample_env, "--kinds", str(sample_env / "kinds.json"))
    assert list(read(sample_env / "labels.csv")[0])[-1] == "kind"
    with pytest.raises(SystemExit, match="requires --kinds"):
        sample(sample_env, "--stratify", "kind")


def test_blind_sample_hides_verdict_and_writes_key(sample_env):
    sample(sample_env, "--blind", "--stratify", "kind", "--kinds", str(sample_env / "kinds.json"))
    rows = read(sample_env / "labels.csv")
    assert list(rows[0]) == ["id", "question", "gold", "answer", "human_verdict"]
    key = read(sample_env / "labels.key.csv")
    assert list(key[0]) == ["id", "judge_verdict", "answer_sha", "kind"]
    assert {r["id"] for r in rows} == {r["id"] for r in key} and len(rows) == 6
    assert sorted(r["kind"] for r in key).count("gold") == 3


def test_calibrate_key_join_and_missing_id(sample_env, capsys):
    sample(sample_env, "--blind", "--stratify", "verdict", "--kinds", str(sample_env / "kinds.json"))
    rows = read(sample_env / "labels.csv")
    key = {r["id"]: r for r in read(sample_env / "labels.key.csv")}
    with open(sample_env / "labels.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({**r, "human_verdict": key[r["id"]]["judge_verdict"]})  # human agrees with judge
    cli.main(["calibrate", "--labels", str(sample_env / "labels.csv"), "--key", str(sample_env / "labels.key.csv")])
    out = capsys.readouterr().out
    assert "labelled: 6; agreement: 1.000" in out and "kappa: 1.000" in out and "gold" in out and "swap" in out
    (sample_env / "short.key.csv").write_text("id,judge_verdict,answer_sha\n" + f"{rows[0]['id']},correct,x\n")
    with pytest.raises(SystemExit, match="missing ids"):
        cli.main(["calibrate", "--labels", str(sample_env / "labels.csv"), "--key", str(sample_env / "short.key.csv")])


def test_calibrate_without_key_keeps_old_output(sample_env, capsys):
    sample(sample_env)
    rows = read(sample_env / "labels.csv")
    with open(sample_env / "labels.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({**r, "human_verdict": "correct"})
    cli.main(["calibrate", "--labels", str(sample_env / "labels.csv")])
    out = capsys.readouterr().out
    assert "labelled: 6; agreement: " in out and "judge=correct   human=correct" in out


def test_swap_candidates_exclude_same_lead_and_equivalent_text():
    golds = ["Yes, it grew.", "yes it GREW", "Yes: other", "No, it fell.", "Plain text"]
    assert calibration._swap_candidates("Yes, it grew.", golds) == ["No, it fell.", "Plain text"]
    assert calibration._swap_candidates("Plain text", golds) == golds[:4]


def test_polarity_not_starved():
    questions = [q(f"y{i}", f"Yes, item {i} grew 5% in the year.") for i in range(40)] + [q("o", "No, it fell.")]
    counts = {}
    for _, k in perturb(questions, 0):
        counts[k] = counts.get(k, 0) + 1
    assert counts["polarity"] > 3 and counts["swap"] > 0


def test_stale_kinds_rejected(sample_env):
    kinds = calibration.load_kinds(sample_env / "kinds.json")
    kinds["f1"]["answer_sha"] = "000000000000"
    calibration.write_kinds(sample_env / "kinds.json", kinds)
    with pytest.raises(SystemExit, match="answer changed since perturb for f1"):
        sample(sample_env, "--kinds", str(sample_env / "kinds.json"), "--n", "8")


def test_calibrate_stale_key_blind_without_key_and_verdict_normalising(sample_env, capsys):
    sample(sample_env, "--blind", "--n", "8")
    rows = read(sample_env / "labels.csv")
    labels = sample_env / "labels.csv"

    def write(verdicts):
        with open(labels, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            for r, v in zip(rows, verdicts, strict=True):
                w.writerow({**r, "human_verdict": v})

    write([" Correct "] * 6 + ["maybe", ""])
    with pytest.raises(SystemExit, match="--key"):
        cli.main(["calibrate", "--labels", str(labels)])
    cli.main(["calibrate", "--labels", str(labels), "--key", str(sample_env / "labels.key.csv")])
    out = capsys.readouterr().out
    assert "skipped 1 rows with unrecognized" in out and "labelled: 6;" in out
    key = read(sample_env / "labels.key.csv")
    key[0]["answer_sha"] = "000000000000"
    with open(sample_env / "labels.key.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(key[0]))
        w.writeheader()
        w.writerows(key)
    with pytest.raises(SystemExit, match="answer differs"):
        cli.main(["calibrate", "--labels", str(labels), "--key", str(sample_env / "labels.key.csv")])
