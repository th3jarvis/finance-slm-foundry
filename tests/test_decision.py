import json
from pathlib import Path

import numpy as np
import pytest

from finslm.config import load_config
from finslm.decision.labels import soft_label
from finslm.decision.metrics import expected_calibration_error, record_accuracy, soft_loss, summarise
from finslm.decision.prompts import annotation_request, prompt_content, question_options, questions, record_request

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cfg():
    return load_config(ROOT / "configs/decision/qwen3.5-0.8b.yaml")


def test_prompt_content_exact_text(cfg):
    text = "Amount: GBP 12.40\nMerchant: Corner Shop"
    assert prompt_content(cfg, "card_transactions", text, "fraud_risk") == (
        "Workflow: card_transactions\n\nRecord:\nAmount: GBP 12.40\nMerchant: Corner Shop\n\n"
        "Question: fraud_risk (score)\nOptions:\nA. low\nB. medium\nC. high\n\nAnswer with the letter only."
    )


def test_every_test_question_has_lettered_options(cfg):
    records = [json.loads(line) for line in (ROOT / "data/decision/test.jsonl").read_text().splitlines()]
    jobs = questions(records)
    assert len(jobs) == 1600
    assert len(questions(records, 8)) == 8
    for r, q, _ in jobs[:50]:
        opts = question_options(cfg, r["workflow"], q)
        content = prompt_content(cfg, r["workflow"], r["text"], q)
        assert content.endswith("\n\nAnswer with the letter only.")
        assert f"\n{chr(64 + len(opts))}. {opts[-1]}\n" in content


def test_teacher_requests(cfg):
    req = record_request(cfg, "expense_claims", 5)
    assert req.startswith("Write 10 realistic, varied, fictional records for this setting.\n\nSetting: An employee")
    assert "This batch should contain a balanced mix of clearly fine, borderline and clearly problematic cases." in req
    assert req.endswith('Return JSON: {"records": ["record 1 text", "record 2 text", ...]} with exactly 10 records.')
    ann = annotation_request(cfg, "earnings_updates", "Revenue up 4%.")
    assert "\n\nRecord:\nRevenue up 4%.\n\nQuestions:\n- sentiment: one of ['negative', 'neutral', 'positive']\n" in ann


def test_soft_label_pools_votes_with_smoothing():
    gold = soft_label(["yes", "yes", "no"], ["no", "yes"], 0.02)
    assert gold["probs"] == pytest.approx({"no": 0.98 / 3 + 0.01, "yes": 0.98 * 2 / 3 + 0.01})
    assert gold["label"] == "yes"
    assert gold["agreement"] == pytest.approx(2 / 3)


def test_soft_loss():
    p = np.array([0.7, 0.3])
    assert soft_loss({"a": 1.0, "b": 0.0}, ["a", "b"], p) == pytest.approx(-np.log(0.7))
    # Zero probabilities are floored so the loss stays finite.
    assert soft_loss({"a": 0.0, "b": 1.0}, ["a", "b"], np.array([1.0, 0.0])) == pytest.approx(-np.log(1e-12))


def test_expected_calibration_error():
    # Perfectly calibrated within each bin.
    assert expected_calibration_error([0.95, 0.95], [1, 1], 10) == pytest.approx(0.05)
    conf = np.array([0.15, 0.15, 0.85, 0.85])
    hits = np.array([0, 1, 1, 1], dtype=float)
    # Bin (0.1, 0.2]: |0.5 - 0.15| * 0.5; bin (0.8, 0.9]: |1 - 0.85| * 0.5.
    assert expected_calibration_error(conf, hits, 10) == pytest.approx(0.35 * 0.5 + 0.15 * 0.5)
    # A confidence of exactly 0 falls outside every (lo, hi] bin.
    assert expected_calibration_error([0.0], [0], 10) == 0


def test_record_accuracy_needs_every_question_right():
    rows = [
        {"id": "r1", "ok": True},
        {"id": "r1", "ok": True},
        {"id": "r2", "ok": True},
        {"id": "r2", "ok": False},
    ]
    assert record_accuracy(rows) == 0.5


def test_summarise():
    rows = [
        {"id": "r1", "workflow": "w1", "ok": True, "conf": 0.9, "loss": 0.1},
        {"id": "r1", "workflow": "w1", "ok": False, "conf": 0.6, "loss": 0.9},
        {"id": "r2", "workflow": "w2", "ok": True, "conf": 0.8, "loss": 0.3},
    ]
    s = summarise("tuned", rows, 10)
    assert s["accuracy"] == pytest.approx(0.6667)
    assert s["record_accuracy"] == 0.5
    assert s["soft_loss"] == pytest.approx(0.4333)
    assert s["per_workflow"] == {"w1": 0.5, "w2": 1.0}
    assert (s["questions"], s["records"]) == (3, 2)
