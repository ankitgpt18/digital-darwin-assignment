"""Unit tests for Section B prediction parser and evaluation metrics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

SECTION_B_DIR = Path(__file__).resolve().parent.parent
if str(SECTION_B_DIR) not in sys.path:
    sys.path.insert(0, str(SECTION_B_DIR))

from eval_model import evaluate_predictions
from predict import parse_model_json


def test_parse_model_json_strips_think_and_normalizes() -> None:
    raw = """<think>reasoning here</think>
```json
{
  "doc_type": "Tax Invoice",
  "payment_mode": "UPI",
  "vendor_name": "Navsari Precision Bearings Pvt Ltd",
  "gstin": "24aabcn1234m1z5",
  "invoice_date": "2026-05-14",
  "total_inr": "Rs. 142,850.50"
}
```"""
    parsed = parse_model_json(raw)
    assert parsed["doc_type"] == "tax_invoice"
    assert parsed["payment_mode"] == "upi"
    assert parsed["gstin"] == "24AABCN1234M1Z5"
    assert parsed["total_inr"] == 142850.50


def test_evaluate_predictions_metrics(tmp_path: Path) -> None:
    gold = tmp_path / "gold.jsonl"
    preds = tmp_path / "preds.jsonl"
    gold.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "TS-1",
                        "input": "x",
                        "output": {
                            "doc_type": "tax_invoice",
                            "payment_mode": "neft",
                            "vendor_name": "Alpha",
                            "gstin": "27AAAAA0000A1Z5",
                            "invoice_date": "2026-01-01",
                            "total_inr": 1000.0,
                        },
                    }
                ),
                json.dumps(
                    {
                        "id": "TS-2",
                        "input": "y",
                        "output": {
                            "doc_type": "credit_note",
                            "payment_mode": None,
                            "vendor_name": "Beta",
                            "gstin": None,
                            "invoice_date": "2026-02-02",
                            "total_inr": 500.0,
                        },
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )
    preds.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "TS-1",
                        "output": {
                            "doc_type": "tax_invoice",
                            "payment_mode": "neft",
                            "vendor_name": "Alpha",
                            "gstin": "27AAAAA0000A1Z5",
                            "invoice_date": "2026-01-01",
                            "total_inr": 1000.0,
                        },
                    }
                ),
                json.dumps(
                    {
                        "id": "TS-2",
                        "output": {
                            "doc_type": "credit_note",
                            "payment_mode": None,
                            "vendor_name": "Beta",
                            "gstin": None,
                            "invoice_date": "2026-02-02",
                            "total_inr": 500.0,
                        },
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )
    res = evaluate_predictions(gold, preds)
    assert res["valid_json_share"] == 1.0
    assert res["field_f1"] == 1.0
    assert res["exact_match"] == 1.0
