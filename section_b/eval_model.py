"""Evaluation script for Section B: valid JSON share, field F1, exact match, and error inspection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

FIELDS = ("doc_type", "payment_mode", "vendor_name", "gstin", "invoice_date", "total_inr")


def _norm_val(field: str, val: Any) -> Any:
    if val is None:
        return None
    if field == "total_inr":
        try:
            return round(float(val), 2)
        except (TypeError, ValueError):
            return str(val).strip()
    if field == "gstin":
        return str(val).strip().upper()
    if field in {"doc_type", "payment_mode"}:
        return str(val).strip().lower()
    return " ".join(str(val).strip().split())


def evaluate_predictions(gold_path: Path, preds_path: Path, report_out: Path | None = None) -> dict[str, Any]:
    gold_rows = [json.loads(l) for l in gold_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    pred_rows = [json.loads(l) for l in preds_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(gold_rows) == len(pred_rows), f"Length mismatch: {len(gold_rows)} vs {len(pred_rows)}"

    n = len(gold_rows)
    valid_json = 0
    exact_match = 0
    tp = fp = fn = 0
    per_field_hits = {f: 0 for f in FIELDS}
    errors: list[dict[str, Any]] = []

    for g_row, p_row in zip(gold_rows, pred_rows):
        assert g_row["id"] == p_row["id"], f"Order mismatch: {g_row['id']} vs {p_row['id']}"
        g_out = g_row["output"]
        p_out = p_row["output"]

        is_valid = isinstance(p_out, dict) and all(f in p_out for f in FIELDS) and "_raw_error" not in p_out
        if is_valid:
            valid_json += 1

        all_ok = is_valid
        row_diffs = {}
        for f in FIELDS:
            gv = _norm_val(f, g_out.get(f))
            pv = _norm_val(f, p_out.get(f)) if isinstance(p_out, dict) else "__INVALID__"
            if gv == pv:
                per_field_hits[f] += 1
                if gv is not None:
                    tp += 1
            else:
                all_ok = False
                row_diffs[f] = {"gold": gv, "pred": pv}
                if pv is not None and gv is None:
                    fp += 1
                elif pv is None and gv is not None:
                    fn += 1
                else:
                    # Predicted non-null wrong value -> counts as both FP and FN
                    fp += 1
                    fn += 1

        if all_ok:
            exact_match += 1
        elif len(errors) < 20:
            errors.append(
                {
                    "id": g_row["id"],
                    "input_snippet": g_row["input"][:240],
                    "gold": g_out,
                    "pred": p_out,
                    "diffs": row_diffs,
                }
            )

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    field_f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    summary = {
        "total_rows": n,
        "valid_json_share": round(valid_json / n, 4),
        "field_precision": round(precision, 4),
        "field_recall": round(recall, 4),
        "field_f1": round(field_f1, 4),
        "exact_match": round(exact_match / n, 4),
        "per_field_accuracy": {f: round(per_field_hits[f] / n, 4) for f in FIELDS},
        "sample_errors": errors[:10],
    }

    if report_out is not None:
        report_out.parent.mkdir(parents=True, exist_ok=True)
        report_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Section B JSON extraction predictions.")
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--preds", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    res = evaluate_predictions(args.gold, args.preds, args.out)
    print(json.dumps({k: v for k, v in res.items() if k != "sample_errors"}, indent=2))


if __name__ == "__main__":
    main()
