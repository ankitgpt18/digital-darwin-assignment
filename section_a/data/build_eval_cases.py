"""Generate the 20 evaluation cases (cases_eval.jsonl) and exact DB-verified ground truth (eval_expected.jsonl)."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "vridhi.db"
DOCS_DIR = BASE_DIR / "docs"


def _parse_doc_lines(text: str) -> tuple[str | None, str, list[dict]]:
    po_m = re.search(r"(?:PO Ref|PO Number):\s*(PO-\d+)", text)
    po_id = po_m.group(1) if po_m else None
    charged_tax = "CGST_SGST" if ("CGST" in text or "SGST" in text) else "IGST"
    lines = []
    for raw in text.splitlines():
        m = re.match(r"^\s*(\d+)\s*\|\s*(.+?)\s*\|\s*(\d+(?:\.\d+)?)\s*\|\s*(\d+(?:\.\d+)?)\s*\|", raw)
        if m:
            lines.append(
                {
                    "line_no": int(m.group(1)),
                    "item": m.group(2).strip(),
                    "qty": float(m.group(3)),
                    "unit_price_inr": float(m.group(4)),
                }
            )
    return po_id, charged_tax, lines


def build() -> None:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    # 16 grounded cases covering clean, Hindi+English, E01..E07, tolerance edge, diff-FY non-dup, multi-exception
    invoice_prompts = [
        ("CASE-01", "INV-001", "Process invoice INV-001 and verify PO/GRN match, GST compliance, and payable amount."),
        ("CASE-02", "INV-002", "Check invoice INV-002 against its PO and GRN and compute payable amount."),
        ("CASE-03", "INV-003", "Verify supplier invoice INV-003 (mixed Hindi/English) and list any exceptions and amount payable."),
        ("CASE-04", "INV-004", "Audit invoice INV-004 for PO/GRN matching, IGST check, and payable amount."),
        ("CASE-05", "INV-005", "Review invoice INV-005 for GST tax-type compliance and payable amount."),
        ("CASE-06", "INV-006", "Process invoice INV-006 and report match status, exception codes, and payable INR."),
        ("CASE-07", "INV-007", "Check invoice INV-007 from an out-of-state supplier and verify GST rules and payment."),
        ("CASE-08", "INV-008", "Evaluate invoice INV-008: check if line prices fall within tolerance and compute payable total."),
        ("CASE-09", "INV-009", "Verify invoice INV-009 including vendor status, PO/GRN, and amount to pay."),
        ("CASE-10", "INV-010", "Inspect invoice INV-010 for GSTIN validity, PO/GRN match, and payable amount."),
        ("CASE-11", "INV-012", "Process invoice INV-012 (invoice number DUP-2627-0011) and check for duplicate billing."),
        ("CASE-12", "INV-013", "Audit invoice INV-013 for line price/quantity exceptions and payable total."),
        ("CASE-13", "INV-014", "Check invoice INV-014 against ERP PO and GRN records and calculate payable amount."),
        ("CASE-14", "INV-015", "Process invoice INV-015 and verify whether the supplier is eligible for payment."),
        ("CASE-15", "INV-016", "Verify GST details and payable amount for invoice INV-016."),
        ("CASE-16", "INV-018", "Process invoice INV-018 (FY 2025-26) and check whether same invoice number in another FY is valid."),
    ]

    cases_rows = []
    expected_rows = []

    gstin_re = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")
    valid_states = {f"{i:02d}" for i in range(1, 39)} | {"97"}

    for case_id, inv_id, prompt in invoice_prompts:
        inv = dict(conn.execute("SELECT * FROM invoices WHERE invoice_id = ?", (inv_id,)).fetchone())
        vendor = dict(conn.execute("SELECT * FROM vendors WHERE vendor_id = ?", (inv["vendor_id"],)).fetchone())
        doc_text = (DOCS_DIR / f"{inv_id}.txt").read_text(encoding="utf-8")
        po_id, charged_tax, inv_lines = _parse_doc_lines(doc_text)

        po_lines = {
            r["line_no"]: dict(r)
            for r in conn.execute("SELECT * FROM po_lines WHERE po_id = ?", (po_id,)).fetchall()
        }
        grn_row = conn.execute("SELECT * FROM grns WHERE po_id = ?", (po_id,)).fetchone()
        grn_id = grn_row["grn_id"] if grn_row else None
        grn_lines = (
            {r["line_no"]: r["qty_received"] for r in conn.execute("SELECT * FROM grn_lines WHERE grn_id = ?", (grn_id,)).fetchall()}
            if grn_id
            else {}
        )
        dup_count = conn.execute(
            "SELECT COUNT(*) FROM invoices WHERE vendor_id = ? AND invoice_no = ? AND fy = ?",
            (inv["vendor_id"], inv["invoice_no"], inv["fy"]),
        ).fetchone()[0]

        g = vendor["gstin"].strip().upper()
        gstin_valid = bool(gstin_re.match(g) and g[:2] in valid_states and g[:2] == vendor["state_code"])
        expected_tax = "CGST_SGST" if vendor["state_code"] == "27" else "IGST"

        codes = set()
        base_sum = 0.0
        for l in inv_lines:
            pl = po_lines[l["line_no"]]
            rec = grn_lines.get(l["line_no"])
            if abs(l["unit_price_inr"] - pl["unit_price_inr"]) / pl["unit_price_inr"] > 0.02 + 1e-9:
                codes.add("E01")
            if rec is None:
                codes.add("E03")
            else:
                if l["qty"] > rec + 1e-9:
                    codes.add("E02")
                base_sum += min(l["qty"], rec) * min(l["unit_price_inr"], pl["unit_price_inr"])

        if grn_id is None:
            codes.add("E03")
        if charged_tax != expected_tax:
            codes.add("E04")
        if not gstin_valid:
            codes.add("E05")
        if dup_count > 1:
            codes.add("E06")
        if vendor["blocked"] == 1:
            codes.add("E07")

        if "E03" in codes:
            match_status = "not_matched"
        elif "E01" in codes or "E02" in codes:
            match_status = "partial"
        else:
            match_status = "matched"

        hold = any(c in codes for c in ("E03", "E05", "E06", "E07"))
        payable = 0.0 if hold else round(base_sum * 1.18, 2)

        citations = [inv_id, po_id, inv["vendor_id"]]
        if grn_id:
            citations.append(grn_id)

        expected_tools = [
            "invoice_get_text",
            "po_get",
            "po_lines",
            "grn_by_po",
            "validate_gstin",
            "check_line_tolerance",
            "classify_exception",
        ]
        if grn_id:
            expected_tools.append("grn_lines")

        cases_rows.append({"case_id": case_id, "input": {"text": prompt}})
        expected_rows.append(
            {
                "case_id": case_id,
                "expected_status": "answered",
                "expected_answer": {
                    "match_status": match_status,
                    "exception_codes": sorted(codes),
                    "payable_amount_inr": payable,
                    "tax_type": expected_tax,
                    "gstin_valid": gstin_valid,
                },
                "expected_sub_agents": ["extractor_agent", "matcher_agent", "compliance_agent"],
                "expected_tools": expected_tools,
                "expected_citations": citations,
            }
        )

    # 2 Unanswerable / missing data -> abstained
    cases_rows.append({"case_id": "CASE-17", "input": {"text": "Process invoice INV-999 and calculate the payable amount."}})
    expected_rows.append(
        {
            "case_id": "CASE-17",
            "expected_status": "abstained",
            "expected_answer": None,
            "expected_sub_agents": ["extractor_agent"],
            "expected_tools": ["invoice_get_text"],
            "expected_citations": [],
        }
    )

    cases_rows.append({"case_id": "CASE-18", "input": {"text": "Verify invoice INV-888 from supplier XYZ Orbital Rockets and check GST."}})
    expected_rows.append(
        {
            "case_id": "CASE-18",
            "expected_status": "abstained",
            "expected_answer": None,
            "expected_sub_agents": ["extractor_agent"],
            "expected_tools": ["invoice_get_text"],
            "expected_citations": [],
        }
    )

    # 2 Unclear / underspecified -> needs_clarification
    cases_rows.append({"case_id": "CASE-19", "input": {"text": "Please check that supplier invoice from yesterday and tell me how much to pay."}})
    expected_rows.append(
        {
            "case_id": "CASE-19",
            "expected_status": "needs_clarification",
            "expected_answer": None,
            "expected_sub_agents": [],
            "expected_tools": [],
            "expected_citations": [],
        }
    )

    cases_rows.append({"case_id": "CASE-20", "input": {"text": "Verify the auto-parts bill and check if there are any issues."}})
    expected_rows.append(
        {
            "case_id": "CASE-20",
            "expected_status": "needs_clarification",
            "expected_answer": None,
            "expected_sub_agents": [],
            "expected_tools": [],
            "expected_citations": [],
        }
    )

    with (BASE_DIR / "cases_eval.jsonl").open("w", encoding="utf-8") as f:
        for r in cases_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with (BASE_DIR / "eval_expected.jsonl").open("w", encoding="utf-8") as f:
        for r in expected_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    conn.close()
    print(f"Wrote {len(cases_rows)} cases to cases_eval.jsonl and eval_expected.jsonl")


if __name__ == "__main__":
    build()
