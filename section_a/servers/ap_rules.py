"""MCP stdio server: ap_rules (validate_gstin, check_line_tolerance, classify_exception)."""

from __future__ import annotations

import re
from typing import Any

from mcp.server.mcpserver import MCPServer

mcp = MCPServer("ap_rules")

GSTIN_RE = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")
VALID_STATE_CODES = {f"{i:02d}" for i in range(1, 39)} | {"97"}
OUR_STATE_CODE = "27"
PRICE_TOLERANCE = 0.02
HOLD_CODES = {"E03", "E05", "E06", "E07"}


@mcp.tool()
def validate_gstin(gstin: str, expected_state_code: str | None = None) -> dict[str, Any]:
    """Validate Indian GSTIN syntax, state code, and optional expected vendor state code."""
    raw = (gstin or "").strip().upper()
    errors: list[str] = []

    if not GSTIN_RE.match(raw):
        errors.append("GSTIN does not match 15-character Indian GSTIN format.")
        state_code = raw[:2] if len(raw) >= 2 and raw[:2].isdigit() else None
    else:
        state_code = raw[:2]
        if state_code not in VALID_STATE_CODES:
            errors.append(f"Invalid GST state code '{state_code}'.")
        if expected_state_code and state_code != expected_state_code.strip():
            errors.append(
                f"GSTIN state code '{state_code}' does not match expected state code '{expected_state_code.strip()}'."
            )

    return {
        "gstin": raw,
        "valid": len(errors) == 0,
        "state_code": state_code,
        "errors": errors,
    }


@mcp.tool()
def check_line_tolerance(
    line_no: int,
    invoiced_qty: float,
    invoiced_unit_price_inr: float,
    po_qty: float,
    po_unit_price_inr: float,
    received_qty: float | None = None,
) -> dict[str, Any]:
    """Check a single invoice line against PO price (+-2% tolerance) and GRN received qty.

    Returns line exception codes (E01, E02, E03) and line payable base before GST.
    """
    codes: list[str] = []

    if po_unit_price_inr <= 0:
        price_diff_pct = 0.0 if invoiced_unit_price_inr == 0 else 100.0
        if invoiced_unit_price_inr != po_unit_price_inr:
            codes.append("E01")
    else:
        rel_diff = abs(invoiced_unit_price_inr - po_unit_price_inr) / po_unit_price_inr
        price_diff_pct = round(rel_diff * 100.0, 4)
        if rel_diff > PRICE_TOLERANCE + 1e-9:
            codes.append("E01")

    if received_qty is None:
        codes.append("E03")
        payable_qty = 0.0
    else:
        if invoiced_qty > received_qty + 1e-9:
            codes.append("E02")
        payable_qty = max(0.0, min(float(invoiced_qty), float(received_qty)))

    payable_unit_price = max(0.0, min(float(invoiced_unit_price_inr), float(po_unit_price_inr)))
    line_payable_base = round(payable_qty * payable_unit_price, 2)

    return {
        "line_no": int(line_no),
        "price_diff_pct": price_diff_pct,
        "within_price_tolerance": "E01" not in codes,
        "qty_within_received": ("E02" not in codes) and ("E03" not in codes),
        "exception_codes": codes,
        "payable_qty": payable_qty,
        "payable_unit_price_inr": payable_unit_price,
        "line_payable_base_inr": line_payable_base,
    }


@mcp.tool()
def classify_exception(
    vendor_state_code: str | None = None,
    charged_tax_type: str | None = None,
    gstin_valid: bool = True,
    has_po: bool = True,
    has_grn: bool = True,
    duplicate_invoice: bool = False,
    vendor_blocked: bool = False,
    line_results: list[dict[str, Any]] | None = None,
    gst_rate_pct: float = 18.0,
) -> dict[str, Any]:
    """Combine line checks, GRN/PO status, GST rules, duplicate, and vendor status into E01-E07 and payable amount."""
    codes: set[str] = set()
    raw_lines = line_results or []
    lines = [
        {str(k).strip(" \"',"): v for k, v in lr.items()} if isinstance(lr, dict) else {}
        for lr in raw_lines
    ]

    for lr in lines:
        for c in lr.get("exception_codes", []) or []:
            codes.add(str(c))

    if not has_po or not has_grn:
        codes.add("E03")

    clean_state = (vendor_state_code or "").strip()
    expected_tax_type = "CGST_SGST" if clean_state == OUR_STATE_CODE else "IGST"
    if charged_tax_type:
        raw_tax = charged_tax_type.strip().upper().replace("+", "_").replace(" ", "_").replace("/", "_")
        if "CGST" in raw_tax or "SGST" in raw_tax:
            norm_charged = "CGST_SGST"
        elif "IGST" in raw_tax:
            norm_charged = "IGST"
        else:
            norm_charged = raw_tax
        if norm_charged in {"CGST_SGST", "IGST"} and clean_state and norm_charged != expected_tax_type:
            codes.add("E04")

    if not gstin_valid:
        codes.add("E05")
    if duplicate_invoice:
        codes.add("E06")
    if vendor_blocked:
        codes.add("E07")

    sorted_codes = sorted(codes)

    if not has_po or not has_grn or "E03" in codes:
        match_status = "not_matched"
    elif "E01" in codes or "E02" in codes:
        match_status = "partial"
    else:
        match_status = "matched"

    hold = any(c in HOLD_CODES for c in codes)
    if hold:
        payable_amount = 0.0
    else:
        base_sum = sum(float(lr.get("line_payable_base_inr", 0.0)) for lr in lines)
        payable_amount = round(base_sum * (1.0 + float(gst_rate_pct) / 100.0), 2)

    return {
        "match_status": match_status,
        "exception_codes": sorted_codes,
        "expected_tax_type": expected_tax_type,
        "gstin_valid": bool(gstin_valid),
        "hold_invoice": hold,
        "payable_amount_inr": round(payable_amount, 2),
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
