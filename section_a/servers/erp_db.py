"""MCP stdio server: erp_db (po_get, po_lines, grn_by_po, grn_lines)."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
mcp = MCPServer("erp_db")


def _get_db_path() -> Path:
    return Path(os.environ.get("DATA_DB", str(DEFAULT_DATA_DIR / "vridhi.db")))


def _connect() -> sqlite3.Connection:
    db_path = _get_db_path()
    if not db_path.exists():
        raise FileNotFoundError(f"DATA_DB not found at {db_path}")
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


@mcp.tool()
def po_get(po_id: str) -> dict[str, Any]:
    """Fetch purchase order header and vendor metadata for a given po_id."""
    clean_po = po_id.strip()
    with _connect() as conn:
        row = conn.execute(
            """
            SELECT p.po_id, p.vendor_id, v.name AS vendor_name, v.gstin AS vendor_gstin,
                   v.state_code AS vendor_state_code, v.blocked AS vendor_blocked
            FROM pos p
            LEFT JOIN vendors v ON p.vendor_id = v.vendor_id
            WHERE p.po_id = ?
            """,
            (clean_po,),
        ).fetchone()
    if row is None:
        return {"found": False, "po_id": clean_po, "error": f"PO {clean_po} not found."}
    return {"found": True, **dict(row)}


@mcp.tool()
def po_lines(po_id: str) -> dict[str, Any]:
    """Fetch all line items for a purchase order ordered by line_no."""
    clean_po = po_id.strip()
    with _connect() as conn:
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT po_id, line_no, item, qty, unit_price_inr FROM po_lines WHERE po_id = ? ORDER BY line_no",
                (clean_po,),
            ).fetchall()
        ]
    return {"po_id": clean_po, "count": len(rows), "lines": rows}


@mcp.tool()
def grn_by_po(po_id: str) -> dict[str, Any]:
    """Find all goods-receipt notes (GRNs) linked to a purchase order."""
    clean_po = po_id.strip()
    with _connect() as conn:
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT grn_id, po_id FROM grns WHERE po_id = ? ORDER BY grn_id",
                (clean_po,),
            ).fetchall()
        ]
    return {"po_id": clean_po, "found": len(rows) > 0, "count": len(rows), "grns": rows}


@mcp.tool()
def grn_lines(grn_id: str) -> dict[str, Any]:
    """Fetch received line quantities for a given grn_id."""
    clean_grn = grn_id.strip()
    with _connect() as conn:
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT grn_id, line_no, qty_received FROM grn_lines WHERE grn_id = ? ORDER BY line_no",
                (clean_grn,),
            ).fetchall()
        ]
    return {"grn_id": clean_grn, "count": len(rows), "lines": rows}


if __name__ == "__main__":
    mcp.run(transport="stdio")
