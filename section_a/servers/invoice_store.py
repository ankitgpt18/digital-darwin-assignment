"""MCP stdio server: invoice_store (invoice_list, invoice_get_text, vendor_search)."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
mcp = MCPServer("invoice_store")


def _get_db_path() -> Path:
    return Path(os.environ.get("DATA_DB", str(DEFAULT_DATA_DIR / "vridhi.db")))


def _get_docs_dir() -> Path:
    return Path(os.environ.get("DOCS_DIR", str(DEFAULT_DATA_DIR / "docs")))


def _connect() -> sqlite3.Connection:
    db_path = _get_db_path()
    if not db_path.exists():
        raise FileNotFoundError(f"DATA_DB not found at {db_path}")
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


@mcp.tool()
def invoice_list(
    vendor_id: str | None = None,
    invoice_no: str | None = None,
    fy: str | None = None,
    status: str | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    """List invoice records from the ERP invoices table with optional filters.

    Also returns duplicate_groups for (vendor_id, invoice_no, fy) pairs appearing > 1 time.
    """
    clauses: list[str] = []
    params: list[Any] = []
    if vendor_id:
        clauses.append("vendor_id = ?")
        params.append(vendor_id.strip())
    if invoice_no:
        clauses.append("invoice_no = ?")
        params.append(invoice_no.strip())
    if fy:
        clauses.append("fy = ?")
        params.append(fy.strip())
    if status:
        clauses.append("status = ?")
        params.append(status.strip())

    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    safe_limit = max(1, min(int(limit), 500))

    with _connect() as conn:
        rows = [
            dict(r)
            for r in conn.execute(
                f"SELECT invoice_id, vendor_id, invoice_no, fy, status FROM invoices{where} ORDER BY invoice_id LIMIT ?",
                (*params, safe_limit),
            ).fetchall()
        ]
        dup_rows = [
            dict(r)
            for r in conn.execute(
                f"""
                SELECT vendor_id, invoice_no, fy, COUNT(*) AS count
                FROM invoices{where}
                GROUP BY vendor_id, invoice_no, fy
                HAVING COUNT(*) > 1
                """,
                tuple(params),
            ).fetchall()
        ]

    return {
        "count": len(rows),
        "invoices": rows,
        "duplicate_groups": dup_rows,
    }


@mcp.tool()
def invoice_get_text(invoice_id: str) -> dict[str, Any]:
    """Read the raw scanned OCR text for a given invoice_id (<DOCS_DIR>/<invoice_id>.txt)."""
    clean_id = Path(invoice_id.strip()).name
    if not clean_id or clean_id != invoice_id.strip() or "/" in invoice_id or "\\" in invoice_id:
        return {"found": False, "invoice_id": invoice_id, "error": "Invalid invoice_id format."}

    docs_dir = _get_docs_dir()
    file_path = docs_dir / f"{clean_id}.txt"
    if not file_path.exists():
        return {"found": False, "invoice_id": clean_id, "error": f"Document {clean_id}.txt not found in DOCS_DIR."}

    text = file_path.read_text(encoding="utf-8", errors="replace")
    return {"found": True, "invoice_id": clean_id, "file_name": file_path.name, "text": text}


@mcp.tool()
def vendor_search(query: str | None = None, vendor_id: str | None = None) -> dict[str, Any]:
    """Search vendors by exact vendor_id or partial match on name or GSTIN."""
    with _connect() as conn:
        if vendor_id:
            rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT vendor_id, name, gstin, state_code, blocked FROM vendors WHERE vendor_id = ?",
                    (vendor_id.strip(),),
                ).fetchall()
            ]
        elif query:
            like = f"%{query.strip()}%"
            rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT vendor_id, name, gstin, state_code, blocked FROM vendors WHERE name LIKE ? OR gstin LIKE ? OR vendor_id LIKE ? ORDER BY vendor_id LIMIT 25",
                    (like, like, like),
                ).fetchall()
            ]
        else:
            rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT vendor_id, name, gstin, state_code, blocked FROM vendors ORDER BY vendor_id LIMIT 25"
                ).fetchall()
            ]

    return {"count": len(rows), "vendors": rows}


if __name__ == "__main__":
    mcp.run(transport="stdio")
