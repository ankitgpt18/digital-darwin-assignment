"""Unit and integration tests for Section A MCP servers, AP rules, retries, traces, and budget."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

SECTION_A_DIR = Path(__file__).resolve().parent.parent
if str(SECTION_A_DIR) not in sys.path:
    sys.path.insert(0, str(SECTION_A_DIR))

from app.agents import process_case
from app.config import AppConfig
from app.llm import BudgetExceededError, CaseLLMBudget
from app.mcp_client import MCPToolkit, ToolExecutionError
from app.trace import CaseTracer
from servers.ap_rules import check_line_tolerance, classify_exception, validate_gstin


def test_data_meets_minimum_requirements() -> None:
    db_path = SECTION_A_DIR / "data" / "vridhi.db"
    docs_dir = SECTION_A_DIR / "data" / "docs"
    assert db_path.exists()
    with sqlite3.connect(db_path) as conn:
        total = 0
        for tbl in ["vendors", "pos", "po_lines", "grns", "grn_lines", "invoices"]:
            total += conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
    assert total >= 500
    docs = list(docs_dir.glob("*.txt"))
    assert len(docs) >= 30
    assert any("कर बीजक" in p.read_text(encoding="utf-8") for p in docs)


def test_gstin_and_rules_e01_to_e07() -> None:
    assert validate_gstin("27HLPCH1137N2ZA", "27")["valid"] is True
    assert validate_gstin("27AAACI1234F1A")["valid"] is False
    assert validate_gstin("00AABCM4567K1Z9")["valid"] is False

    # Within +2% -> no E01, pay lower of invoiced and PO price (100.0)
    ok_line = check_line_tolerance(1, 10, 101.5, 10, 100.0, 10)
    assert ok_line["exception_codes"] == []
    assert ok_line["line_payable_base_inr"] == 1000.0

    # Outside +2% -> E01, pay lower price
    e01_line = check_line_tolerance(1, 10, 108.0, 10, 100.0, 10)
    assert e01_line["exception_codes"] == ["E01"]
    assert e01_line["line_payable_base_inr"] == 1000.0

    # Excess qty -> E02, pay lower qty
    e02_line = check_line_tolerance(1, 15, 100.0, 15, 100.0, 10)
    assert e02_line["exception_codes"] == ["E02"]
    assert e02_line["line_payable_base_inr"] == 1000.0

    # E04 wrong tax type, E01/E02 partial still pays with GST
    res_partial = classify_exception(
        vendor_state_code="27",
        charged_tax_type="IGST",
        gstin_valid=True,
        has_po=True,
        has_grn=True,
        duplicate_invoice=False,
        vendor_blocked=False,
        line_results=[e01_line],
        gst_rate_pct=18.0,
    )
    assert res_partial["match_status"] == "partial"
    assert set(res_partial["exception_codes"]) == {"E01", "E04"}
    assert res_partial["payable_amount_inr"] == 1180.0

    # Hold codes E03, E05, E06, E07 -> payable_amount_inr == 0
    for kwargs in [
        {"has_grn": False},
        {"gstin_valid": False},
        {"duplicate_invoice": True},
        {"vendor_blocked": True},
    ]:
        held = classify_exception(
            vendor_state_code="27",
            charged_tax_type="CGST_SGST",
            line_results=[ok_line],
            **kwargs,
        )
        assert held["payable_amount_inr"] == 0.0


def test_mcp_stdio_all_servers() -> None:
    async def _run() -> None:
        async with MCPToolkit(
            data_db=str(SECTION_A_DIR / "data" / "vridhi.db"),
            docs_dir=str(SECTION_A_DIR / "data" / "docs"),
        ) as tk:
            assert len(tk.tool_to_server) == 10
            tracer = CaseTracer("TEST-MCP")
            inv = await tk.call_tool(
                agent="extractor_agent",
                tool_name="invoice_get_text",
                arguments={"invoice_id": "INV-001"},
                tracer=tracer,
            )
            assert inv["found"] is True
            po = await tk.call_tool(
                agent="matcher_agent",
                tool_name="po_get",
                arguments={"po_id": "PO-0001"},
                tracer=tracer,
            )
            assert po["found"] is True

    asyncio.run(_run())


def test_tool_retry_and_abstain_on_persistent_failure() -> None:
    async def _run() -> None:
        tk = MCPToolkit(data_db="unused", docs_dir="unused", tool_retries=1)
        failing_session = MagicMock()
        failing_session.call_tool = AsyncMock(side_effect=RuntimeError("simulated DB timeout"))
        tk.sessions["invoice_store"] = failing_session
        tk.tool_to_server["invoice_get_text"] = "invoice_store"

        tracer = CaseTracer("TEST-RETRY")
        with pytest.raises(ToolExecutionError):
            await tk.call_tool(
                agent="extractor_agent",
                tool_name="invoice_get_text",
                arguments={"invoice_id": "INV-001"},
                tracer=tracer,
            )
        # 1 initial call + 1 retry = 2 calls
        assert failing_session.call_tool.call_count == 2
        assert any(r["event"] == "error" for r in tracer.records)

    asyncio.run(_run())


def test_budget_cap_10_calls() -> None:
    budget = CaseLLMBudget(max_calls=10)
    for _ in range(10):
        budget.consume()
    with pytest.raises(BudgetExceededError):
        budget.consume()


def test_case_abstains_without_crashing_on_tool_failure(tmp_path: Path) -> None:
    async def _run() -> None:
        tk = MCPToolkit(data_db="unused", docs_dir="unused", tool_retries=1)
        failing_session = MagicMock()
        failing_session.call_tool = AsyncMock(side_effect=RuntimeError("disk offline"))
        tk.sessions["invoice_store"] = failing_session
        tk.tool_to_server["invoice_get_text"] = "invoice_store"
        tk.server_tools["invoice_store"] = [
            {
                "type": "function",
                "function": {"name": "invoice_get_text", "description": "get text", "parameters": {"type": "object"}},
            }
        ]
        tk.server_tools["erp_db"] = []
        tk.server_tools["ap_rules"] = []

        # Mock LLM: plan -> proceed, extractor -> calls invoice_get_text
        tc = MagicMock()
        tc.id = "call_1"
        tc.function.name = "invoice_get_text"
        tc.function.arguments = json.dumps({"invoice_id": "INV-001"})

        resp_plan = MagicMock()
        resp_plan.choices = [MagicMock(message=MagicMock(content='{"decision":"proceed","plan":"extract","extracted_identifiers":{"invoice_id":"INV-001"}}', tool_calls=None))]
        resp_ext = MagicMock()
        resp_ext.choices = [MagicMock(message=MagicMock(content="", tool_calls=[tc]))]

        mock_llm = MagicMock()
        mock_llm.chat = AsyncMock(side_effect=[resp_plan, resp_ext])

        cfg = AppConfig(data_db="", docs_dir="", llm_base_url="", llm_api_key="", llm_model="")
        res, tracer, _ = await process_case(
            case_id="TEST-FAIL",
            request_text="Process INV-001",
            toolkit=tk,
            llm=mock_llm,
            config=cfg,
        )
        assert res.status == "abstained"
        out_trace = tracer.write(tmp_path)
        lines = [json.loads(l) for l in out_trace.read_text(encoding="utf-8").splitlines()]
        for rec in lines:
            assert set(rec.keys()) == {"step", "agent", "event", "tool", "args", "status", "latency_ms"}
            assert rec["event"] in {"plan", "delegate", "tool_call", "tool_result", "final", "error"}

    asyncio.run(_run())
