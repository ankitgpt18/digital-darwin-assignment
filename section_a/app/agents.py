"""Orchestrator and 3 specialized MCP-enabled sub-agents for AP invoice processing."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from .config import AppConfig
from .llm import BudgetExceededError, CaseLLMBudget, LLMClient, extract_json_object
from .mcp_client import MCPToolkit, ToolExecutionError
from .schemas import AgentMessage, CaseResult, FinalAnswer
from .trace import CaseTracer

ORCHESTRATOR_PLAN_PROMPT = """You are the Orchestrator Agent for Vridhi Components (state_code = "27", Pune).
Read the user request and decide how to proceed.
Return ONLY valid JSON:
{
  "decision": "proceed" | "needs_clarification" | "abstain",
  "question_or_reason": "string (only if needs_clarification or abstain, else empty)",
  "plan": "short step-by-step plan",
  "extracted_identifiers": {"invoice_id": null or str, "invoice_no": null or str, "po_id": null or str, "vendor_name": null or str, "fy": null or str}
}

Rules:
- Identifiers starting with "INV-" (like "INV-001") are `invoice_id`, whereas supplier bill numbers (like "VC-2627-0001" or "DUP-2627-0011") are `invoice_no`.
- Choose "needs_clarification" ONLY if the request lacks enough information to identify WHICH invoice/document/PO to process (e.g., "check the latest bill" or "verify that supplier invoice" with no invoice ID, invoice number, PO number, or vendor+period).
- Choose "abstain" ONLY if the request asks for something completely outside AP invoice matching/GST/payable calculation.
- Otherwise choose "proceed"."""

EXTRACTOR_PROMPT = """You are extractor_agent for Vridhi Components.
Your job: Use the available MCP tools to locate the target invoice document and read its fields and line items.
Choose the right tools yourself based on the goal and inputs:
- If an `invoice_id` (e.g. "INV-001") is known, call `invoice_get_text(invoice_id=...)` directly (and optionally `invoice_list` / `vendor_search` if needed).
- If only an `invoice_no` (e.g. "DUP-2627-0011") or vendor name is given, call `invoice_list` / `vendor_search` first to discover the `invoice_id`, then call `invoice_get_text`.

Once you have inspected the tool results, return ONLY valid JSON:
{
  "found": true | false,
  "reason_if_missing": "string or null",
  "invoice_id": "string or null",
  "invoice_no": "string or null",
  "fy": "string or null",
  "vendor_id": "string or null",
  "vendor_name": "string or null",
  "gstin": "string or null",
  "vendor_state_code": "string or null",
  "po_id": "string or null",
  "charged_tax_type": "CGST_SGST" | "IGST" | "UNKNOWN",
  "gst_rate_pct": 18,
  "lines": [
    {"line_no": 1, "item": "str", "qty": 0, "unit_price_inr": 0.0}
  ],
  "citations": ["INV-...", "V..."],
  "notes": "short factual note"
}
Note: gst_rate_pct is the TOTAL GST percentage (e.g., CGST 9% + SGST 9% = 18, or IGST 18% = 18).
If the requested invoice document does not exist in the store, set "found": false and explain in "reason_if_missing". Do NOT invent or guess values."""

MATCHER_PROMPT = """You are matcher_agent for Vridhi Components.
Your job: Use the available MCP tools to look up the PO, PO lines, GRN(s), GRN lines, vendor record, and invoice duplicates in ERP, and match every invoice line against PO and GRN.

Tool Workflow (follow strictly while tools are available):
- Phase 1: Call `po_get`, `po_lines`, `grn_by_po`, and `invoice_list(vendor_id=..., invoice_no=..., fy=...)` in parallel.
- Phase 2: If `grn_by_po` returned any GRN(s), you MUST call `grn_lines(grn_id=...)` next. NEVER guess `received_qty` without calling `grn_lines`!
- Duplicate rule (E06): `duplicate_invoice` is true ONLY if `invoice_list` shows count > 1 for the SAME `vendor_id`, SAME `invoice_no`, and SAME `fy`.
- If `po_id` is missing or `po_get` returns `found=false`, set `has_po=false`. If `grn_by_po` returns `count==0`, set `has_grn=false` and `received_qty=null`.

ONLY AFTER all tool lookups (including `grn_lines` if a GRN exists and `invoice_list`) are complete, output JSON:
{
  "has_po": true | false,
  "po_id": "string or null",
  "has_grn": true | false,
  "grn_ids": ["GRN-..."],
  "vendor_id": "string or null",
  "vendor_state_code": "string or null",
  "vendor_gstin": "string or null",
  "vendor_blocked": true | false,
  "duplicate_invoice": true | false,
  "matched_lines": [
    {
      "line_no": 1,
      "item": "str",
      "invoiced_qty": 0,
      "invoiced_unit_price_inr": 0.0,
      "po_qty": 0,
      "po_unit_price_inr": 0.0,
      "received_qty": null or number
    }
  ],
  "citations": ["PO-...", "GRN-...", "V..."],
  "notes": "short factual matching summary"
}"""

COMPLIANCE_PROMPT = """You are compliance_agent for Vridhi Components (our state_code = "27").
Your job: Use the available ap_rules MCP tools to validate GSTIN, check EVERY line's price/qty tolerance, and classify exceptions (E01-E07) and exact payable amount.

Tool Workflow (follow strictly while tools are available):
- Phase 1: Call `validate_gstin(gstin=..., expected_state_code=...)` AND `check_line_tolerance(...)` for EVERY line in `matched_lines` in parallel.
- Phase 2: Call `classify_exception(vendor_state_code=..., charged_tax_type=..., gstin_valid=..., has_po=..., has_grn=..., duplicate_invoice=..., vendor_blocked=..., line_results=[...all check_line_tolerance results...], gst_rate_pct=...)`.
- NEVER calculate exception codes or payable amount manually without calling `classify_exception`!

ONLY AFTER `validate_gstin`, `check_line_tolerance` (all lines), and `classify_exception` are complete, output JSON:
{
  "match_status": "matched" | "partial" | "not_matched",
  "exception_codes": ["E01", ...],
  "payable_amount_inr": 0.0,
  "tax_type": "CGST_SGST" | "IGST",
  "gstin_valid": true | false,
  "exception_note": "concise summary <= 90 words",
  "notes": "short compliance note"
}"""

ORCHESTRATOR_FINAL_PROMPT = """You are the Orchestrator Agent combining all sub-agent findings into the final answer.
Return ONLY valid JSON:
{
  "status": "answered" | "abstained",
  "match_status": "matched" | "partial" | "not_matched",
  "exception_codes": [],
  "payable_amount_inr": 0.00,
  "tax_type": "CGST_SGST" | "IGST",
  "gstin_valid": true | false,
  "exception_note": "concise factual explanation, strictly <= 100 words"
}
Use exact values from compliance_agent. Round payable_amount_inr to 2 decimal places."""


@dataclass
class SharedCaseNotes:
    """Shared state and audit record maintained across agents for one case."""

    case_id: str
    request_text: str
    notes: dict[str, Any] = field(default_factory=dict)
    handoffs: list[dict[str, Any]] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    sub_agents_called: list[str] = field(default_factory=list)
    tools_called: list[str] = field(default_factory=list)

    def add_citations(self, items: list[str] | None) -> None:
        for item in items or []:
            s = str(item).strip()
            if s and s not in self.citations:
                self.citations.append(s)


async def _run_sub_agent(
    *,
    agent_name: str,
    system_prompt: str,
    handoff: AgentMessage,
    allowed_servers: list[str],
    shared: SharedCaseNotes,
    toolkit: MCPToolkit,
    llm: LLMClient,
    budget: CaseLLMBudget,
    tracer: CaseTracer,
    max_turns: int = 5,
    reserve_downstream: int = 0,
) -> dict[str, Any]:
    """Execute a sub-agent with autonomous MCP tool selection inside the shared LLM budget."""
    if agent_name not in shared.sub_agents_called:
        shared.sub_agents_called.append(agent_name)

    wire_msg = handoff.to_wire()
    shared.handoffs.append(wire_msg)
    tracer.log(
        agent=handoff.from_agent,
        event="delegate",
        tool=None,
        args=wire_msg,
        status="ok",
        latency_ms=0.0,
    )

    tools = toolkit.tools_for_servers(allowed_servers)
    compact_notes = {
        k: (v.get("notes") if isinstance(v, dict) and "notes" in v else v)
        for k, v in shared.notes.items()
    }
    user_payload = {
        "handoff": wire_msg,
        "shared_notes": compact_notes,
    }
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
    ]

    force_required = False
    for turn in range(max_turns):
        # Keep tools available while turns and reserved downstream budget remain
        can_use_tools = (turn < max_turns - 1) and ((budget.remaining - reserve_downstream) > 1)
        use_tools = tools if can_use_tools else None
        if use_tools is None and turn > 0:
            # Summarize accumulated tool observations in a fresh tool-free prompt so strict APIs never emit tool_calls with tools=None
            summary_messages = [
                {"role": "system", "content": system_prompt + "\nIMPORTANT: All tool calls are complete. Do NOT invoke tools; return ONLY the JSON object."},
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "handoff": wire_msg,
                            "shared_notes": compact_notes,
                            "collected_tool_outputs": [
                                json.loads(m["content"]) for m in messages if m.get("role") == "tool"
                            ],
                        },
                        ensure_ascii=False,
                    ),
                },
            ]
            t0 = time.perf_counter()
            resp = await llm.chat(messages=summary_messages, budget=budget, tools=None)
        else:
            t0 = time.perf_counter()
            tc_mode = "required" if (use_tools and force_required) else "auto"
            force_required = False
            resp = await llm.chat(messages=messages, budget=budget, tools=use_tools, tool_choice=tc_mode)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        msg = resp.choices[0].message

        tool_calls = getattr(msg, "tool_calls", None) or []
        if tool_calls:
            if hasattr(msg, "model_dump"):
                assistant_dict = msg.model_dump(exclude_none=True)
            else:
                assistant_dict = {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments or "{}",
                            },
                        }
                        for tc in tool_calls
                    ],
                }
            messages.append(assistant_dict)

            for tc in tool_calls:
                tname = tc.function.name
                try:
                    targs = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    targs = {}
                if tname not in shared.tools_called:
                    shared.tools_called.append(tname)
                result = await toolkit.call_tool(
                    agent=agent_name,
                    tool_name=tname,
                    arguments=targs,
                    tracer=tracer,
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )
            continue

        parsed = extract_json_object(msg.content or "{}")

        # Reflexion guard: if an agent shortcuts without verifying via tools while turns/budget remain, nudge it once
        if can_use_tools and not parsed.get("_reflexion_done"):
            nudge: str | None = None
            if agent_name == "matcher_agent":
                missing_checks = []
                if parsed.get("has_grn") and "grn_lines" not in shared.tools_called:
                    missing_checks.append("grn_lines")
                if parsed.get("vendor_id") and "invoice_list" not in shared.tools_called:
                    missing_checks.append("invoice_list")
                if missing_checks:
                    nudge = (
                        f"You have not called {', '.join(missing_checks)} yet. "
                        "Never guess received_qty or duplicate_invoice: call those tools now before returning final JSON."
                    )
            elif agent_name == "compliance_agent":
                if "classify_exception" not in shared.tools_called:
                    nudge = (
                        "You must call check_line_tolerance for every line and classify_exception before returning final JSON. "
                        "Do not compute exceptions or payable amounts manually."
                    )
            if nudge and (budget.remaining - reserve_downstream) > 1:
                messages.append({"role": "user", "content": nudge})
                force_required = True
                continue

        shared.notes[agent_name] = parsed
        shared.add_citations(parsed.get("citations"))
        tracer.log(
            agent=agent_name,
            event="plan",
            tool=None,
            args={"notes": parsed.get("notes", "completed"), "latency_llm_ms": round(elapsed_ms, 2)},
            status="ok",
            latency_ms=elapsed_ms,
        )
        return parsed

    # If max_turns exhausted while still issuing tool calls, ask once for JSON if budget remains
    if budget.remaining > 0:
        messages.append(
            {"role": "user", "content": "Now summarize your findings and return ONLY the required JSON."}
        )
        t0 = time.perf_counter()
        resp = await llm.chat(messages=messages, budget=budget, tools=None)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        parsed = extract_json_object(resp.choices[0].message.content or "{}")
        shared.notes[agent_name] = parsed
        shared.add_citations(parsed.get("citations"))
        tracer.log(
            agent=agent_name,
            event="plan",
            tool=None,
            args={"notes": parsed.get("notes", "completed")},
            status="ok",
            latency_ms=elapsed_ms,
        )
        return parsed

    raise BudgetExceededError(f"{agent_name} exhausted LLM budget before returning JSON.")


def _cap_words(text: str, max_words: int = 100) -> str:
    words = (text or "").strip().split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words])


async def process_case(
    *,
    case_id: str,
    request_text: str,
    toolkit: MCPToolkit,
    llm: LLMClient,
    config: AppConfig,
) -> tuple[CaseResult, CaseTracer, dict[str, Any]]:
    """Run one case end-to-end through the orchestrator and 3 sub-agents."""
    tracer = CaseTracer(case_id)
    budget = CaseLLMBudget(max_calls=config.max_llm_calls)
    shared = SharedCaseNotes(case_id=case_id, request_text=request_text)

    try:
        # 1. Orchestrator planning step
        t0 = time.perf_counter()
        plan_resp = await llm.chat(
            messages=[
                {"role": "system", "content": ORCHESTRATOR_PLAN_PROMPT},
                {"role": "user", "content": request_text},
            ],
            budget=budget,
            tools=None,
        )
        plan_ms = (time.perf_counter() - t0) * 1000.0
        plan_data = extract_json_object(plan_resp.choices[0].message.content or "{}")
        shared.notes["orchestrator_plan"] = plan_data
        tracer.log(
            agent="orchestrator",
            event="plan",
            tool=None,
            args={"decision": plan_data.get("decision"), "plan": plan_data.get("plan")},
            status="ok",
            latency_ms=plan_ms,
        )

        decision = plan_data.get("decision", "proceed")
        if decision == "needs_clarification":
            question = plan_data.get("question_or_reason") or "Please specify the invoice ID, invoice number, or PO number to process."
            res = CaseResult(
                case_id=case_id,
                status="needs_clarification",
                final_answer={"question": question},
                citations=[],
            )
            tracer.log(agent="orchestrator", event="final", tool=None, args=res.model_dump(), status="ok")
            return res, tracer, _meta(shared, budget)

        if decision == "abstain":
            reason = plan_data.get("question_or_reason") or "Request is outside available invoice/PO/GRN AP scope."
            res = CaseResult(
                case_id=case_id,
                status="abstained",
                final_answer={"reason": reason},
                citations=[],
            )
            tracer.log(agent="orchestrator", event="final", tool=None, args=res.model_dump(), status="ok")
            return res, tracer, _meta(shared, budget)

        # 2. Delegate to extractor_agent
        ext_msg = AgentMessage(
            **{
                "from": "orchestrator",
                "to": "extractor_agent",
                "goal": "Locate and extract all fields and line items from the requested invoice.",
                "inputs": {
                    "request_text": request_text,
                    "identifiers": plan_data.get("extracted_identifiers", {}),
                },
            }
        )
        ext_out = await _run_sub_agent(
            agent_name="extractor_agent",
            system_prompt=EXTRACTOR_PROMPT,
            handoff=ext_msg,
            allowed_servers=["invoice_store"],
            shared=shared,
            toolkit=toolkit,
            llm=llm,
            budget=budget,
            tracer=tracer,
            max_turns=3,
            reserve_downstream=4,
        )

        if not ext_out.get("found", False):
            reason = ext_out.get("reason_if_missing") or "Requested invoice document or record was not found."
            res = CaseResult(
                case_id=case_id,
                status="abstained",
                final_answer={"reason": reason},
                citations=shared.citations,
            )
            tracer.log(agent="orchestrator", event="final", tool=None, args=res.model_dump(), status="ok")
            return res, tracer, _meta(shared, budget)

        shared.add_citations([ext_out.get("invoice_id"), ext_out.get("vendor_id")])

        # 3. Delegate to matcher_agent
        match_msg = AgentMessage(
            **{
                "from": "orchestrator",
                "to": "matcher_agent",
                "goal": "Find the PO, GRN, vendor status, duplicate status, and match invoice lines to PO and GRN.",
                "inputs": {
                    "invoice_id": ext_out.get("invoice_id"),
                    "invoice_no": ext_out.get("invoice_no"),
                    "fy": ext_out.get("fy"),
                    "vendor_id": ext_out.get("vendor_id"),
                    "vendor_name": ext_out.get("vendor_name"),
                    "po_id": ext_out.get("po_id"),
                    "lines": ext_out.get("lines", []),
                },
            }
        )
        match_out = await _run_sub_agent(
            agent_name="matcher_agent",
            system_prompt=MATCHER_PROMPT,
            handoff=match_msg,
            allowed_servers=["erp_db", "invoice_store"],
            shared=shared,
            toolkit=toolkit,
            llm=llm,
            budget=budget,
            tracer=tracer,
            max_turns=4,
            reserve_downstream=2,
        )
        shared.add_citations(
            [match_out.get("po_id"), match_out.get("vendor_id"), *(match_out.get("grn_ids") or [])]
        )

        # 4. Delegate to compliance_agent
        comp_msg = AgentMessage(
            **{
                "from": "orchestrator",
                "to": "compliance_agent",
                "goal": "Validate GSTIN, check line price/quantity tolerances, classify exceptions E01-E07, and calculate payable amount.",
                "inputs": {
                    "invoice_gstin": ext_out.get("gstin"),
                    "vendor_gstin": match_out.get("vendor_gstin"),
                    "vendor_state_code": match_out.get("vendor_state_code") or ext_out.get("vendor_state_code"),
                    "charged_tax_type": ext_out.get("charged_tax_type"),
                    "gst_rate_pct": ext_out.get("gst_rate_pct", 18),
                    "has_po": match_out.get("has_po", False),
                    "has_grn": match_out.get("has_grn", False),
                    "vendor_blocked": match_out.get("vendor_blocked", False),
                    "duplicate_invoice": match_out.get("duplicate_invoice", False),
                    "matched_lines": match_out.get("matched_lines", []),
                },
            }
        )
        comp_out = await _run_sub_agent(
            agent_name="compliance_agent",
            system_prompt=COMPLIANCE_PROMPT,
            handoff=comp_msg,
            allowed_servers=["ap_rules", "invoice_store"],
            shared=shared,
            toolkit=toolkit,
            llm=llm,
            budget=budget,
            tracer=tracer,
            max_turns=4,
            reserve_downstream=0,
        )

        # 5. Combine results (using final orchestrator LLM call if budget remains)
        if budget.remaining >= 1:
            t0 = time.perf_counter()
            final_resp = await llm.chat(
                messages=[
                    {"role": "system", "content": ORCHESTRATOR_FINAL_PROMPT},
                    {
                        "role": "user",
                        "content": json.dumps(
                            {"shared_notes": shared.notes, "citations": shared.citations},
                            ensure_ascii=False,
                        ),
                    },
                ],
                budget=budget,
                tools=None,
            )
            final_ms = (time.perf_counter() - t0) * 1000.0
            final_raw = extract_json_object(final_resp.choices[0].message.content or "{}")
        else:
            final_ms = 0.0
            final_raw = dict(comp_out)

        tax_type = final_raw.get("tax_type") or comp_out.get("tax_type") or "IGST"
        if tax_type not in {"CGST_SGST", "IGST"}:
            state = str(match_out.get("vendor_state_code") or ext_out.get("vendor_state_code") or "")
            tax_type = "CGST_SGST" if state == "27" else "IGST"

        match_status = final_raw.get("match_status") or comp_out.get("match_status") or "not_matched"
        if match_status not in {"matched", "partial", "not_matched"}:
            match_status = "not_matched"

        validated = FinalAnswer(
            match_status=match_status,
            exception_codes=sorted({str(c) for c in (final_raw.get("exception_codes") or comp_out.get("exception_codes") or [])}),
            payable_amount_inr=round(float(final_raw.get("payable_amount_inr", comp_out.get("payable_amount_inr", 0.0))), 2),
            tax_type=tax_type,
            gstin_valid=bool(final_raw.get("gstin_valid", comp_out.get("gstin_valid", False))),
            exception_note=_cap_words(
                str(final_raw.get("exception_note") or comp_out.get("exception_note") or "Processed."),
                100,
            ),
        )
        res = CaseResult(
            case_id=case_id,
            status="answered",
            final_answer=validated.model_dump(),
            citations=shared.citations,
        )
        tracer.log(agent="orchestrator", event="final", tool=None, args=res.model_dump(), status="ok", latency_ms=final_ms)
        return res, tracer, _meta(shared, budget)

    except (ToolExecutionError, BudgetExceededError, Exception) as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        tracer.log(agent="orchestrator", event="error", tool=None, args={"error": err_msg}, status="error")
        res = CaseResult(
            case_id=case_id,
            status="abstained",
            final_answer={"reason": f"Abstained due to processing failure: {err_msg}"},
            citations=shared.citations,
        )
        tracer.log(agent="orchestrator", event="final", tool=None, args=res.model_dump(), status="abstained")
        return res, tracer, _meta(shared, budget)


def _meta(shared: SharedCaseNotes, budget: CaseLLMBudget) -> dict[str, Any]:
    return {
        "sub_agents_called": shared.sub_agents_called,
        "tools_called": shared.tools_called,
        "llm_calls_used": budget.used,
    }
