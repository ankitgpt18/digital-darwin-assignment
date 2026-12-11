"""Pydantic schemas for Section A inter-agent messages, traces, and outputs."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class AgentMessage(BaseModel):
    """Structured JSON handoff passed between agents."""

    from_agent: str = Field(alias="from")
    to_agent: str = Field(alias="to")
    goal: str
    inputs: dict[str, Any] = Field(default_factory=dict)

    model_config = {"populate_by_name": True}

    def to_wire(self) -> dict[str, Any]:
        return {
            "from": self.from_agent,
            "to": self.to_agent,
            "goal": self.goal,
            "inputs": self.inputs,
        }


class FinalAnswer(BaseModel):
    """Exact required final_answer schema for answered cases."""

    match_status: Literal["matched", "partial", "not_matched"]
    exception_codes: list[str] = Field(default_factory=list)
    payable_amount_inr: float
    tax_type: Literal["CGST_SGST", "IGST"]
    gstin_valid: bool
    exception_note: str


class CaseResult(BaseModel):
    """Output row written to out/results.jsonl."""

    case_id: str
    status: Literal["answered", "abstained", "needs_clarification"]
    final_answer: dict[str, Any]
    citations: list[str] = Field(default_factory=list)
