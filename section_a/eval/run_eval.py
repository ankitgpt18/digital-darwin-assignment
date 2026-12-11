"""Evaluation runner for Section A (20 test cases -> eval/results.json)."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

SECTION_A_DIR = Path(__file__).resolve().parent.parent
if str(SECTION_A_DIR) not in sys.path:
    sys.path.insert(0, str(SECTION_A_DIR))

from app.run import run_batch


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluate(cases_path: Path, expected_path: Path, output_dir: Path, results_json_path: Path) -> dict[str, Any]:
    asyncio.run(run_batch(cases_path, output_dir))

    preds = {r["case_id"]: r for r in _load_jsonl(output_dir / "results.jsonl")}
    metas = {r["case_id"]: r for r in _load_jsonl(output_dir / "run_meta.jsonl")}
    expecteds = _load_jsonl(expected_path)

    total = len(expecteds)
    answer_correct = 0
    abstain_expected = 0
    abstain_correct = 0
    clarify_expected = 0
    clarify_correct = 0
    sub_agent_scores: list[float] = []
    tool_choice_scores: list[float] = []
    citation_scores: list[float] = []
    per_case: list[dict[str, Any]] = []

    for exp in expecteds:
        cid = exp["case_id"]
        pred = preds.get(cid, {})
        meta = metas.get(cid, {})
        pred_status = pred.get("status")
        exp_status = exp["expected_status"]

        # 1. Answer accuracy & Abstention accuracy
        is_correct = False
        if exp_status == "abstained":
            abstain_expected += 1
            if pred_status == "abstained":
                abstain_correct += 1
                is_correct = True
        elif exp_status == "needs_clarification":
            clarify_expected += 1
            if pred_status == "needs_clarification":
                clarify_correct += 1
                is_correct = True
        else:
            if pred_status == "answered":
                fa = pred.get("final_answer") or {}
                ea = exp["expected_answer"]
                codes_match = sorted(fa.get("exception_codes", [])) == sorted(ea["exception_codes"])
                payable_match = abs(float(fa.get("payable_amount_inr", -1.0)) - float(ea["payable_amount_inr"])) <= 0.05
                status_match = fa.get("match_status") == ea["match_status"]
                tax_match = fa.get("tax_type") == ea["tax_type"]
                gstin_match = bool(fa.get("gstin_valid")) == bool(ea["gstin_valid"])
                words_ok = len(str(fa.get("exception_note", "")).split()) <= 100
                is_correct = codes_match and payable_match and status_match and tax_match and gstin_match and words_ok

        if is_correct:
            answer_correct += 1

        # 2. Sub-agent accuracy (expected sub-agents called)
        exp_sa = set(exp.get("expected_sub_agents", []))
        got_sa = set(meta.get("sub_agents_called", []))
        if not exp_sa:
            sa_score = 1.0 if not got_sa else 0.0
        else:
            sa_score = len(exp_sa & got_sa) / len(exp_sa)
        sub_agent_scores.append(sa_score)

        # 3. Tool-choice accuracy
        exp_tools = set(exp.get("expected_tools", []))
        got_tools = set(meta.get("tools_called", []))
        if not exp_tools:
            tc_score = 1.0 if not got_tools else 0.0
        else:
            tc_score = len(exp_tools & got_tools) / len(exp_tools)
        tool_choice_scores.append(tc_score)

        # 4. Citation accuracy (expected IDs present in citations)
        exp_cites = set(exp.get("expected_citations", []))
        got_cites = set(pred.get("citations", []))
        if not exp_cites:
            cit_score = 1.0 if not got_cites else 0.5
        else:
            cit_score = len(exp_cites & got_cites) / len(exp_cites)
        citation_scores.append(cit_score)

        per_case.append(
            {
                "case_id": cid,
                "expected_status": exp_status,
                "predicted_status": pred_status,
                "answer_correct": is_correct,
                "sub_agent_accuracy": round(sa_score, 4),
                "tool_choice_accuracy": round(tc_score, 4),
                "citation_accuracy": round(cit_score, 4),
                "llm_calls_used": meta.get("llm_calls_used", 0),
                "expected_answer": exp.get("expected_answer"),
                "predicted_answer": pred.get("final_answer"),
            }
        )

    summary = {
        "total_cases": total,
        "answer_accuracy": round(answer_correct / total, 4) if total else 0.0,
        "correct_abstained_answers": f"{abstain_correct}/{abstain_expected}",
        "abstained_accuracy": round(abstain_correct / abstain_expected, 4) if abstain_expected else 1.0,
        "correct_clarification_answers": f"{clarify_correct}/{clarify_expected}",
        "sub_agent_accuracy": round(sum(sub_agent_scores) / total, 4) if total else 0.0,
        "tool_choice_accuracy": round(sum(tool_choice_scores) / total, 4) if total else 0.0,
        "citation_accuracy": round(sum(citation_scores) / total, 4) if total else 0.0,
        "per_case": per_case,
    }

    results_json_path.parent.mkdir(parents=True, exist_ok=True)
    results_json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    summary = evaluate(
        cases_path=SECTION_A_DIR / "data" / "cases_eval.jsonl",
        expected_path=SECTION_A_DIR / "data" / "eval_expected.jsonl",
        output_dir=SECTION_A_DIR / "out",
        results_json_path=SECTION_A_DIR / "eval" / "results.json",
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "per_case"}, indent=2))
