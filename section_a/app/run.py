"""CLI entry point for Section A: python -m app.run --input cases.jsonl --output out/."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from .agents import process_case
from .config import AppConfig
from .llm import LLMClient
from .mcp_client import MCPToolkit


async def run_batch(
    input_path: Path,
    output_dir: Path,
    config: AppConfig | None = None,
) -> list[dict[str, Any]]:
    cfg = config or AppConfig.from_env()
    output_dir.mkdir(parents=True, exist_ok=True)
    traces_dir = output_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "results.jsonl"
    meta_path = output_dir / "run_meta.jsonl"

    cases: list[dict[str, Any]] = []
    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                cases.append(json.loads(line))

    llm = LLMClient(
        base_url=cfg.llm_base_url,
        api_key=cfg.llm_api_key,
        model=cfg.llm_model,
        timeout_s=cfg.llm_timeout_s,
    )

    all_results: list[dict[str, Any]] = []
    all_meta: list[dict[str, Any]] = []

    async with MCPToolkit(data_db=cfg.data_db, docs_dir=cfg.docs_dir, tool_retries=cfg.tool_retries) as toolkit:
        for row in cases:
            case_id = str(row["case_id"])
            inp = row.get("input", {})
            text = inp.get("text", "") if isinstance(inp, dict) else str(inp)
            result, tracer, meta = await process_case(
                case_id=case_id,
                request_text=text,
                toolkit=toolkit,
                llm=llm,
                config=cfg,
            )
            tracer.write(traces_dir)
            all_results.append(result.model_dump())
            all_meta.append({"case_id": case_id, **meta})

    with results_path.open("w", encoding="utf-8") as f:
        for item in all_results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    with meta_path.open("w", encoding="utf-8") as f:
        for item in all_meta:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    return all_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Vridhi Components AP multi-agent MCP pipeline.")
    parser.add_argument("--input", required=True, type=Path, help="Input JSONL file of cases.")
    parser.add_argument("--output", required=True, type=Path, help="Output directory (writes results.jsonl and traces/).")
    args = parser.parse_args()

    results = asyncio.run(run_batch(args.input, args.output))
    print(f"Processed {len(results)} case(s) -> {args.output / 'results.jsonl'}")


if __name__ == "__main__":
    main()
