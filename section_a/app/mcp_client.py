"""Async MCP stdio client manager with retry logic and trace logging."""

from __future__ import annotations

import json
import os
import sys
import time
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .trace import CaseTracer

SERVERS_DIR = Path(__file__).resolve().parent.parent / "servers"


class ToolExecutionError(RuntimeError):
    """Raised when an MCP tool fails even after retries."""


class MCPToolkit:
    """Connects to the 3 stdio MCP servers, exposes OpenAI tool schemas, and runs tools with retry."""

    SERVER_SCRIPTS = {
        "invoice_store": SERVERS_DIR / "invoice_store.py",
        "erp_db": SERVERS_DIR / "erp_db.py",
        "ap_rules": SERVERS_DIR / "ap_rules.py",
    }

    def __init__(self, data_db: str, docs_dir: str, tool_retries: int = 1) -> None:
        self.data_db = data_db
        self.docs_dir = docs_dir
        self.tool_retries = tool_retries
        self._exit_stack: AsyncExitStack | None = None
        self.sessions: dict[str, ClientSession] = {}
        self.tool_to_server: dict[str, str] = {}
        self.server_tools: dict[str, list[dict[str, Any]]] = {}

    async def __aenter__(self) -> "MCPToolkit":
        self._exit_stack = AsyncExitStack()
        await self._exit_stack.__aenter__()

        child_env = dict(os.environ)
        child_env["DATA_DB"] = str(self.data_db)
        child_env["DOCS_DIR"] = str(self.docs_dir)
        child_env["PYTHONUNBUFFERED"] = "1"

        for server_name, script_path in self.SERVER_SCRIPTS.items():
            params = StdioServerParameters(
                command=sys.executable,
                args=[str(script_path)],
                env=child_env,
            )
            read_stream, write_stream = await self._exit_stack.enter_async_context(stdio_client(params))
            session = await self._exit_stack.enter_async_context(ClientSession(read_stream, write_stream))
            await session.initialize()
            listed = await session.list_tools()

            self.sessions[server_name] = session
            openai_tools: list[dict[str, Any]] = []
            for tool in listed.tools:
                self.tool_to_server[tool.name] = server_name
                schema = tool.input_schema or {"type": "object", "properties": {}}
                openai_tools.append(
                    {
                        "type": "function",
                        "function": {
                            "name": tool.name,
                            "description": tool.description or f"{server_name}.{tool.name}",
                            "parameters": schema,
                        },
                    }
                )
            self.server_tools[server_name] = openai_tools
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._exit_stack is not None:
            await self._exit_stack.__aexit__(exc_type, exc, tb)

    def tools_for_servers(self, server_names: list[str]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for s in server_names:
            out.extend(self.server_tools.get(s, []))
        return out

    async def call_tool(
        self,
        *,
        agent: str,
        tool_name: str,
        arguments: dict[str, Any],
        tracer: CaseTracer,
    ) -> Any:
        """Invoke an MCP tool with retry-on-failure and trace recording."""
        server_name = self.tool_to_server.get(tool_name)
        if not server_name:
            tracer.log(
                agent=agent,
                event="error",
                tool=tool_name,
                args=arguments,
                status="error",
                latency_ms=0.0,
            )
            raise ToolExecutionError(f"Unknown MCP tool '{tool_name}'.")

        session = self.sessions[server_name]
        last_err: str | None = None

        for attempt in range(self.tool_retries + 1):
            tracer.log(
                agent=agent,
                event="tool_call",
                tool=tool_name,
                args=arguments,
                status="ok" if attempt == 0 else f"retry_{attempt}",
                latency_ms=0.0,
            )
            t0 = time.perf_counter()
            try:
                res = await session.call_tool(tool_name, arguments)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if getattr(res, "is_error", False):
                    err_text = " ".join(
                        getattr(c, "text", str(c)) for c in (res.content or [])
                    )
                    raise RuntimeError(err_text or "MCP tool returned is_error=True")

                raw_text = "\n".join(
                    getattr(c, "text", str(c)) for c in (res.content or [])
                ).strip()
                parsed: Any
                try:
                    parsed = json.loads(raw_text) if raw_text else {}
                except json.JSONDecodeError:
                    parsed = {"raw": raw_text}

                tracer.log(
                    agent=agent,
                    event="tool_result",
                    tool=tool_name,
                    args={"summary": _summarize_result(parsed)},
                    status="ok",
                    latency_ms=elapsed_ms,
                )
                return parsed
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                last_err = f"{type(exc).__name__}: {exc}"
                tracer.log(
                    agent=agent,
                    event="error",
                    tool=tool_name,
                    args={"attempt": attempt + 1, "error": last_err},
                    status="error",
                    latency_ms=elapsed_ms,
                )

        raise ToolExecutionError(f"Tool '{tool_name}' failed after {self.tool_retries + 1} attempts: {last_err}")


def _summarize_result(parsed: Any) -> Any:
    if isinstance(parsed, dict):
        out = {}
        for k, v in parsed.items():
            if k == "text" and isinstance(v, str) and len(v) > 120:
                out[k] = v[:120] + "..."
            elif isinstance(v, list) and len(v) > 5:
                out[k] = f"<{len(v)} items>"
            else:
                out[k] = v
        return out
    return str(parsed)[:200]
