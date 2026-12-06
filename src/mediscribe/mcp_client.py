"""Tool discovery: connect to every MCP server and turn its tools into LangChain tools.

Agents never import tool functions directly. They receive whatever the servers advertise at
runtime (name, description, input schema, annotations). Adding a tool to a server makes it
available to every agent with no agent code change; removing a server removes its tools.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from typing import Any

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient

# server name -> python module that runs it over stdio
MCP_SERVERS = {
    "ehr": "mediscribe.mcp_servers.ehr_server",
    "terminology": "mediscribe.mcp_servers.terminology_server",
    "drugs": "mediscribe.mcp_servers.drug_server",
    "knowledge": "mediscribe.mcp_servers.knowledge_server",
}


def mcp_client(servers: list[str] | None = None) -> MultiServerMCPClient:
    return MultiServerMCPClient({
        name: {"transport": "stdio", "command": sys.executable, "args": ["-m", module],
               "env": dict(os.environ)}
        for name, module in MCP_SERVERS.items() if servers is None or name in servers
    })


def is_read_only(tool: BaseTool) -> bool:
    """MCP annotations travel with the tool (the adapter copies them into tool.metadata).
    Write tools are reserved for the physician-approved EHR step."""
    return bool((tool.metadata or {}).get("readOnlyHint"))


async def discover_tools(servers: list[str] | None = None, read_only: bool = False) -> dict[str, list[BaseTool]]:
    """Returns {server_name: [tools]} discovered at runtime."""
    client = mcp_client(servers)
    found: dict[str, list[BaseTool]] = {}
    for name in (servers or MCP_SERVERS):
        tools = await client.get_tools(server_name=name)
        found[name] = [t for t in tools if is_read_only(t)] if read_only else tools
    return found


# ---------- Calling a tool from workflow code (no LLM involved) ----------

class ToolCallError(RuntimeError):
    pass


TOOL_TIMEOUT_S = 60


def _trace(message: str) -> None:
    """Tool-call tracing (MEDISCRIBE_TRACE=1): which tool ran, how long it took, did it fail."""
    if os.environ.get("MEDISCRIBE_TRACE") == "1":
        print(f"    [tool] {message}", file=sys.stderr, flush=True)


async def acall_tool(server: str, tool: str, args: dict[str, Any]) -> Any:
    """Call one MCP tool and return its result as plain Python data.
    A call that takes longer than TOOL_TIMEOUT_S raises ToolCallError instead of hanging."""
    start = time.time()
    _trace(f"{server}.{tool} started")
    try:
        result = await asyncio.wait_for(_session_call(server, tool, args), timeout=TOOL_TIMEOUT_S)
    except (TimeoutError, asyncio.TimeoutError):
        _trace(f"{server}.{tool} TIMED OUT after {TOOL_TIMEOUT_S}s")
        raise ToolCallError(f"{server}.{tool} timed out after {TOOL_TIMEOUT_S}s") from None
    except ToolCallError:
        raise
    except BaseException as exc:  # noqa: BLE001 - e.g. ExceptionGroup(BrokenResourceError) when a stuck
        # stdio session is torn down; callers must always get one clean, catchable error
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        elapsed = time.time() - start
        _trace(f"{server}.{tool} FAILED after {elapsed:.1f}s: {type(exc).__name__}")
        kind = "timed out" if elapsed >= TOOL_TIMEOUT_S - 1 else f"failed ({type(exc).__name__})"
        raise ToolCallError(f"{server}.{tool} {kind}") from None
    _trace(f"{server}.{tool} finished in {time.time() - start:.1f}s")
    return result


async def _session_call(server: str, tool: str, args: dict[str, Any]) -> Any:
    async with mcp_client([server]).session(server) as session:
        result = await session.call_tool(tool, args)
    if result.isError:
        raise ToolCallError(f"{server}.{tool} failed: {result.content}")
    data = result.structuredContent
    if data is not None:
        # FastMCP wraps non-dict return values as {"result": value}
        return data["result"] if set(data) == {"result"} else data
    texts = [c.text for c in result.content if getattr(c, "type", "") == "text"]
    parsed = [json.loads(t) for t in texts]
    return parsed[0] if len(parsed) == 1 else parsed


def call_tool(server: str, tool: str, args: dict[str, Any]) -> Any:
    """Synchronous wrapper used by the LangGraph workflow nodes.

    The workflow runs synchronously (the Postgres checkpointer's async driver cannot share
    Windows' event loop with MCP's subprocess transport), so each tool call gets its own loop.
    """
    return asyncio.run(acall_tool(server, tool, args))
