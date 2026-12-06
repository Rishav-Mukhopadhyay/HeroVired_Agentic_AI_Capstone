"""MCP server: clinical knowledge (guideline RAG in ChromaDB + knowledge graph in Neo4j).

Run standalone (stdio):  python -m mediscribe.mcp_servers.knowledge_server
"""

import contextlib
import faulthandler
import functools
import os
import sys
import time

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from mediscribe import knowledge, knowledge_graph

TRACE = os.environ.get("MEDISCRIBE_TRACE") == "1"


def _log(message: str) -> None:
    if TRACE:
        print(f"    [knowledge-server] {message}", file=sys.stderr, flush=True)


def guarded(fn):
    """stdout is the MCP message channel: a single stray print from a library corrupts it and the
    client waits forever. Send anything printed during a tool call to stderr instead. In trace mode,
    also log timings and dump every thread's stack if a call is still running after 20 s."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        _log(f"{fn.__name__} started")
        start = time.perf_counter()
        if TRACE:
            faulthandler.dump_traceback_later(20, exit=False, file=sys.stderr)
        try:
            with contextlib.redirect_stdout(sys.stderr):
                return fn(*args, **kwargs)
        finally:
            if TRACE:
                faulthandler.cancel_dump_traceback_later()
            _log(f"{fn.__name__} finished in {time.perf_counter() - start:.1f}s")
    return wrapper

mcp = FastMCP("knowledge", instructions="Clinical guideline excerpts (vector search) and a medical "
                                         "knowledge graph (multi-hop drug/condition facts), with sources.")
READ = ToolAnnotations(readOnlyHint=True, openWorldHint=False)


@mcp.tool(annotations=READ)
@guarded
def search_guidelines(query: str, k: int = 4) -> list[dict]:
    """Find the clinical guideline excerpts most relevant to a question or clinical situation.
    Returns [{id, title, section, source, text}]. Cite excerpts by their id."""
    return [{key: h[key] for key in ("id", "title", "section", "source", "text")}
            for h in knowledge.retrieve_guidelines(query, k=k)]


@mcp.tool(annotations=READ)
@guarded
def graph_drug_safety(drug: str, conditions: list[str], medications: list[str]) -> dict:
    """Knowledge-graph check of a drug against a patient's conditions and current medications.
    Finds multi-hop facts (drug -> ingredient/class -> contraindication or interaction) with the
    guideline each fact came from. Findings are cautions for the physician, not hard blocks."""
    return knowledge_graph.drug_safety(drug, conditions, medications)


@mcp.tool(annotations=READ)
@guarded
def graph_condition_overview(condition: str) -> dict:
    """Treatments (first-line and alternatives), red-flag symptoms and diagnostic tests linked to
    a condition in the knowledge graph, with sources."""
    return knowledge_graph.condition_overview(condition)


if __name__ == "__main__":
    _log("ready")
    mcp.run()
