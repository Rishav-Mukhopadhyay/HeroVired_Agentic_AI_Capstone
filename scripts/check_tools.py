"""Call every MCP tool once with the demo patient's data and time it.

Use it when a workflow step seems stuck: the tool that times out (or takes very long) is the cause.
Each call has a 60-second limit.

Run:  python scripts/check_tools.py
"""

import os
import time

from rich.console import Console
from rich.table import Table

from mediscribe import knowledge, knowledge_graph
from mediscribe.mcp_client import call_tool

console = Console()
MEDS = ["furosemide 20 mg oral once daily", "lisinopril 10 mg oral once daily", "sertraline 50 mg oral once daily"]
LABS = [{"test": "Potassium", "value": "5.6", "unit": "mmol/L"}, {"test": "eGFR", "value": "28", "unit": "mL/min"}]
CALLS = [
    ("ehr", "find_patient_by_encounter", {"encounter_id": "D2N001"}),
    ("terminology", "lookup_icd10_code", {"diagnosis": "acute cystitis"}),
    ("drugs", "check_drug_allergy", {"drug": "Bactrim DS", "allergies": ["sulfonamide antibiotics"]}),
    ("drugs", "check_drug_interactions", {"new_drug": "Bactrim DS", "current_medications": MEDS}),
    ("drugs", "check_drug_against_labs", {"drug": "Bactrim DS", "lab_results": LABS}),
    ("knowledge", "graph_drug_safety", {"drug": "Bactrim DS", "conditions": ["congestive heart failure"],
                                        "medications": MEDS}),
    ("knowledge", "search_guidelines", {"query": "cystitis first-line treatment", "k": 2}),
]

os.environ.setdefault("MEDISCRIBE_TRACE", "0")  # set it to 1 to see the servers' trace lines
table = Table(title="MCP tool check")
for col in ("Tool", "Status", "Seconds", "Result (start)"):
    table.add_column(col, overflow="fold")
for server, tool, args in CALLS:
    console.print(f"calling {server}.{tool} …")
    t0 = time.time()
    try:
        out = call_tool(server, tool, args)
        table.add_row(f"{server}.{tool}", "[green]OK[/green]", f"{time.time() - t0:.1f}", str(out)[:90])
    except Exception as exc:  # noqa: BLE001
        table.add_row(f"{server}.{tool}", "[red]FAIL[/red]", f"{time.time() - t0:.1f}", str(exc)[:90])
console.print(table)

console.print("\nGraph check in-process (how the workflow calls it):")
t0 = time.time()
try:
    knowledge_graph.driver().verify_connectivity()
    console.print(f"  Neo4j reachable in {time.time() - t0:.1f}s")
    out = knowledge_graph.drug_safety("Bactrim DS", ["congestive heart failure"], MEDS)
    console.print(f"  [green]OK[/green] {time.time() - t0:.1f}s: {len(out['findings'])} findings")
except Exception as exc:  # noqa: BLE001
    console.print(f"  [red]FAIL[/red] after {time.time() - t0:.1f}s: {type(exc).__name__}: {str(exc)[:150]}")
    console.print("  Is Neo4j running?  docker compose ps   /   docker compose logs neo4j --tail 30")

console.print("\nGuideline search in-process (how the workflow calls it):")
t0 = time.time()
try:
    hits = knowledge.retrieve_guidelines("cystitis first-line treatment", k=2)
    console.print(f"  [green]OK[/green] {time.time() - t0:.1f}s: {[h['id'] for h in hits]}")
except Exception as exc:  # noqa: BLE001
    console.print(f"  [red]FAIL[/red] after {time.time() - t0:.1f}s: {type(exc).__name__}: {str(exc)[:150]}")
