"""Build the medical knowledge graph in Neo4j (GraphRAG).

1. The LLM extracts entities and relations from each guideline (cached in knowledge/graph/extracted/;
   about 14 calls the first time, none afterwards; --refresh re-extracts).
2. Everything is loaded into Neo4j, plus the curated drug-class table.
3. A demo patient is added and multi-hop safety queries are run.

Run:   python scripts/build_knowledge_graph.py
View:  http://localhost:7474  (neo4j / mediscribe123), queries printed at the end
"""

import argparse
import time

from rich.console import Console
from rich.table import Table

from mediscribe import fhir_client as fhir
from mediscribe import knowledge_graph as kg

console = Console()
ap = argparse.ArgumentParser()
ap.add_argument("--refresh", action="store_true", help="re-run LLM extraction even if cached")
ap.add_argument("--patient-encounter", default="D2N001")
args = ap.parse_args()

extracted = {}
for path in kg.guideline_files():
    cached = (kg.EXTRACT_DIR / f"{path.stem}.json").exists() and not args.refresh
    graph = kg.extract_guideline(path, refresh=args.refresh)
    extracted[path.stem] = graph
    console.print(f"{'cached ' if cached else 'LLM    '} {path.name:28s} {len(graph.entities):3d} entities "
                  f"{len(graph.relations):3d} relations")
    if not cached:
        time.sleep(2)  # be gentle with free-tier rate limits
kg.save_extraction_summary(extracted)

stats = kg.load_graph(extracted)
console.print(f"\nNeo4j: {stats['nodes']} nodes, {stats['relationships']} relationships\n")

found = fhir.find_patient_by_encounter(args.patient_encounter)
if found:
    patient = fhir.patient_summary(found["id"])
    kg.load_patient(patient)
    console.print(f"Patient {patient['name']} added: conditions {patient['conditions']}, "
                  f"medications {patient['medications']}, allergies {patient['allergies']}\n")
    for drug in ("Bactrim DS", "ibuprofen", "nitrofurantoin"):
        result = kg.drug_safety(drug, patient["conditions"], patient["medications"])
        table = Table(title=f"Graph safety check: {drug} for {patient['name']}")
        for col in ("Finding", "Patient", "Path", "Detail", "Source"):
            table.add_column(col, overflow="fold")
        for f in result["findings"]:
            table.add_row(f["kind"], f["patient_fact"], f["path"], f["detail"], f["source"])
        console.print(table if result["findings"] else
                      f"[dim]{drug}: {'no graph findings' if result['in_graph'] else 'not in graph'}[/dim]\n")

    console.print("\n[bold]Explore in the Neo4j browser (http://localhost:7474):[/bold]")
    console.print(f"  MATCH p=(:Patient {{id:'{found['id']}'}})-[*1..4]-(:Entity {{name:'sulfamethoxazole and trimethoprim'}}) "
                  "RETURN p LIMIT 25")
    console.print(f"  MATCH p=(:Entity {{name:'ibuprofen'}})-[*1..2]->(:Condition)<-[:HAS_CONDITION]-(:Patient {{id:'{found['id']}'}}) RETURN p")
    console.print("  MATCH p=(c:Condition {name:'acute uncomplicated cystitis'})-[r]-(x) RETURN p")
