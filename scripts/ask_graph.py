"""GraphRAG question answering: answer from knowledge-graph facts (with their sources).

Finds graph entities mentioned in the question, pulls every fact touching them, adds the patient's
record if --encounter is given, and asks the LLM to answer citing the numbered facts.

Run:  python scripts/ask_graph.py "Is ibuprofen safe for this patient?" --encounter D2N001
      python scripts/ask_graph.py "What treats acute uncomplicated cystitis and what are its red flags?"
"""

import argparse
import re

from pydantic import BaseModel, Field
from rich.console import Console
from rich.panel import Panel

from mediscribe import fhir_client as fhir
from mediscribe import knowledge_graph as kg
from mediscribe.llm import generate_structured, last_model_used

SYSTEM = """Answer using ONLY the numbered knowledge-graph facts and the patient record given.
Reason across facts when needed (for example drug -> class -> interaction). Cite the fact numbers
you used, e.g. [F3]. If the facts do not answer the question, say so."""


class GraphAnswer(BaseModel):
    answer: str
    facts_used: list[int] = Field(description="Numbers of the facts cited")


console = Console()
ap = argparse.ArgumentParser()
ap.add_argument("question")
ap.add_argument("--encounter", help="include this patient's record, e.g. D2N001")
args = ap.parse_args()

names = kg.entity_names()
q = args.question.lower()
mentioned = {n for n in names if len(n) > 3 and re.search(rf"\b{re.escape(n)}\b", q)}
patient_text = ""
if args.encounter and (found := fhir.find_patient_by_encounter(args.encounter)):
    p = fhir.patient_summary(found["id"])
    patient_text = (f"{p['name']}: conditions {p['conditions']}; medications {p['medications']}; "
                    f"allergies {p['allergies']}")
    mentioned |= {kg.canonical(m, "Drug") for m in p["medications"]} & set(names)
    mentioned |= {n for n in names for c in p["conditions"] if kg.condition_matches(n, c)}

expanded = kg.expand_structural(sorted(mentioned))  # drug -> its class, combination -> ingredients
facts = kg.facts_about(expanded, limit=80)
lines = []
for i, f in enumerate(facts, 1):
    a, b = (f["a"], f["b"]) if f["outgoing"] else (f["b"], f["a"])
    lines.append(f"[F{i}] {a} {f['rel']} {b}{' (' + f['detail'] + ')' if f['detail'] else ''} - source: {f['source']}")

console.print(f"[bold]Q:[/bold] {args.question}\n[dim]Entities: {', '.join(sorted(mentioned)) or 'none'}; "
              f"expanded to classes/ingredients: {', '.join(sorted(set(expanded) - mentioned)) or 'none'}; "
              f"{len(facts)} facts retrieved[/dim]\n")
result = generate_structured(f"### PATIENT\n{patient_text or '(none)'}\n\n### FACTS\n" + "\n".join(lines) +
                             f"\n\n### QUESTION\n{args.question}", GraphAnswer, system=SYSTEM)
console.print(Panel(result.answer, title=f"GraphRAG answer ({last_model_used()})"))
for n in result.facts_used:
    if 1 <= n <= len(lines):
        console.print(f"[dim]{lines[n - 1]}[/dim]")
