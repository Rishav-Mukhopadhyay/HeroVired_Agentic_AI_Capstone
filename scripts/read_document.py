"""Document understanding on its own: read a lab report PDF into validated, structured results.

Run:  python scripts/read_document.py demo/documents/D2N001_lab_report.pdf --encounter D2N001
      python scripts/read_document.py demo/documents/wrong_patient_report.pdf --encounter D2N001
      python scripts/read_document.py demo/documents/D2N001_lab_report.pdf --vision    (send the PDF image)
"""

import argparse

from rich.console import Console
from rich.table import Table

from mediscribe import fhir_client as fhir
from mediscribe.documents import read_lab_report

console = Console()
ap = argparse.ArgumentParser()
ap.add_argument("path")
ap.add_argument("--encounter", help="check the report belongs to this encounter's patient")
ap.add_argument("--vision", action="store_true", help="read the PDF visually instead of its text layer")
args = ap.parse_args()

patient = None
if args.encounter and (found := fhir.find_patient_by_encounter(args.encounter)):
    patient = fhir.patient_summary(found["id"])

doc = read_lab_report(args.path, patient, mode="vision" if args.vision else "auto")
console.print(f"[bold]{doc['file']}[/bold] read via {doc['mode']} ({doc['model']}); lab: {doc['laboratory']}; "
              f"collected {doc['collected_at']}")
style = "green" if doc["patient_match"] else "bold red"
console.print(f"[{style}]Patient check: {'MATCH' if doc['patient_match'] else 'REJECTED'} - {doc['match_reason']}[/{style}]\n")
table = Table(title="Extracted results (flags recomputed from value and range)")
for col in ("Test", "Value", "Unit", "Reference", "Printed flag", "Computed flag"):
    table.add_column(col, overflow="fold")
for r in doc["results"]:
    table.add_row(r["test"], r["value"], r["unit"], r["reference_range"], r["flag_on_report"] or "-",
                  ("[red]" if r["flag"] != "normal" else "") + r["flag"] + (" !" if r["flag_mismatch"] else ""))
console.print(table)
if doc["flag_mismatches"]:
    console.print(f"[yellow]Printed flag differs from the computed one for: {', '.join(doc['flag_mismatches'])}[/yellow]")
