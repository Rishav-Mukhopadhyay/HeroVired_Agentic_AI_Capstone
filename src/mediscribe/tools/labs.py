"""Deterministic lab-value rules for prescriptions.

Each rule restates guidance from knowledge/guidelines/ as code: when a lab value crosses a
threshold, certain drugs (or drug classes) need caution. Being code, they are predictable,
testable and auditable, unlike an LLM judgement.
"""

from __future__ import annotations

import re

from mediscribe.tools.drugs import ALLERGY_CLASSES, CLASS_TERMS, components

# (lab name patterns, comparison, threshold, drugs or classes affected, message, guideline)
LAB_RULES = [
    (("potassium",), ">", 5.0, {"trimethoprim", "ace inhibitor", "angiotensin receptor blocker",
                               "spironolactone", "potassium-sparing diuretic"},
     "Potassium {value} {unit} is already high; {drug} can raise potassium further (hyperkalemia).",
     "hypertension.md#safety"),
    (("egfr", "creatinine clearance", "crcl"), "<", 30.0, {"nitrofurantoin"},
     "Kidney function {value} {unit}: avoid nitrofurantoin below 30 mL/min (less effective, more toxic).",
     "uti_cystitis.md#first-line-treatment"),
    (("egfr",), "<", 30.0, {"metformin"},
     "eGFR {value} {unit}: metformin is contraindicated below 30.", "type2_diabetes.md#safety"),
    (("egfr",), "<", 30.0, {"nsaid"},
     "eGFR {value} {unit}: avoid NSAIDs in severe kidney impairment.", "osteoarthritis_pain.md#safety-of-analgesics"),
]


def drug_terms(drug: str) -> set[str]:
    """Ingredients of the drug plus the classes they belong to (lowercase)."""
    terms = set()
    for comp in components(drug):
        terms.add(comp)
        terms |= {cls for cls, members in ALLERGY_CLASSES.items() if comp in members}
        terms |= {t.lower() for t in CLASS_TERMS.get(comp, [])}
    return terms


def _number(value: str) -> float | None:
    m = re.search(r"-?\d+(\.\d+)?", value or "")
    return float(m.group()) if m else None


def check_drug_against_labs(drug: str, lab_results: list[dict]) -> dict:
    terms = drug_terms(drug)
    findings = []
    for patterns, op, threshold, affected, message, source in LAB_RULES:
        hit_terms = terms & affected
        if not hit_terms:
            continue
        for lab in lab_results:
            if not any(p in lab.get("test", "").lower() for p in patterns):
                continue
            value = _number(lab.get("value", ""))
            if value is None or not (value > threshold if op == ">" else value < threshold):
                continue
            findings.append({"lab": lab["test"], "value": lab["value"], "unit": lab.get("unit", ""),
                             "message": message.format(value=lab["value"], unit=lab.get("unit", ""), drug=drug),
                             "matched": sorted(hit_terms), "source": source})
            break
    return {"drug": drug, "findings": findings}
