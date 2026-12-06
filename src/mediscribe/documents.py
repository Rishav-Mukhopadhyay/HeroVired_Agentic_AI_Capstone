"""Document understanding: lab report PDF -> validated structured results.

1. Get the text: pypdf extracts the PDF's text layer. A scanned PDF has none; then the PDF
   itself is sent to Gemini, which reads it visually (multimodal).
2. Structure it: the LLM fills a LabReport schema (patient identity + one row per test).
3. Verify it with code, not the LLM:
   - wrong-patient guardrail: the name (and date of birth) on the report must match the
     patient being treated, otherwise the document is rejected;
   - each high/low flag is recomputed from the value and the reference range, and any
     disagreement with the LLM's reading is reported.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from mediscribe.llm import generate_structured, last_model_used

ReadMode = Literal["auto", "text", "vision"]


# ---------------------------------------------------------------- LLM-facing schema

class LabRow(BaseModel):
    test: str = Field(description="Test name as printed, e.g. 'Potassium'")
    value: str = Field(description="Result exactly as printed, e.g. '5.6' or 'Positive'")
    unit: str = Field(default="", description="Unit as printed, e.g. 'mmol/L'")
    reference_range: str = Field(default="", description="Reference range as printed, e.g. '3.5 - 5.1' or '> 60'")
    flag_on_report: str = Field(default="", description="Flag printed on the report (H, L, A...), empty if none")


class LabReport(BaseModel):
    patient_name: str
    date_of_birth: str = Field(default="", description="As printed, ISO format if possible")
    collected_at: str = Field(default="")
    laboratory: str = Field(default="")
    results: list[LabRow]


EXTRACT_PROMPT = """You read laboratory reports. Transcribe every test result into the schema exactly
as printed: test name, value, unit, reference range and the printed flag. Do not interpret,
convert units, or add tests that are not on the report. If a field is not printed, leave it empty."""


# ---------------------------------------------------------------- deterministic checks

def parse_range(text: str) -> tuple[float | None, float | None]:
    """'3.5 - 5.1' -> (3.5, 5.1); '> 60' -> (60, None); '< 5' -> (None, 5); text -> (None, None)."""
    t = text.replace("–", "-").strip()
    if m := re.match(r"^([\d.]+)\s*-\s*([\d.]+)$", t):
        return float(m.group(1)), float(m.group(2))
    if m := re.match(r"^(>=?|≥)\s*([\d.]+)$", t):
        return float(m.group(2)), None
    if m := re.match(r"^(<=?|≤)\s*([\d.]+)$", t):
        return None, float(m.group(2))
    return None, None


def computed_flag(value: str, reference_range: str) -> str:
    """'high' / 'low' / 'normal' for numbers; 'abnormal' / 'normal' for text like Positive vs Negative."""
    low, high = parse_range(reference_range)
    try:
        number = float(value.replace(",", "").strip())
    except ValueError:
        if reference_range and value.strip().lower() != reference_range.strip().lower():
            return "abnormal"
        return "normal" if reference_range else "unknown"
    if low is not None and number < low:
        return "low"
    if high is not None and number > high:
        return "high"
    return "normal" if (low is not None or high is not None) else "unknown"


PRINTED_FLAGS = {"h": "high", "hh": "high", "l": "low", "ll": "low", "a": "abnormal", "": "normal"}


def _name_tokens(name: str) -> set[str]:
    return {t for t in re.findall(r"[a-z]+", name.lower()) if len(t) > 1}


def patient_matches(report: LabReport, patient: dict) -> tuple[bool, str]:
    """Wrong-patient guardrail: every name token on the report must belong to the patient's name,
    and a printed date of birth must equal the record's."""
    on_report, on_record = _name_tokens(report.patient_name), _name_tokens(patient.get("name", ""))
    if not on_report or not on_report <= on_record:
        return False, f"name on report '{report.patient_name}' does not match patient '{patient.get('name')}'"
    if report.date_of_birth and patient.get("birthDate") and report.date_of_birth[:10] != patient["birthDate"][:10]:
        return False, f"date of birth {report.date_of_birth} does not match record {patient['birthDate']}"
    return True, "name and date of birth match"


def validate(report: LabReport) -> list[dict]:
    rows = []
    for r in report.results:
        flag = computed_flag(r.value, r.reference_range)
        printed = PRINTED_FLAGS.get(r.flag_on_report.strip().lower(), r.flag_on_report.strip().lower())
        rows.append({**r.model_dump(), "flag": flag,
                     "flag_mismatch": flag not in ("unknown",) and printed != flag})
    return rows


# ---------------------------------------------------------------- reading

def pdf_text(path: Path) -> str:
    from pypdf import PdfReader

    return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages).strip()


def read_lab_report(path: str | Path, patient: dict | None = None, mode: ReadMode = "auto") -> dict:
    path = Path(path)
    text = pdf_text(path) if mode != "vision" and path.suffix.lower() == ".pdf" else \
        (path.read_text(encoding="utf-8") if path.suffix.lower() in (".txt", ".md") else "")
    if mode == "vision" or len(text) < 50:  # scanned PDF or image: let the model look at the page
        used = "vision"
        report = generate_structured("Transcribe this laboratory report.", LabReport, system=EXTRACT_PROMPT,
                                     attachments=[(path.read_bytes(), "application/pdf")])
    else:
        used = "text"
        report = generate_structured(f"### LAB REPORT TEXT\n{text}", LabReport, system=EXTRACT_PROMPT)

    match, reason = patient_matches(report, patient) if patient else (True, "no patient to compare")
    results = validate(report)
    return {
        "file": path.name, "mode": used, "model": last_model_used(),
        "patient_name_on_report": report.patient_name, "collected_at": report.collected_at,
        "laboratory": report.laboratory, "patient_match": match, "match_reason": reason,
        "results": results,
        "abnormal": [r for r in results if r["flag"] in ("high", "low", "abnormal")],
        "flag_mismatches": [r["test"] for r in results if r["flag_mismatch"]],
    }
