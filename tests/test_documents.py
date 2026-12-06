"""Document understanding (lab PDFs) and document writing, without calling an LLM."""

from pathlib import Path

import pytest

from mediscribe import documents
from mediscribe.document_writer import fk_grade
from mediscribe.documents import LabReport, LabRow, computed_flag, parse_range, patient_matches
from mediscribe.tools.labs import check_drug_against_labs

DEMO = Path(__file__).resolve().parents[1] / "demo" / "documents"
MARTHA = {"name": "Martha Collins", "birthDate": "1976-11-01"}


@pytest.mark.parametrize("text,expected", [("3.5 - 5.1", (3.5, 5.1)), ("> 60", (60.0, None)),
                                           ("< 5", (None, 5.0)), ("Negative", (None, None))])
def test_parse_reference_ranges(text, expected):
    assert parse_range(text) == expected


def test_flags_are_recomputed_from_values():
    assert computed_flag("5.6", "3.5 - 5.1") == "high"
    assert computed_flag("28", "> 60") == "low"
    assert computed_flag("Positive", "Negative") == "abnormal"
    assert computed_flag("4.0", "3.5 - 5.1") == "normal"


def test_flag_mismatch_is_reported():
    rows = documents.validate(LabReport(patient_name="x", results=[
        LabRow(test="Potassium", value="5.6", reference_range="3.5 - 5.1", flag_on_report="")]))
    assert rows[0]["flag"] == "high" and rows[0]["flag_mismatch"] is True


def test_wrong_patient_guardrail():
    assert patient_matches(LabReport(patient_name="COLLINS, Martha", date_of_birth="1976-11-01", results=[]), MARTHA)[0]
    assert not patient_matches(LabReport(patient_name="PEREZ, Andrew", results=[]), MARTHA)[0]
    assert not patient_matches(LabReport(patient_name="Martha Collins", date_of_birth="1980-01-01", results=[]), MARTHA)[0]


def test_reads_demo_pdf_text_layer(monkeypatch):
    seen = {}

    def fake_llm(prompt, schema, system=None, attachments=None, **_):
        seen["prompt"] = prompt
        return LabReport(patient_name="COLLINS, Martha", date_of_birth="1976-11-01", results=[
            LabRow(test="Potassium", value="5.6", unit="mmol/L", reference_range="3.5 - 5.1", flag_on_report="H")])

    monkeypatch.setattr(documents, "generate_structured", fake_llm)
    doc = documents.read_lab_report(DEMO / "D2N001_lab_report.pdf", MARTHA)
    assert doc["mode"] == "text" and "Potassium" in seen["prompt"]  # text came from the PDF itself
    assert doc["patient_match"] and doc["abnormal"][0]["test"] == "Potassium"


def test_lab_rules():
    labs = [{"test": "Potassium", "value": "5.6", "unit": "mmol/L"}, {"test": "eGFR", "value": "28", "unit": ""}]
    assert check_drug_against_labs("Bactrim DS", labs)["findings"]
    assert check_drug_against_labs("nitrofurantoin", labs)["findings"]
    assert check_drug_against_labs("ibuprofen", labs)["findings"]
    assert not check_drug_against_labs("fosfomycin", labs)["findings"]


def test_readability_score_separates_plain_from_jargon():
    assert fk_grade("Take one pill two times a day. Drink lots of water.") < 6
    assert fk_grade("Pharmacokinetic considerations necessitate individualized dosage adjustments.") > 12
