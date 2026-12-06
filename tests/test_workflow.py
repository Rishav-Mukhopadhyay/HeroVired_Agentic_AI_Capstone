"""Workflow tests with a fake LLM and fake MCP tools: no network, no API quota.

They check the orchestration itself: routing, parallel agents, the human-in-the-loop pause,
resuming from a checkpoint, and the blocked-prescription guardrail.
"""

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from mediscribe import workflow
from mediscribe.document_writer import MedicineInstruction, PatientSummary
from mediscribe.tools.labs import check_drug_against_labs
from mediscribe.schemas import (AlternativeOption, AlternativeSuggestions, DiagnosisDraft,
                                DiagnosisSuggestions, PrescriptionDrafts, PrescriptionItem,
                                ProblemAssessment, SOAPNote, WorkflowPlan)
from mediscribe.tools.drugs import check_allergy

GUIDELINE_HITS = [{"id": "uti_cystitis#first-line-treatment", "text": "Nitrofurantoin 100 mg twice daily 5 days...",
                   "title": "Acute uncomplicated cystitis", "section": "First-line treatment",
                   "source": "IDSA 2010", "file": "uti_cystitis.md", "distance": 0.3}]
PATIENT = {"id": "1000", "name": "Martha Collins", "gender": "female", "birthDate": "1976-11-01",
           "conditions": ["hypertension"], "medications": ["lisinopril 10 mg oral once daily"],
           "allergies": ["sulfonamide antibiotics"]}


def fake_structured(plan: WorkflowPlan):
    def _fake(prompt, schema, system=None, **_):
        if schema is WorkflowPlan:
            return plan
        if schema is DiagnosisSuggestions:
            return DiagnosisSuggestions(diagnoses=[DiagnosisDraft(
                diagnosis="Acute cystitis", icd10_search_term="acute cystitis", confidence="high",
                reasoning="Dysuria and frequency", supporting_evidence=["burning on urination"],
                guideline_refs=["uti_cystitis#first-line-treatment", "made_up#ref"])])
        if schema is PatientSummary:
            return PatientSummary(why_you_came="Burning when you pee.", what_we_found="A bladder infection.",
                                  your_medicines=[MedicineInstruction(name="Phenazopyridine", how_to_take="one pill three times a day",
                                                                      what_it_is_for="the burning")],
                                  what_you_can_do=["Drink water."], get_help_right_away_if=["You get a fever."],
                                  next_steps="Call us in 2 days if not better.")
        if schema is AlternativeSuggestions:
            return AlternativeSuggestions(alternatives=[
                AlternativeOption(medication="nitrofurantoin", dose="100 mg", frequency="twice daily",
                                  duration="5 days", rationale="First-line, no sulfonamide",
                                  guideline_ref="uti_cystitis#first-line-treatment"),
                AlternativeOption(medication="sulfadiazine", dose="1 g", frequency="daily",
                                  rationale="same class: must be filtered by the allergy check",
                                  guideline_ref="uti_cystitis#first-line-treatment"),
                AlternativeOption(medication="ciprofloxacin", dose="250 mg", frequency="twice daily",
                                  rationale="not in the excerpts: must be dropped",
                                  guideline_ref="invented#ref")])
        if schema is PrescriptionDrafts:
            return PrescriptionDrafts(prescriptions=[
                PrescriptionItem(medication="Bactrim DS", dose="800/160 mg", frequency="twice daily",
                                  duration="3 days", indication="UTI"),
                PrescriptionItem(medication="phenazopyridine", dose="200 mg", frequency="three times daily",
                                  duration="2 days", indication="dysuria")])
        raise AssertionError(schema)
    return _fake


def fake_tool(writes: list):
    def _fake(server, tool, args):
        if tool == "find_patient_by_encounter":
            return {"patient_id": "1000"}
        if tool == "get_patient_summary":
            return PATIENT
        if tool == "lookup_icd10_code":
            return [{"code": "N30.00", "name": "Acute cystitis without hematuria"}]
        if tool == "check_drug_allergy":
            return check_allergy(args["drug"], args["allergies"])  # real deterministic logic
        if tool == "check_drug_interactions":
            return {"findings": [], "labels_not_found": []}
        if tool == "check_drug_against_labs":
            return check_drug_against_labs(args["drug"], args["lab_results"])  # real deterministic rules
        if tool == "graph_drug_safety":
            if args["drug"] == "phenazopyridine":
                return {"findings": []}
            return {"findings": [{"kind": "interaction", "patient_fact": "takes lisinopril",
                                  "path": "sulfamethoxazole and trimethoprim -> trimethoprim -INTERACTS_WITH- "
                                          "ace inhibitor -> lisinopril",
                                  "detail": "hyperkalemia", "source": "hypertension.md"}]}
        writes.append((tool, args))
        return {"resourceType": tool, "id": str(len(writes))}
    return _fake


LAB_RESULTS = [
    {"test": "Potassium", "value": "5.6", "unit": "mmol/L", "reference_range": "3.5 - 5.1", "flag": "high"},
    {"test": "eGFR (CKD-EPI 2021)", "value": "28", "unit": "mL/min/1.73m2", "reference_range": "> 60", "flag": "low"},
]
LAB_DOCS = {
    "martha_labs.pdf": {"file": "martha_labs.pdf", "mode": "text", "model": "fake", "patient_match": True,
                        "match_reason": "ok", "results": LAB_RESULTS, "abnormal": LAB_RESULTS, "flag_mismatches": []},
    "other_patient.pdf": {"file": "other_patient.pdf", "mode": "text", "model": "fake", "patient_match": False,
                          "match_reason": "name on report 'PEREZ, Andrew' does not match", "results": LAB_RESULTS,
                          "abnormal": LAB_RESULTS, "flag_mismatches": []},
}


@pytest.fixture
def graph(monkeypatch, tmp_path):
    writes: list = []
    plan = WorkflowPlan(visit_type="acute illness", needs_diagnosis=True, needs_prescription=True,
                        red_flags=[], rationale="UTI treated with antibiotics")
    monkeypatch.setattr(workflow, "generate_structured", fake_structured(plan))
    monkeypatch.setattr(workflow.docs_out, "generate_structured", fake_structured(plan))
    monkeypatch.setattr(workflow, "generate_note", lambda transcript: SOAPNote(
        chief_complaint="Burning on urination", history_of_present_illness="2 days of dysuria.",
        assessment_and_plan=[ProblemAssessment(problem="UTI", assessment="Likely cystitis",
                                               plan=["Bactrim DS twice daily for 3 days"])]))
    monkeypatch.setattr(workflow, "call_tool", fake_tool(writes))
    tool = fake_tool([])
    monkeypatch.setattr(workflow, "graph_safety", lambda drug, conditions, medications: tool(
        "knowledge", "graph_drug_safety", {"drug": drug, "conditions": conditions, "medications": medications}))
    memory_store: list = []
    monkeypatch.setattr(workflow, "retrieve_guidelines", lambda query, k=4: GUIDELINE_HITS)
    monkeypatch.setattr(workflow, "recall_visits", lambda pid, query, k=3: [
        {"date": m["date"], "summary": m["summary"]} for m in memory_store if m["pid"] == pid])
    monkeypatch.setattr(workflow, "remember_visit", lambda pid, enc, summary, **kw: memory_store.append(
        {"pid": pid, "date": "2026-11-23", "summary": summary}))
    monkeypatch.setattr(workflow, "ROOT_DIR", tmp_path)  # PDFs go to a temp folder
    monkeypatch.setattr(workflow, "read_lab_report", lambda path, patient: LAB_DOCS[str(path).split("/")[-1].split("\\")[-1]])
    g = workflow.build_graph(checkpointer=InMemorySaver())
    g.memory_store = memory_store  # exposed for assertions
    return g, writes, plan


def start(g, thread="t1", documents=()):
    config = {"configurable": {"thread_id": thread}}
    result = g.invoke({"encounter_id": "D2N001", "transcript": "[doctor] ...", "audit": [],
                       "document_paths": list(documents)}, config)
    return config, result


def test_pauses_for_physician_with_safety_results(graph):
    g, writes, _ = graph
    config, result = start(g)
    packet = result["__interrupt__"][0].value
    statuses = {rx["medication"]: rx["safety_status"] for rx in packet["prescriptions"]}
    assert statuses == {"Bactrim DS": "blocked", "phenazopyridine": "ok"}
    assert packet["diagnoses"][0]["icd10_code"] == "N30.00"
    assert g.get_state(config).next == ("physician_review",)
    assert writes == []  # nothing written before approval


def test_approve_without_override_excludes_blocked_prescription(graph):
    g, writes, _ = graph
    config, _ = start(g)
    final = g.invoke(Command(resume={"decision": "approve"}), config)
    assert final["status"] == "written_to_ehr"
    prescribed = [a["medication"] for t, a in writes if t == "create_prescription"]
    assert prescribed == ["phenazopyridine"]
    assert any("no override reason" in e["event"] for e in final["audit"])
    note = next(a["note_text"] for t, a in writes if t == "write_clinical_note")
    assert "ADDENDUM" in note and "Bactrim DS" in note and "NOT prescribed" in note


def test_override_with_reason_is_written_and_audited(graph):
    g, writes, _ = graph
    config, _ = start(g)
    final = g.invoke(Command(resume={"decision": "approve", "override_reason": "allergy was rash only, tolerated before"}),
                     config)
    prescribed = [a for t, a in writes if t == "create_prescription"]
    assert [p["medication"] for p in prescribed] == ["Bactrim DS", "phenazopyridine"]
    assert prescribed[0]["note"].startswith("Override:")
    assert any("overridden" in e["event"] for e in final["audit"])


def test_reject_writes_nothing(graph):
    g, writes, _ = graph
    config, _ = start(g)
    final = g.invoke(Command(resume={"decision": "reject", "comments": "wrong patient"}), config)
    assert final["status"] == "rejected" and writes == []


def test_planner_skips_pharmacist_when_no_medication_change(graph, monkeypatch):
    g, writes, plan = graph
    plan.needs_prescription = False
    config, result = start(g, "t2")
    assert result["__interrupt__"][0].value["prescriptions"] == []
    nodes = [e["node"] for e in g.get_state(config).values["audit"]]
    assert "pharmacist" not in nodes and "diagnostician" in nodes


def test_resume_after_failure_continues_from_checkpoint(graph, monkeypatch):
    """A crash mid-workflow loses nothing: resuming re-runs only the failed step."""
    g, writes, _ = graph
    calls = {"scribe": 0}
    real_scribe = workflow.generate_note

    def flaky_note(transcript):
        calls["scribe"] += 1
        if calls["scribe"] == 1:
            raise RuntimeError("all models overloaded")
        return real_scribe(transcript)

    monkeypatch.setattr(workflow, "generate_note", flaky_note)
    g = workflow.build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "crash"}}

    with pytest.raises(RuntimeError):
        g.invoke({"encounter_id": "D2N001", "transcript": "[doctor] ...", "audit": []}, config)
    assert g.get_state(config).next == ("scribe",)  # stopped exactly at the failed node

    result = g.invoke(None, config)  # resume from the checkpoint
    assert "__interrupt__" in result
    nodes = [e["node"] for e in g.get_state(config).values["audit"]]
    assert nodes.count("load_patient") == 1 and nodes.count("planner") == 1  # not repeated


def test_diagnosis_already_on_record_is_not_duplicated(graph, monkeypatch):
    g, writes, plan = graph
    base = workflow.generate_structured

    def with_hypertension(prompt, schema, system=None, **kw):
        result = base(prompt, schema, system, **kw)
        if schema is DiagnosisSuggestions:  # PATIENT already has "hypertension" on record
            result.diagnoses.append(DiagnosisDraft(diagnosis="Hypertension", icd10_search_term="hypertension",
                                                   confidence="high", reasoning="BP discussed",
                                                   supporting_evidence=["BP 132/82"]))
        return result

    monkeypatch.setattr(workflow, "generate_structured", with_hypertension)
    g = workflow.build_graph(checkpointer=InMemorySaver())
    config, _ = start(g, "dup")
    final = g.invoke(Command(resume={"decision": "approve"}), config)
    written = [a["diagnosis"] for t, a in writes if t == "add_diagnosis"]
    assert written == ["Acute cystitis"]
    ehr = next(e for e in final["audit"] if e["node"] == "ehr_writer")
    assert ehr["already_on_record"] == ["Hypertension"]


def test_diagnoses_cite_only_retrieved_guidelines(graph):
    g, _, _ = graph
    _, result = start(g, "rag")
    packet = result["__interrupt__"][0].value
    assert packet["diagnoses"][0]["guideline_refs"] == ["uti_cystitis#first-line-treatment"]  # invented ref removed
    assert "uti_cystitis#first-line-treatment" in packet["guidelines"]


def test_blocked_prescription_gets_safety_checked_guideline_alternatives(graph):
    g, _, _ = graph
    _, result = start(g, "alt")
    bactrim = result["__interrupt__"][0].value["prescriptions"][0]
    assert bactrim["safety_status"] == "blocked"
    names = [a["medication"] for a in bactrim["alternatives"]]
    assert names == ["nitrofurantoin"]  # sulfadiazine fails the allergy check; ciprofloxacin is ungrounded


def test_approved_visit_is_remembered_and_recalled_next_time(graph):
    g, _, _ = graph
    config, _ = start(g, "visit1")
    g.invoke(Command(resume={"decision": "approve"}), config)
    assert "Not prescribed (blocked): Bactrim DS" in g.memory_store[0]["summary"]

    _, result = start(g, "visit2")
    memory = result["__interrupt__"][0].value["memory"]
    assert len(memory) == 1 and "Acute cystitis" in memory[0]["summary"]


def test_graph_findings_add_caution_but_never_block(graph):
    g, _, _ = graph
    _, result = start(g, "graph")
    rx = {r["medication"]: r for r in result["__interrupt__"][0].value["prescriptions"]}
    assert any(n.startswith("GRAPH (interaction") and "hyperkalemia" in n for n in rx["Bactrim DS"]["safety_notes"])
    assert rx["phenazopyridine"]["safety_status"] == "ok"
    # nitrofurantoin alternative also has a graph caution in this fake, but stays offered (caution, not blocked)
    assert [a["safety_status"] for a in rx["Bactrim DS"]["alternatives"]] == ["caution"]


def test_lab_report_changes_prescription_checks(graph):
    g, _, _ = graph
    _, result = start(g, "labs", documents=["martha_labs.pdf"])
    rx = {r["medication"]: r for r in result["__interrupt__"][0].value["prescriptions"]}
    assert any(n.startswith("LAB: Potassium 5.6") for n in rx["Bactrim DS"]["safety_notes"])
    nitro = rx["Bactrim DS"]["alternatives"][0]
    assert nitro["medication"] == "nitrofurantoin" and any("avoid nitrofurantoin" in n for n in nitro["safety_notes"])


def test_wrong_patient_document_is_rejected_and_ignored(graph):
    g, _, _ = graph
    config, result = start(g, "wrongdoc", documents=["other_patient.pdf"])
    rx = {r["medication"]: r for r in result["__interrupt__"][0].value["prescriptions"]}
    assert not any(n.startswith("LAB:") for n in rx["Bactrim DS"]["safety_notes"])
    assert any("REJECTED" in e["event"] for e in g.get_state(config).values["audit"])


def test_documents_are_written_only_after_approval(graph):
    g, _, _ = graph
    config, _ = start(g, "pdfs")
    assert not g.get_state(config).values.get("output_files")  # nothing before approval
    final = g.invoke(Command(resume={"decision": "approve", "reviewer": "Dr Test"}), config)
    from pathlib import Path
    assert set(final["output_files"]) == {"clinical_note", "prescription", "patient_summary"}
    assert all(Path(p).stat().st_size > 1000 for p in final["output_files"].values())
    written = next(e for e in final["audit"] if e["node"] == "document_writer")
    assert written["readable"] is True
