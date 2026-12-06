# Document understanding and document writing

## Understanding: lab report PDF → validated structured data (`src/mediscribe/documents.py`)

```
PDF ──pypdf text layer──► text ──LLM, LabReport schema──► rows ──code checks──► accepted / rejected
 └─(no text: scanned)────► PDF bytes to Gemini (multimodal, "vision" mode) ─┘
```

- **Two reading modes.** Digital PDFs have a text layer, which `pypdf` extracts cheaply and the LLM then
  structures. Scanned PDFs have none; the PDF itself is sent to Gemini, which reads the page visually.
  `--vision` forces the second mode for comparison.
- **The LLM only transcribes.** The prompt asks for values exactly as printed, without interpretation.
- **Code verifies:**
  - **Wrong-patient guardrail:** every name token on the report must belong to the patient's name and a
    printed date of birth must match the record. Otherwise the document is rejected and its results are
    never used. Filing a result in the wrong chart is a classic, dangerous error.
  - **Flags recomputed:** high/low/abnormal is computed from the value and the reference range
    (`3.5 - 5.1`, `> 60`, `Negative`), and any disagreement with the printed flag is reported.

## Using the results

Accepted results flow into the workflow (`read_documents` node, right after `load_patient`):

- the diagnostician sees the abnormal results;
- every drafted prescription and every suggested alternative is checked against **deterministic lab rules**
  (`src/mediscribe/tools/labs.py`, exposed as the `check_drug_against_labs` MCP tool), each restating guidance
  from the knowledge base:

| Lab | Threshold | Drugs | Guideline |
|---|---|---|---|
| Potassium | > 5.0 | trimethoprim, ACE inhibitors, ARBs, potassium-sparing diuretics | hypertension |
| eGFR / CrCl | < 30 | nitrofurantoin | cystitis |
| eGFR | < 30 | metformin | type 2 diabetes |
| eGFR | < 30 | NSAIDs | osteoarthritis / pain |

Demo: with Martha's report (potassium 5.6, eGFR 28), Bactrim gets a concrete hyperkalemia warning, the first
guideline alternative **nitrofurantoin** is flagged for her kidney function, and **fosfomycin** remains clean.
The lab report changes the recommendation.

## Writing: approved visit → PDFs (`src/mediscribe/document_writer.py`)

The `document_writer` node runs only after approval (after `ehr_writer`):

| File | Content |
|---|---|
| `clinical_note.pdf` | approved SOAP note with any safety addendum, signed by the reviewer |
| `prescription.pdf` | approved prescriptions only; blocked drugs never appear |
| `patient_summary.pdf` | plain-language after-visit summary written by the LLM |

The patient summary prompt targets a 6th-grade reading level, lists only approved medicines, and adds no
advice absent from the note. Its **Flesch-Kincaid grade** is computed in code
(`0.39 × words/sentence + 11.8 × syllables/word − 15.59`) and recorded in the audit with `readable = grade ≤ 8`.

Files are written to `outputs/<encounter>/<timestamp>/` (git-ignored). All PDFs carry a "synthetic demo"
banner.

## Commands

```
python scripts/make_demo_lab_report.py
python scripts/read_document.py demo/documents/D2N001_lab_report.pdf --encounter D2N001
python scripts/read_document.py demo/documents/wrong_patient_report.pdf --encounter D2N001
python scripts/run_consultation.py --encounter D2N001 --transcript demo/consultations/D2N001_uti_followup.txt --document demo/documents/D2N001_lab_report.pdf
```
