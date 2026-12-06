"""Generate SYNTHETIC lab report PDFs for the demo (no real patient data).

demo/documents/D2N001_lab_report.pdf      Martha Collins: high potassium, eGFR 28 (stage 4 CKD range)
demo/documents/wrong_patient_report.pdf   a different patient's report, to test the wrong-patient guardrail

Run:  python scripts/make_demo_lab_report.py
"""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

OUT = Path(__file__).resolve().parents[1] / "demo" / "documents"

MARTHA = [
    ("Basic metabolic panel", [
        ("Sodium", "138", "mmol/L", "135 - 145", ""),
        ("Potassium", "5.6", "mmol/L", "3.5 - 5.1", "H"),
        ("Chloride", "104", "mmol/L", "98 - 107", ""),
        ("Bicarbonate", "21", "mmol/L", "22 - 29", "L"),
        ("Urea nitrogen (BUN)", "38", "mg/dL", "7 - 20", "H"),
        ("Creatinine", "1.9", "mg/dL", "0.6 - 1.1", "H"),
        ("eGFR (CKD-EPI 2021)", "28", "mL/min/1.73m2", "> 60", "L"),
        ("Glucose, fasting", "104", "mg/dL", "70 - 99", "H"),
    ]),
    ("Complete blood count", [
        ("Hemoglobin", "11.8", "g/dL", "12.0 - 15.5", "L"),
        ("White blood cells", "8.9", "10^3/uL", "4.0 - 11.0", ""),
        ("Platelets", "245", "10^3/uL", "150 - 400", ""),
    ]),
    ("Urinalysis", [
        ("Leukocyte esterase", "Positive", "", "Negative", "A"),
        ("Nitrite", "Positive", "", "Negative", "A"),
        ("Blood", "Negative", "", "Negative", ""),
    ]),
]

OTHER = [("Basic metabolic panel", [
    ("Potassium", "4.2", "mmol/L", "3.5 - 5.1", ""),
    ("Creatinine", "0.9", "mg/dL", "0.6 - 1.3", ""),
    ("eGFR (CKD-EPI 2021)", "92", "mL/min/1.73m2", "> 60", ""),
])]


def make(path: Path, name: str, dob: str, sex: str, mrn: str, panels) -> None:
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=16 * mm, title="Laboratory report")
    story = [
        Paragraph("<b>Riverside Community Laboratory</b>", styles["Title"]),
        Paragraph("SYNTHETIC DEMO DOCUMENT - NOT A REAL PATIENT", styles["Normal"]),
        Spacer(1, 6 * mm),
        Table([["Patient:", name, "Collected:", "2026-11-22 08:10"],
               ["Date of birth:", dob, "Reported:", "2026-11-22 13:45"],
               ["Sex:", sex, "Ordering clinician:", "Dr. A. Rao"],
               ["MRN:", mrn, "Specimen:", "Serum, urine"]],
              colWidths=[30 * mm, 55 * mm, 38 * mm, 50 * mm],
              style=[("FONTSIZE", (0, 0), (-1, -1), 9), ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                     ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold")]),
        Spacer(1, 6 * mm),
    ]
    for title, rows in panels:
        story.append(Paragraph(f"<b>{title}</b>", styles["Heading3"]))
        data = [["Test", "Result", "Units", "Reference range", "Flag"]] + [list(r) for r in rows]
        table = Table(data, colWidths=[60 * mm, 25 * mm, 32 * mm, 38 * mm, 15 * mm])
        style = [("FONTSIZE", (0, 0), (-1, -1), 9), ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                 ("GRID", (0, 0), (-1, -1), 0.25, colors.grey)]
        for i, r in enumerate(rows, 1):
            if r[4]:
                style.append(("TEXTCOLOR", (1, i), (1, i), colors.red))
                style.append(("FONTNAME", (1, i), (1, i), "Helvetica-Bold"))
        table.setStyle(TableStyle(style))
        story += [table, Spacer(1, 4 * mm)]
    story.append(Paragraph("Flags: H = high, L = low, A = abnormal. Results verified by J. Mendes, MLS.",
                           styles["Italic"]))
    doc.build(story)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    make(OUT / "D2N001_lab_report.pdf", "COLLINS, Martha", "1976-11-01", "Female", "ACI-D2N001", MARTHA)
    make(OUT / "wrong_patient_report.pdf", "PEREZ, Andrew", "1964-03-15", "Male", "ACI-D2N002", OTHER)
    print(f"Wrote {OUT / 'D2N001_lab_report.pdf'} and {OUT / 'wrong_patient_report.pdf'}")
