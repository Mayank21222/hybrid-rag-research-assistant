"""Generate the synthetic PDF used in the public demo corpus.

Run from the repository root:
    python scripts/generate_demo_pdf.py
Requires reportlab (in requirements-dev.txt).
"""
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

OUT = Path(__file__).resolve().parent.parent / "backend" / "data" / "demo_docs" / "ts-999-quick-start.pdf"
OUT.parent.mkdir(parents=True, exist_ok=True)

styles = getSampleStyleSheet()
story = [
    Paragraph("TS-999 Thermal Scanner — Quick Start Guide", styles["Title"]),
    Paragraph("Document revision 2.1 · September 2026", styles["Italic"]),
    Spacer(1, 0.8 * cm),
    Paragraph("1. Box contents", styles["Heading2"]),
    Paragraph(
        "The shipping box contains one TS-999 scanner, two rechargeable battery packs, "
        "a USB-C charging cable, a TS-999-CAL reference target, a lens cloth and a printed "
        "safety card. The Sentry Dock and mounting hardware are sold separately.",
        styles["BodyText"],
    ),
    Spacer(1, 0.4 * cm),
    Paragraph("2. First power-on", styles["Heading2"]),
    Paragraph(
        "Insert a charged battery until the latch clicks. Hold the power button for three "
        "seconds. The status LED turns solid green when the scanner is ready. An amber LED "
        "means the device is charging or warming up; a red LED means a hardware fault. "
        "If the LED remains red for more than 60 seconds, stop using the device and contact support.",
        styles["BodyText"],
    ),
    Spacer(1, 0.4 * cm),
    Paragraph("3. Initial configuration", styles["Heading2"]),
    Paragraph(
        "Select the site identifier and UTC time zone on first boot. The default device PIN "
        "is printed on the safety card and must be changed before field use. Firmware 4.2.1 "
        "is preinstalled on units shipped after 14 September 2026.",
        styles["BodyText"],
    ),
    PageBreak(),
    Paragraph("4. Pairing with Atlas", styles["Heading2"]),
    Paragraph(
        "Open Atlas Fleet Controller, choose Add device, and scan the QR code on the scanner "
        "label. Pairing requires a 5 GHz Wi-Fi connection and the telemetry:write scope. "
        "The scanner appears in the fleet within 30 seconds. If pairing fails, confirm that "
        "the device clock is within five minutes of UTC.",
        styles["BodyText"],
    ),
    Spacer(1, 0.4 * cm),
    Paragraph("5. Capturing an inspection", styles["Heading2"]),
    Paragraph(
        "Point the scanner at the target and press the trigger once for a paired thermal and "
        "visible capture. Hold the device steady for two seconds while the focus indicator is "
        "green. Each capture stores a JPEG image, a radiometric TIFF file and a JSON metadata "
        "record. Do not remove the battery while the save indicator is visible.",
        styles["BodyText"],
    ),
    Spacer(1, 0.4 * cm),
    Paragraph("6. Cleaning and storage", styles["Heading2"]),
    Paragraph(
        "Clean the lens with the supplied dry lens cloth. Do not use solvent or compressed air "
        "on the thermal window. Store the scanner between 15 and 25 degrees Celsius and at "
        "10 to 80 percent relative humidity. Recharge the battery to approximately 60 percent "
        "before storing it for more than 30 days.",
        styles["BodyText"],
    ),
]

doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm)
doc.build(story)
print(f"Wrote {OUT}")
