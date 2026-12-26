"""Generate small, fully local synthetic PDF fixtures for Phase 06.2.

No file is downloaded. Fixtures are written to ``tests/fixtures/pdfs``:

* ``native_text.pdf``      - native text layer, headings, two columns on page 2
* ``table_native.pdf``     - real ruled table (pdfplumber finds it)
* ``multipage_native.pdf`` - 3 native pages with repeated header/footer
* ``scanned_simulated.pdf``- an embedded raster image, no text layer
* ``arabic_rtl.pdf``       - Arabic + Latin text, only when a Windows Arabic
                            capable TTF is available (reportlab does not shape
                            Arabic, so this fixture is deliberately declared
                            as "Arabic code points present", not as correct
                            typography)
* ``empty.pdf``            - zero-byte file (invalid)
* ``fake.pdf``             - text file with a .pdf extension (invalid)
* ``corrupted.pdf``        - truncated real PDF (invalid)
* ``encrypted.pdf``        - password protected PDF (refused by default)

Run::

    .\\.venv\\Scripts\\python.exe scripts\\generate_pdf_fixtures.py
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

from PIL import Image, ImageDraw
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "pdfs"

WINDOWS_FONTS = [
    Path("C:/Windows/Fonts/arial.ttf"),
    Path("C:/Windows/Fonts/tahoma.ttf"),
    Path("C:/Windows/Fonts/segoeui.ttf"),
]
ARABIC_SAMPLE = "مرحبا بالعالم هذا نص عربي للاختبار"
LATIN_SAMPLE = "Résumé automatique 2024 — page de test PDF NLP Assistant."


def _ensure_dir() -> None:
    FIXTURES.mkdir(parents=True, exist_ok=True)


def _register_arabic_font() -> str | None:
    for font_path in WINDOWS_FONTS:
        if font_path.exists():
            try:
                pdfmetrics.registerFont(TTFont("ArabicFixture", str(font_path)))
                return "ArabicFixture"
            except Exception:  # noqa: BLE001 - malformed/unusable font
                continue
    return None


def native_text() -> Path:
    path = FIXTURES / "native_text.pdf"
    document = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        title="Rapport de test natif",
        author="PDF NLP Assistant",
    )
    styles = getSampleStyleSheet()
    story = [
        Paragraph("Rapport de test natif", styles["Title"]),
        Spacer(1, 8 * mm),
        Paragraph(
            "Ce document contient une couche texte réelle, des accents "
            "(éàçù), des chiffres 0123456789 et de la ponctuation.",
            styles["BodyText"],
        ),
        Spacer(1, 4 * mm),
        Paragraph("Éléments de liste", styles["Heading2"]),
        Paragraph("1. Premier élément de la liste", styles["BodyText"]),
        Paragraph("2. Deuxième élément de la liste", styles["BodyText"]),
    ]
    document.build(story)

    # Second page: real two-column layout.
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawString(60, 800, "Deux colonnes")
    pdf.setFont("Helvetica", 11)
    left = [
        "Colonne gauche ligne 1.",
        "Colonne gauche ligne 2.",
        "Colonne gauche ligne 3.",
    ]
    right = [
        "Colonne droite ligne 1.",
        "Colonne droite ligne 2.",
        "Colonne droite ligne 3.",
    ]
    for index, line in enumerate(left):
        pdf.drawString(60, 720 - index * 16, line)
    for index, line in enumerate(right):
        pdf.drawString(330, 720 - index * 16, line)
    pdf.showPage()
    pdf.save()

    # Merge pages by re-opening is not available in pypdf-free code; use pypdf.
    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter()
    first = PdfReader(str(path))
    if first.metadata:
        writer.add_metadata(
            {str(key): str(value) for key, value in first.metadata.items()}
        )
    for source in (first, PdfReader(io.BytesIO(buffer.getvalue()))):
        for page in source.pages:
            writer.add_page(page)
    with path.open("wb") as handle:
        writer.write(handle)
    return path


def multipage_native() -> Path:
    path = FIXTURES / "multipage_native.pdf"
    pdf = canvas.Canvas(str(path), pagesize=A4)
    for page_number in range(1, 4):
        pdf.setFont("Helvetica", 9)
        pdf.drawString(60, 820, "En-tête répété PDF NLP Assistant")
        pdf.setFont("Helvetica-Bold", 15)
        pdf.drawString(60, 780, f"Chapitre {page_number}")
        pdf.setFont("Helvetica", 11)
        pdf.drawString(
            60,
            750,
            f"Contenu natif réel de la page {page_number} avec chiffres {page_number}0{page_number}.",
        )
        pdf.drawString(60, 730, "Deuxième ligne de contenu pour l'extraction native.")
        pdf.setFont("Helvetica", 9)
        pdf.drawString(60, 40, "Pied de page répété — PDF NLP Assistant")
        pdf.showPage()
    pdf.save()
    return path


def table_native() -> Path:
    path = FIXTURES / "table_native.pdf"
    document = SimpleDocTemplate(str(path), pagesize=A4)
    styles = getSampleStyleSheet()
    data = [
        ["Région", "Documents", "Pages"],
        ["Casablanca", "12", "340"],
        ["Rabat", "8", "210"],
        ["Fès", "5", "120"],
        ["Total", "25", "670"],
    ]
    table = Table(data, colWidths=[50 * mm, 40 * mm, 40 * mm])
    table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.8, colors.black),
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ]
        )
    )
    document.build(
        [
            Paragraph("Tableau des volumes", styles["Title"]),
            Spacer(1, 6 * mm),
            table,
            Spacer(1, 6 * mm),
            Paragraph("Le tableau ci-dessus est réellement dessiné avec des bordures.", styles["BodyText"]),
        ]
    )
    return path


def scanned_simulated() -> Path:
    path = FIXTURES / "scanned_simulated.pdf"
    image = Image.new("RGB", (1000, 1300), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((40, 40, 960, 1260), outline="black", width=3)
    draw.text((80, 120), "SCANNED PAGE SIMULATION", fill="black")
    draw.text((80, 200), "This raster page has no text layer.", fill="black")
    draw.text((80, 240), "Tesseract output must never be invented.", fill="black")
    for y in range(320, 1100, 40):
        draw.line((80, y, 900, y), fill="grey", width=2)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)

    pdf = canvas.Canvas(str(path), pagesize=A4)
    pdf.drawInlineImage(Image.open(buffer), 40, 60, width=515, height=670)
    pdf.showPage()
    pdf.save()
    return path


def arabic_rtl() -> Path | None:
    font_name = _register_arabic_font()
    if font_name is None:
        return None
    path = FIXTURES / "arabic_rtl.pdf"
    pdf = canvas.Canvas(str(path), pagesize=A4)
    pdf.setFont(font_name, 18)
    # reportlab writes code points in logical order without Arabic shaping.
    pdf.drawString(60, 780, ARABIC_SAMPLE)
    pdf.setFont(font_name, 12)
    pdf.drawString(60, 740, "Texte latin mélangé: 2024-12-31, 50% et (test).")
    pdf.drawString(60, 700, "سعر 125,50 درهم — référence A-42")
    pdf.setFont(font_name, 11)
    pdf.drawString(60, 660, "اللغة العربية مع أرقام ٠١٢٣٤٥٦٧٨٩ وعلامات الترقيم: ، ؛ ؟ !")
    pdf.showPage()
    pdf.save()
    return path


def invalid_fixtures() -> None:
    (FIXTURES / "empty.pdf").write_bytes(b"")
    (FIXTURES / "fake.pdf").write_text(
        "Ceci est un fichier texte qui porte l'extension .pdf mais aucune "
        "signature de document valide n'est presente.\n",
        encoding="utf-8",
    )
    real = (FIXTURES / "native_text.pdf").read_bytes()
    (FIXTURES / "corrupted.pdf").write_bytes(real[: len(real) // 5])


def encrypted_fixture() -> Path:
    from pypdf import PdfReader, PdfWriter

    source = PdfReader(str(FIXTURES / "native_text.pdf"))
    writer = PdfWriter()
    for page in source.pages:
        writer.add_page(page)
    writer.encrypt(user_password="secret", owner_password="secret", algorithm="AES-128")
    path = FIXTURES / "encrypted.pdf"
    with path.open("wb") as handle:
        writer.write(handle)
    return path


def main() -> int:
    _ensure_dir()
    created = [
        native_text(),
        multipage_native(),
        table_native(),
        scanned_simulated(),
    ]
    arabic = arabic_rtl()
    if arabic:
        created.append(arabic)
    else:
        print("INFO: aucun TTF arabe Windows trouve; arabic_rtl.pdf non cree.")
    invalid_fixtures()
    created.append(encrypted_fixture())
    created.extend(
        [FIXTURES / "empty.pdf", FIXTURES / "fake.pdf", FIXTURES / "corrupted.pdf"]
    )
    for path in created:
        print(f"{path.name}: {path.stat().st_size} octets")
    return 0


if __name__ == "__main__":
    sys.exit(main())
