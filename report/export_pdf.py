"""Deterministic DOCX-to-PDF fallback for the final project report."""
from __future__ import annotations

from html import escape
from io import BytesIO
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate, Frame, Image, PageBreak, PageTemplate, Paragraph,
    Spacer, Table, TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
DOCX = ROOT / "report" / "final_project_report.docx"
PDF = ROOT / "report" / "final_project_report.pdf"
BLUE = colors.HexColor("#2E74B5")
DARK = colors.HexColor("#1F4D78")
GRAY = colors.HexColor("#5A5A5A")


def styles():
    base = getSampleStyleSheet()
    return {
        "body": ParagraphStyle("ReportBody", parent=base["BodyText"], fontName="Helvetica",
                               fontSize=10, leading=13, spaceAfter=6, alignment=TA_JUSTIFY),
        "h1": ParagraphStyle("ReportH1", parent=base["Heading1"], fontName="Helvetica-Bold",
                             fontSize=15, leading=18, textColor=BLUE, spaceBefore=13,
                             spaceAfter=7, keepWithNext=True),
        "h2": ParagraphStyle("ReportH2", parent=base["Heading2"], fontName="Helvetica-Bold",
                             fontSize=12.5, leading=15, textColor=BLUE, spaceBefore=10,
                             spaceAfter=5, keepWithNext=True),
        "h3": ParagraphStyle("ReportH3", parent=base["Heading3"], fontName="Helvetica-Bold",
                             fontSize=11.5, leading=14, textColor=DARK, spaceBefore=8,
                             spaceAfter=4, keepWithNext=True),
        "caption": ParagraphStyle("Caption", parent=base["BodyText"], fontName="Helvetica-Oblique",
                                  fontSize=8.3, leading=10, textColor=GRAY, alignment=TA_CENTER,
                                  spaceAfter=8, keepWithNext=False),
        "reference": ParagraphStyle("Reference", parent=base["BodyText"], fontName="Helvetica",
                                    fontSize=8.8, leading=11, leftIndent=18, firstLineIndent=-18,
                                    spaceAfter=5),
        "cover_small": ParagraphStyle("CoverSmall", parent=base["BodyText"], fontName="Helvetica-Bold",
                                      fontSize=10, leading=13, textColor=BLUE, alignment=TA_CENTER,
                                      spaceAfter=10),
        "cover_title": ParagraphStyle("CoverTitle", parent=base["Title"], fontName="Helvetica-Bold",
                                      fontSize=25, leading=29, textColor=colors.HexColor("#203748"),
                                      alignment=TA_CENTER, spaceAfter=9),
        "cover_sub": ParagraphStyle("CoverSub", parent=base["BodyText"], fontName="Helvetica",
                                    fontSize=13, leading=17, textColor=GRAY, alignment=TA_CENTER,
                                    spaceAfter=22),
        "cover": ParagraphStyle("Cover", parent=base["BodyText"], fontName="Helvetica",
                                fontSize=10.5, leading=14, alignment=TA_CENTER, spaceAfter=7),
        "cover_note": ParagraphStyle("CoverNote", parent=base["BodyText"], fontName="Helvetica-Oblique",
                                     fontSize=9.5, leading=13, textColor=GRAY, alignment=TA_CENTER,
                                     spaceBefore=20, spaceAfter=7),
        "table": ParagraphStyle("TableText", parent=base["BodyText"], fontName="Helvetica",
                                fontSize=7.4, leading=9.2, alignment=TA_LEFT),
        "table_head": ParagraphStyle("TableHead", parent=base["BodyText"], fontName="Helvetica-Bold",
                                     fontSize=7.4, leading=9.2, alignment=TA_CENTER),
    }


def iter_blocks(document):
    body = document.element.body
    paragraph_by_element = {p._p: p for p in document.paragraphs}
    table_by_element = {t._tbl: t for t in document.tables}
    for child in body.iterchildren():
        if child in paragraph_by_element:
            yield "p", paragraph_by_element[child]
        elif child in table_by_element:
            yield "t", table_by_element[child]


def paragraph_image(paragraph):
    blips = paragraph._p.xpath(".//a:blip")
    if not blips:
        return None
    rid = blips[0].get(qn("r:embed"))
    return paragraph.part.related_parts[rid].blob


def image_flowable(blob):
    stream = BytesIO(blob)
    item = Image(stream)
    max_width, max_height = 6.35 * inch, 6.7 * inch
    scale = min(max_width / item.imageWidth, max_height / item.imageHeight, 1.0)
    item.drawWidth = item.imageWidth * scale
    item.drawHeight = item.imageHeight * scale
    item.hAlign = "CENTER"
    item._source_stream = stream
    return item


def table_flowable(table, style_map):
    rows = []
    for row_index, row in enumerate(table.rows):
        rows.append([
            Paragraph(escape(cell.text).replace("\n", "<br/>"),
                      style_map["table_head" if row_index == 0 else "table"])
            for cell in row.cells
        ])
    grid = table._tbl.tblGrid.gridCol_lst
    if grid:
        widths = [int(col.get(qn("w:w"))) for col in grid]
        total = sum(widths)
        col_widths = [6.5 * inch * width / total for width in widths]
    else:
        col_widths = [6.5 * inch / len(rows[0])] * len(rows[0])
    flow = Table(rows, colWidths=col_widths, repeatRows=1, hAlign="LEFT")
    flow.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F2F4F7")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#202020")),
        ("GRID", (0, 0), (-1, -1), .45, colors.HexColor("#B7B7B7")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return [flow, Spacer(1, 7)]


def header_footer(canvas, doc):
    page = canvas.getPageNumber()
    if page == 1:
        return
    canvas.saveState()
    canvas.setFont("Helvetica-Bold", 7.5)
    canvas.setFillColor(GRAY)
    canvas.drawString(inch, 10.5 * inch, "DATASCI 281 FINAL PROJECT | PHENOCELL")
    canvas.setFont("Helvetica", 8)
    canvas.drawRightString(7.5 * inch, .5 * inch, str(page - 1))
    canvas.restoreState()


def build_pdf(docx_path=DOCX, output_path=PDF):
    document = Document(docx_path)
    sm = styles()
    story = [Spacer(1, .55 * inch)]
    cover_index = 0
    in_references = False

    for kind, block in iter_blocks(document):
        if kind == "t":
            story.extend(table_flowable(block, sm))
            continue

        paragraph = block
        image_blob = paragraph_image(paragraph)
        if image_blob is not None:
            story.append(image_flowable(image_blob))
            story.append(Spacer(1, 3))
            continue

        text = paragraph.text.strip()
        xml = paragraph._p.xml
        if "w:type=\"page\"" in xml:
            story.append(PageBreak())
            continue
        if not text:
            if "w:sectPr" in xml and cover_index:
                story.append(PageBreak())
            else:
                story.append(Spacer(1, 5))
            continue

        style_name = paragraph.style.name if paragraph.style else ""
        if style_name == "Heading 1":
            in_references = text == "References"
            story.append(Paragraph(escape(text), sm["h1"]))
        elif style_name == "Heading 2":
            story.append(Paragraph(escape(text), sm["h2"]))
        elif style_name == "Heading 3":
            story.append(Paragraph(escape(text), sm["h3"]))
        elif text.startswith("Figure ") and ". " in text:
            story.append(Paragraph(escape(text), sm["caption"]))
        elif cover_index < 7:
            key = ("cover_small" if cover_index == 0 else "cover_title" if cover_index == 1
                   else "cover_sub" if cover_index == 2 else "cover")
            story.append(Paragraph(escape(text), sm[key]))
            cover_index += 1
        elif cover_index == 7 and text.startswith("Reproducible code"):
            story.append(Paragraph(escape(text), sm["cover_note"]))
            cover_index += 1
        elif in_references:
            story.append(Paragraph(escape(text), sm["reference"]))
        else:
            story.append(Paragraph(escape(text), sm["body"]))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame = Frame(inch, .72 * inch, 6.5 * inch, 9.55 * inch, id="normal")
    template = PageTemplate(id="report", frames=[frame], onPage=header_footer)
    pdf = BaseDocTemplate(str(output_path), pagesize=letter, leftMargin=inch, rightMargin=inch,
                          topMargin=.72 * inch, bottomMargin=.72 * inch,
                          title="Classifying Cell Types in H&E Histopathology")
    pdf.addPageTemplates([template])
    pdf.build(story)
    return str(output_path)


if __name__ == "__main__":
    print(build_pdf())

