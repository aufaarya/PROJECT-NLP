"""Exports the Task 4 report (same content as make_report.py) to .docx for Google Docs.
    python reports/task4/make_docx.py [author]
Walks the reportlab story built by make_report.py, so the PDF and the .docx never drift apart.
"""
import importlib.util
import html
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor
from PIL import Image as PI
from reportlab.platypus import Image, KeepTogether, Paragraph, Spacer, Table

HERE = Path(__file__).resolve().parent
import reportlab.platypus as _rp
CAPTURED = []
_orig_build = _rp.SimpleDocTemplate.build


def _build(self, flowables, *a, **k):        # reportlab consumes the story; keep a copy
    CAPTURED.extend(flowables)
    return None                              # docx run: skip the PDF build


_rp.SimpleDocTemplate.build = _build
spec = importlib.util.spec_from_file_location("make_report", HERE / "make_report.py")
mr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mr)
AUTHOR = sys.argv[1] if len(sys.argv) > 1 else f"Team {mr.TEAM}"
OUT = HERE / "Task4_Final_Report.docx"
IMG = HERE / "docx_assets"
IMG.mkdir(exist_ok=True)
NAVY = RGBColor(0x1D, 0x35, 0x57)

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
for side in ("left_margin", "right_margin"):
    setattr(sec, side, Cm(2))
sec.top_margin, sec.bottom_margin = Cm(1.8), Cm(1.8)
normal = doc.styles["Normal"]
normal.font.name, normal.font.size = "Arial", Pt(10)
normal.paragraph_format.space_after = Pt(4)
for lvl, size in ((1, 14), (2, 11)):
    st = doc.styles[f"Heading {lvl}"]
    st.font.name, st.font.size, st.font.color.rgb, st.font.bold = "Arial", Pt(size), NAVY, True
    st.paragraph_format.keep_with_next = True
doc.styles["Title"].font.name = "Arial"
doc.core_properties.author = AUTHOR
doc.core_properties.title = "Do Geopolitical Headlines Predict the Rupiah? — Task 4 Final Report"

TOK = re.compile(r"(<[^>]+>)")


def runs(par, markup, size=None, color=None, italic=False):
    """Add reportlab mini-markup (<b>, <i>, <sub>, <sup>, <font>, <br/>) as docx runs."""
    b = i = sub = sup = mono = False
    for tok in TOK.split(markup):
        if not tok:
            continue
        if tok.startswith("<"):
            t = tok.lower()
            if t in ("<b>", "<strong>"): b = True
            elif t in ("</b>", "</strong>"): b = False
            elif t == "<i>": i = True
            elif t == "</i>": i = False
            elif t == "<sub>": sub = True
            elif t == "</sub>": sub = False
            elif t == "<sup>": sup = True
            elif t == "</sup>": sup = False
            elif t.startswith("<font"): mono = "courier" in t
            elif t == "</font>": mono = False
            elif t.startswith("<br"): par.add_run().add_break()
            continue
        r = par.add_run(html.unescape(tok.replace("&nbsp;", " ")))
        r.bold, r.italic = b or None, (i or italic) or None
        r.font.subscript, r.font.superscript = sub or None, sup or None
        if mono:
            r.font.name = "Courier New"
        if size:
            r.font.size = Pt(size)
        if color:
            r.font.color.rgb = color
    return par


def shade(cell_or_par, hexfill, border=None):
    el = cell_or_par._tc if hasattr(cell_or_par, "_tc") else cell_or_par._p
    pr = el.get_or_add_tcPr() if hasattr(cell_or_par, "_tc") else el.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"), shd.set(qn("w:color"), "auto"), shd.set(qn("w:fill"), hexfill)
    pr.append(shd)


def para(p):
    name, text = p.style.name, p.text
    if name == "t":
        q = doc.add_paragraph(style="Title")
        runs(q, text, color=NAVY)
        q.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif name == "s":
        q = runs(doc.add_paragraph(), text, size=10)
        q.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif name == "h1":
        runs(doc.add_heading(level=1), text)
    elif name == "h2":
        runs(doc.add_heading(level=2), text)
    elif name == "bl":
        runs(doc.add_paragraph(style="List Bullet"), text)
    elif name == "cap":
        runs(doc.add_paragraph(), text, size=8.5, color=RGBColor(0x44, 0x44, 0x44), italic=True)
    else:
        q = runs(doc.add_paragraph(), text)
        q.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def picture(im):
    src = Path(im.filename)
    pic = PI.open(src).convert("RGB")
    if pic.width > 1600:
        pic = pic.resize((1600, round(pic.height * 1600 / pic.width)), PI.LANCZOS)
    dst = IMG / (src.stem + ".png")
    pic.save(dst, optimize=True)
    doc.add_picture(str(dst), width=Inches(min(6.5, im.drawWidth / 72)))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER


def table(t):
    cells = t._cellvalues
    if len(cells) == 1 and len(cells[0]) == 1:      # callout box
        tb = doc.add_table(rows=1, cols=1)
        tb.style = "Table Grid"
        c = tb.cell(0, 0)
        bg = t._bkgrndcmds[0][3].hexval()[2:] if getattr(t, "_bkgrndcmds", None) else "EEF3FA"
        shade(c, bg.upper())
        c.paragraphs[0].text = ""
        runs(c.paragraphs[0], cells[0][0].text)
        doc.add_paragraph()
        return
    tb = doc.add_table(rows=len(cells), cols=len(cells[0]))
    tb.style = "Table Grid"
    tb.alignment = WD_TABLE_ALIGNMENT.CENTER
    tb.autofit = False
    total = sum(t._argW)
    grid = tb._tbl.tblGrid
    for j, w in enumerate(t._argW):
        width = Inches(6.7 * w / total)
        tb.columns[j].width = width
        grid.gridCol_lst[j].set(qn("w:w"), str(int(width.twips)))
        for row in tb.rows:
            row.cells[j].width = width
    for i, row in enumerate(cells):
        for j, v in enumerate(row):
            c = tb.cell(i, j)
            c.paragraphs[0].text = ""
            runs(c.paragraphs[0], v.text if isinstance(v, Paragraph) else str(v), size=8.5)
            if i == 0:
                for r in c.paragraphs[0].runs:
                    r.bold = True
    for cmd in getattr(t, "_bkgrndcmds", []):
        (c0, r0), (c1, r1), col = cmd[1], cmd[2], cmd[3]
        r1 = len(cells) - 1 if r1 < 0 else r1
        for i in range(r0, r1 + 1):
            for j in range(len(cells[0])):
                shade(tb.cell(i, j), col.hexval()[2:].upper())


def walk(items):
    for f in items:
        if isinstance(f, KeepTogether):
            walk(f._content)
        elif isinstance(f, Paragraph):
            para(f)
        elif isinstance(f, Image):
            picture(f)
        elif isinstance(f, Table):
            table(f)
        elif isinstance(f, Spacer):
            continue


walk(CAPTURED)
doc.save(OUT)
print("->", OUT, f"{OUT.stat().st_size / 1e6:.2f} MB")
