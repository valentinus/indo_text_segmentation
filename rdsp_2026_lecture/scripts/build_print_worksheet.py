"""Printable (A4) annotation worksheet for Activity 1 and 2.

Usage: python scripts/build_print_worksheet.py   -> annotation_worksheet_print.docx
Same 20 comments and codebook as annotation_worksheet.xlsx.
"""
import os
import sys

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "data"))
from comments import ANNOTATION_SET, ROWS, TOPICS  # noqa: E402

OUT = os.path.join(ROOT, "annotation_worksheet_print.docx")
GREY = RGBColor(0x59, 0x59, 0x59)
SHADE = "F2F2F2"
HEAD = "D9D9D9"

items = [r for r in ROWS if r[0] in ANNOTATION_SET]
items.sort(key=lambda r: ANNOTATION_SET.index(r[0]))

doc = Document()
sec = doc.sections[0]
sec.orientation = WD_ORIENT.LANDSCAPE
sec.page_width, sec.page_height = Cm(29.7), Cm(21.0)
for m in ("left_margin", "right_margin"):
    setattr(sec, m, Cm(1.5))
sec.top_margin = sec.bottom_margin = Cm(1.3)

st = doc.styles["Normal"]
st.font.name = "Arial"
st.element.rPr.rFonts.set(qn("w:eastAsia"), "MS Gothic")
st.font.size = Pt(10)
st.paragraph_format.space_after = Pt(0)

# footer: page number
fp = sec.footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
r = fp.add_run("Annotation experiment · page ")
r.font.size = Pt(8)
r.font.color.rgb = GREY
for kind, txt in (("begin", None), (None, "PAGE"), ("end", None)):
    run = fp.add_run()
    run.font.size = Pt(8)
    run.font.color.rgb = GREY
    if kind:
        e = OxmlElement("w:fldChar")
        e.set(qn("w:fldCharType"), kind)
    else:
        e = OxmlElement("w:instrText")
        e.set(qn("xml:space"), "preserve")
        e.text = txt
    run._r.append(e)


def para(text="", bold=False, size=10, align=None, italic=False, color=None, after=0, before=0):
    p = doc.add_paragraph()
    if align:
        p.alignment = align
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.space_before = Pt(before)
    if text:
        r = p.add_run(text)
        r.bold, r.italic = bold, italic
        r.font.size = Pt(size)
        if color:
            r.font.color.rgb = color
    return p


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear")
    s.set(qn("w:color"), "auto")
    s.set(qn("w:fill"), fill)
    tcPr.append(s)


def set_text(cell, text, bold=False, size=10, align=WD_ALIGN_PARAGRAPH.LEFT, italic=False, color=None):
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    p = cell.paragraphs[0]
    p.alignment = align
    r = p.add_run(text)
    r.bold, r.italic = bold, italic
    r.font.size = Pt(size)
    if color:
        r.font.color.rgb = color
    return p


def widths(table, cms):
    table.autofit = False
    tblPr = table._tbl.tblPr
    lay = OxmlElement("w:tblLayout")
    lay.set(qn("w:type"), "fixed")
    tblPr.append(lay)
    tw = OxmlElement("w:tblW")
    tw.set(qn("w:w"), str(int(sum(cms) * 567)))
    tw.set(qn("w:type"), "dxa")
    old = tblPr.find(qn("w:tblW"))
    if old is not None:
        tblPr.remove(old)
    tblPr.append(tw)
    for gc, w in zip(table._tbl.tblGrid.findall(qn("w:gridCol")), cms):
        gc.set(qn("w:w"), str(int(w * 567)))
    for row in table.rows:
        for tc in row._tr.findall(qn("w:tc")):
            span = tc.tcPr.find(qn("w:gridSpan")) if tc.tcPr is not None else None
            start = sum(int(t.tcPr.find(qn("w:gridSpan")).get(qn("w:val")))
                        if t.tcPr is not None and t.tcPr.find(qn("w:gridSpan")) is not None else 1
                        for t in row._tr.findall(qn("w:tc"))[:row._tr.findall(qn("w:tc")).index(tc)])
            n = int(span.get(qn("w:val"))) if span is not None else 1
            tcW = tc.get_or_add_tcPr().get_or_add_tcW()
            tcW.set(qn("w:w"), str(int(sum(cms[start:start + n]) * 567)))
            tcW.set(qn("w:type"), "dxa")


def repeat_header(row):
    trPr = row._tr.get_or_add_trPr()
    h = OxmlElement("w:tblHeader")
    h.set(qn("w:val"), "true")
    trPr.append(h)


def no_split(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def row_height(row, cm):
    trPr = row._tr.get_or_add_trPr()
    h = OxmlElement("w:trHeight")
    h.set(qn("w:val"), str(int(cm * 567)))
    h.set(qn("w:hRule"), "atLeast")
    trPr.append(h)


C = WD_ALIGN_PARAGRAPH.CENTER

# ------------------------------------------------------------- page 1: codebook
para("Annotation experiments", bold=True, size=16, align=C, after=2)
para("Online comments about a tourist spot (Fushimi Inari Taisha, Kyoto) · 20 comments · 3 annotators",
     size=10, align=C, color=GREY, after=10)

line = doc.add_paragraph()
line.paragraph_format.space_after = Pt(6)
for t, b in (("Group: ", True), ("________________     ", False), ("Annotator A: ", True), ("________________     ", False),
             ("Annotator B: ", True), ("________________     ", False), ("Annotator C: ", True), ("________________", False)):
    r = line.add_run(t)
    r.bold = b

para("Annotation labels", bold=True, size=12, before=6, after=4)
para("Topic (7 classes) — write the code", bold=True, size=10, after=3)
desc = {
    "SCN": ("views, gates, light, nature, mood", "The gates at sunset are magical."),
    "CRW": ("visitor numbers, tourist behaviour, locals, tourism policy", "Way too many people, impossible to walk."),
    "CUL": ("religion, symbols, rituals, history, manners", "Foxes are messengers of the god Inari."),
    "PRC": ("transport, timing, hours, cost, what to bring", "Take the JR to Inari station, 5 minutes."),
    "FDS": ("food, drinks, souvenirs, prices of shops", "Try the kitsune udon near the entrance!"),
    "VID": ("the video or the creator (editing, music, camera)", "Music in this video is too loud."),
    "OTH": ("spam, self-promotion, off-topic personal stories", "Check out my channel!!!"),
}
cb = doc.add_table(rows=1 + len(TOPICS), cols=4)
cb.style = "Table Grid"
cb.alignment = WD_TABLE_ALIGNMENT.CENTER
for j, h in enumerate(["Code", "Topic", "Use when the comment is mainly about…", "Example"]):
    set_text(cb.cell(0, j), h, bold=True, size=9.5)
    shade(cb.cell(0, j), HEAD)
for i, (code, name) in enumerate(TOPICS.items(), start=1):
    set_text(cb.cell(i, 0), code, bold=True, size=10, align=C)
    set_text(cb.cell(i, 1), name, size=9.5)
    set_text(cb.cell(i, 2), desc[code][0], size=9.5)
    set_text(cb.cell(i, 3), "“" + desc[code][1] + "”", size=9.5, italic=True, color=GREY)
widths(cb, [1.5, 5.5, 9.0, 10.7])

para("Sentiment (3 classes): Positive (+), Neutral (x), or Negative (−)", bold=True, size=10, before=8, after=2)
para("+  praise, joy, recommendation     x  facts, questions, tips, mixed feelings     −  complaint, disappointment, sarcasm",
     size=9.5, color=GREY, after=6)

para("Rules", bold=True, size=12, before=4, after=3)
for t in ["Work ALONE. Do not discuss your labels until all three annotators are finished.",
          "Give each comment exactly ONE topic: the main thing it talks about. If two topics fit, pick the one that dominates.",
          "Sarcasm counts by its intended meaning (“Great, another…” = −).",
          "For Japanese and Indonesian comments, use the English translation printed under the comment.",
          "Time limit: 10 minutes for 20 comments. Gut feeling is fine.",
          "Afterwards: fill the Agr. columns (F = all three agree, M = two agree, blank = all different), then the summary on the last page."]:
    p = doc.add_paragraph(style="List Number")
    p.paragraph_format.space_after = Pt(1)
    r = p.add_run(t)
    r.font.size = Pt(9.5)

doc.add_page_break()

# ------------------------------------------------------------- annotation table
para("Annotation table", bold=True, size=12, after=4)
cols = ["ID", "Text", "A", "B", "C", "Agr.", "A", "B", "C", "Agr.", "AI topic", "AI sent."]
W = [0.9, 11.4, 1.3, 1.3, 1.3, 1.2, 1.1, 1.1, 1.1, 1.2, 1.6, 1.6]
t = doc.add_table(rows=2, cols=len(cols))
t.style = "Table Grid"
t.alignment = WD_TABLE_ALIGNMENT.CENTER
# group header
g = t.rows[0].cells
for a, b, label in ((0, 0, "ID"), (1, 1, "Text"), (2, 5, "Topic (code)"), (6, 9, "Sentiment (+ / x / −)"),
                    (10, 11, "AI (Activity 2)")):
    m = g[a].merge(g[b]) if a != b else g[a]
    set_text(m, label, bold=True, size=9.5, align=C)
    shade(m, HEAD)
for j, h in enumerate(cols):
    c = t.rows[1].cells[j]
    if j in (0, 1):
        continue
    set_text(c, h, bold=True, size=9, align=C)
    shade(c, SHADE if j in (5, 9) else HEAD)
# merge ID/Text vertically
t.cell(0, 0).merge(t.cell(1, 0))
t.cell(0, 1).merge(t.cell(1, 1))
repeat_header(t.rows[0])
repeat_header(t.rows[1])

for k, it in enumerate(items, start=1):
    row = t.add_row()
    no_split(row)
    row_height(row, 1.05)
    c = row.cells
    set_text(c[0], str(k), size=10, align=C)
    p = set_text(c[1], "“" + it[1] + "”", size=9.5)
    if it[3]:
        r = p.add_run("\n" + it[3])
        r.italic = True
        r.font.size = Pt(8.5)
        r.font.color.rgb = GREY
    for j in (5, 9):
        shade(c[j], SHADE)
widths(t, W)

para("A, B, C = annotators. Agr.: F = full agreement (3/3), M = majority (2/3), blank = no agreement.",
     size=8.5, italic=True, color=GREY, before=4)

# ------------------------------------------------------------- summary
doc.add_page_break()
para("Summary", bold=True, size=12, after=6)
s = doc.add_table(rows=6, cols=3)
s.style = "Table Grid"
s.alignment = WD_TABLE_ALIGNMENT.CENTER
for j, h in enumerate(["", "Topic", "Sentiment"]):
    set_text(s.cell(0, j), h, bold=True, align=C)
    shade(s.cell(0, j), HEAD)
rows = [("Full agreement (F)", "____ / 20  =  ____ %"),
        ("Majority voting (F + M)", "____ / 20  =  ____ %"),
        ("No agreement", "____ / 20  =  ____ %"),
        ("Fleiss’ κ (from the spreadsheet)", "κ = ________"),
        ("Human majority = AI label", "____ / 20  =  ____ %")]
for i, (lab, blank) in enumerate(rows, start=1):
    set_text(s.cell(i, 0), lab, bold=True)
    set_text(s.cell(i, 1), blank, align=C)
    set_text(s.cell(i, 2), blank, align=C)
    row_height(s.rows[i], 1.0)
widths(s, [8.0, 7.0, 7.0])

para("Discussion", bold=True, size=12, before=14, after=4)
for q in ["Which comment did your group disagree on most? Why?",
          "Was topic or sentiment harder to agree on? Why?",
          "Which codebook rule would you add or change to fix one disagreement?",
          "Where did the AI disagree with your majority label? Who was right — or is it genuinely ambiguous?"]:
    para(q, size=10, after=2)
    for _ in range(2):
        para("_" * 120, size=10, color=GREY, after=4)

doc.core_properties.title = "Annotation experiments"
doc.save(OUT)
print("saved", OUT)
