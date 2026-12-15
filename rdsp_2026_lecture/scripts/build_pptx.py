"""Build the lecture deck as .pptx on the Ritsumeikan (RDSP 2025) template.

Usage:
  python scripts/build_pptx.py TEMPLATE.pptx OUT.pptx

The template's slides are removed; its master, layouts, logo and theme are kept.
Speaker notes are read from deck_source/slides/<id>.html (<aside> text).
"""
import copy
import html
import os
import re
import sys

from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "deck_source")
FIG = os.path.join(SRC, "figures")

MAROON = RGBColor(0xA9, 0x36, 0x3A)
DEEP = RGBColor(0x99, 0x00, 0x00)
INK = RGBColor(0x22, 0x22, 0x22)
SOFT = RGBColor(0x59, 0x59, 0x59)
TINT = RGBColor(0xF7, 0xE8, 0xE8)
GREY = RGBColor(0xF2, 0xF2, 0xF2)
NAVY = RGBColor(0x1F, 0x49, 0x7D)
NAVY_T = RGBColor(0xE3, 0xEA, 0xF4)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
CODE_BG = RGBColor(0x2B, 0x2B, 0x2B)

L_TITLE, L_CONTENT, L_TITLE_ONLY = 0, 1, 5

tpl, out = sys.argv[1], sys.argv[2]
prs = Presentation(tpl)

# ---- remove the template's own slides (keep masters/layouts/theme)
sldIdLst = prs.slides._sldIdLst
for sldId in list(sldIdLst):
    prs.part.drop_rel(sldId.rId)
    sldIdLst.remove(sldId)


# ---- notes from the HTML deck
def notes_for(sid):
    p = os.path.join(SRC, "slides", f"{sid}.html")
    if not os.path.exists(p):
        return ""
    m = re.search(r"<aside>(.*?)</aside>", open(p, encoding="utf-8").read(), re.S)
    return html.unescape(re.sub(r"<[^>]+>", "", m.group(1))).strip() if m else ""


# ---- helpers
def add_slide(layout, title=None, sid=None, lede=None):
    s = prs.slides.add_slide(prs.slide_layouts[layout])
    lay = prs.slide_layouts[layout]
    for ph in lay.placeholders:  # slide number like the template's slides
        if ph.placeholder_format.idx == 10:
            sp = s.shapes.clone_placeholder(ph)
    for shp in s.placeholders:
        if shp.placeholder_format.idx == 10:
            p = shp.text_frame.paragraphs[0]
            fld = etree.SubElement(p._p, qn("a:fld"), id="{B6F15528-21DE-4FAA-801E-634DDDAF4B2B}", type="slidenum")
            etree.SubElement(fld, qn("a:rPr"), lang="en-US")
            t = etree.SubElement(fld, qn("a:t"))
            t.text = str(len(prs.slides))
    if title is not None and layout != L_TITLE:
        tf = s.shapes.title.text_frame
        tf.text = title
        r = tf.paragraphs[0].runs[0]
        r.font.size = Pt(30 if len(title) <= 34 else 26)
        r.font.color.rgb = MAROON
    if lede:
        text(s, 1.69, 1.02, 7.84, 0.45, lede, size=15, color=SOFT, italic=True, align=PP_ALIGN.CENTER)
    if sid:
        n = notes_for(sid)
        if n:
            s.notes_slide.notes_text_frame.text = n
    return s


def _runs(p, txt, size, color, bold=False, italic=False, font=None):
    # **bold** markup inside a paragraph
    parts = re.split(r"(\*\*.+?\*\*)", txt)
    for part in parts:
        if not part:
            continue
        r = p.add_run()
        b = part.startswith("**") and part.endswith("**")
        r.text = part[2:-2] if b else part
        f = r.font
        f.size = Pt(size)
        f.bold = bold or b
        f.italic = italic
        if color is not None:
            f.color.rgb = color
        if font:
            f.name = font


def text(slide, x, y, w, h, paras, size=16, color=INK, bold=False, italic=False,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, font=None, space=4, bullets=False, name=None):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, Inches(0.04))
    if isinstance(paras, str):
        paras = [paras]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space)
        if bullets:
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", "228600")
            pPr.set("indent", "-228600")
            bu = etree.SubElement(pPr, qn("a:buFont"), typeface="Arial")
            ch = etree.SubElement(pPr, qn("a:buChar"), char="•")
        _runs(p, para, size, color, bold, italic, font)
    return tb


def box(slide, x, y, w, h, fill=GREY, line=None, rounded=True, name=None):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
                                 Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        shp.adjustments[0] = 0.08
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line:
        shp.line.color.rgb = line
        shp.line.width = Pt(1)
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    if name:
        shp.name = name
    shp.text_frame.text = ""
    return shp


def card(slide, x, y, w, h, head=None, body=None, fill=GREY, head_color=MAROON, size=14,
         head_size=16, body_color=INK, name=None):
    box(slide, x, y, w, h, fill=fill, name=name)
    paras, yy = [], y + 0.1
    if head:
        text(slide, x + 0.12, yy, w - 0.24, 0.4, head, size=head_size, color=head_color, bold=True)
        yy += 0.36 if head_size <= 16 else 0.5
    if body:
        text(slide, x + 0.12, yy, w - 0.24, h - (yy - y) - 0.08, body, size=size, color=body_color)


def pill(slide, x, y, w, label, fill=MAROON, color=WHITE, size=12):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(0.3))
    shp.adjustments[0] = 0.5
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.fill.background()
    shp.shadow.inherit = False
    tf = shp.text_frame
    tf.margin_top = tf.margin_bottom = Inches(0)
    tf.text = label
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.runs[0]
    r.font.size = Pt(size)
    r.font.bold = True
    r.font.color.rgb = color
    return shp


def big(slide, x, y, w, num, label, color=MAROON, size=40, label_size=13, align=PP_ALIGN.LEFT):
    text(slide, x, y, w, 0.75, num, size=size, color=color, bold=True, align=align)
    text(slide, x, y + (0.62 if size <= 40 else 0.95), w, 0.7, label, size=label_size, color=SOFT, align=align)


def table(slide, rows, x, y, w, widths, size=13, head_fill=MAROON, row_fills=None, row_h=0.34):
    nr, nc = len(rows), len(rows[0])
    gt = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    tbl = gt.table
    tblPr = tbl._tbl.tblPr
    style = tblPr.find(qn("a:tableStyleId"))
    if style is not None:
        style.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"  # No Style, Table Grid
    tbl.first_row = True
    tbl.horz_banding = False
    for j, wd in enumerate(widths):
        tbl.columns[j].width = Inches(w * wd)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = tbl.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.06)
            c.margin_top = c.margin_bottom = Inches(0.03)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = c.text_frame
            tf.word_wrap = True
            tf.text = ""
            p = tf.paragraphs[0]
            _runs(p, str(val), size, WHITE if i == 0 else INK, bold=(i == 0))
            c.fill.solid()
            if i == 0:
                c.fill.fore_color.rgb = head_fill
            elif row_fills and row_fills.get(i):
                c.fill.fore_color.rgb = row_fills[i]
            else:
                c.fill.fore_color.rgb = WHITE if i % 2 else RGBColor(0xFA, 0xF7, 0xF7)
    return gt


def image(slide, path, x, y, w, h, alt=""):
    from PIL import Image
    iw, ih = Image.open(path).size
    r = min(w / iw, h / ih)
    pw, ph = iw * r, ih * r
    pic = slide.shapes.add_picture(path, Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))
    pic._element.nvPicPr.cNvPr.set("descr", alt)
    return pic


def arrow(slide, x, y, w=0.35, h=0.3):
    a = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    a.fill.solid()
    a.fill.fore_color.rgb = MAROON
    a.line.fill.background()
    a.shadow.inherit = False


def code(slide, x, y, w, h, txt, size=11):
    box(slide, x, y, w, h, fill=CODE_BG, rounded=True)
    text(slide, x + 0.12, y + 0.08, w - 0.24, h - 0.16, txt.split("\n"), size=size,
         color=RGBColor(0xF0, 0xEC, 0xE6), font="Courier New", space=0)


def style_chart(ch, max_v=None, fmt='0'):
    ch.has_legend = False
    ch.has_title = False
    ch.font.size = Pt(12)
    ch.font.name = "Calibri"
    va = ch.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor(0xDD, 0xDD, 0xDD)
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(11)
    va.tick_labels.font.color.rgb = SOFT
    if max_v:
        va.maximum_scale = max_v
    va.minimum_scale = 0
    ca = ch.category_axis
    ca.tick_labels.font.size = Pt(12)
    ca.tick_labels.font.color.rgb = INK
    ca.format.line.color.rgb = RGBColor(0xBB, 0xBB, 0xBB)
    pl = ch.plots[0]
    pl.gap_width = 60
    pl.has_data_labels = True
    dl = pl.data_labels
    dl.font.size = Pt(12)
    dl.font.bold = True
    dl.number_format = fmt
    dl.number_format_is_linked = False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END


# =========================================================== slides
# 1 cover
s = prs.slides.add_slide(prs.slide_layouts[L_TITLE])
s.shapes.title.text = "Natural Language Processing in the Age of Generative AI"
r = s.shapes.title.text_frame.paragraphs[0].runs[0]
r.font.size = Pt(34)
r.font.color.rgb = DEEP
st = s.placeholders[1].text_frame
st.text = ""
lines = [("From classic text mining to large language models:", 18, SOFT, False),
         ("concepts, research and hands-on practice", 18, SOFT, False),
         ("", 10, INK, False),
         ("Valentinus Roby HANANTO", 24, INK, True),
         ("", 8, INK, False),
         ("[Date] 2026", 14, INK, False),
         ("College of Information Science and Engineering", 14, INK, False),
         ("Ritsumeikan University", 14, INK, False)]
for i, (t, sz, col, b) in enumerate(lines):
    p = st.paragraphs[0] if i == 0 else st.add_paragraph()
    p.alignment = PP_ALIGN.CENTER
    if t:
        _runs(p, t, sz, col, bold=b)
s.notes_slide.notes_text_frame.text = notes_for("cover")

# 2 hook
s = add_slide(L_TITLE_ONLY, "Who Reads All This Text?", "hook",
              "People write millions of reviews, posts and comments every day.")
qs = [("Positive or negative?", "“Battery lasts two days, but the camera is a real disappointment.”", None),
      ("What is meant?", "“Great, another update that breaks everything 🙄”", None),
      ("What is it about?", "外国人観光客が多すぎて、地元の参拝客がゆっくりお参りできないのが残念。",
       "“Too many foreign tourists — a shame local worshippers can’t pray in peace.”")]
for i, (tag, q, gloss) in enumerate(qs):
    x = 0.5 + i * 3.05
    box(s, x, 1.75, 2.85, 3.3, fill=GREY)
    pill(s, x + 0.15, 1.9, 2.1, tag)
    paras = [q] + ([gloss] if gloss else [])
    text(s, x + 0.15, 2.35, 2.55, 2.6, [q], size=16, color=INK)
    if gloss:
        text(s, x + 0.15, 3.85, 2.55, 1.1, gloss, size=12, color=SOFT, italic=True)
text(s, 0.5, 5.4, 9.0, 1.0, "Understanding text at scale needs machines — and even two humans do not always agree on what a sentence means.",
     size=18, color=INK)

# 3 agenda
s = add_slide(L_TITLE_ONLY, "Plan for Today", "agenda", "90 minutes · two hands-on activities")
rows = [["Min.", "Part", "You will…"],
        ["0–5", "Opening", "see the problem"],
        ["5–18", "1 · Foundations of NLP and text mining", "learn the classic pipeline"],
        ["18–31", "2 · Research: annotation and summarization", "see how humans evaluate NLP systems"],
        ["31–38", "3 · Generative AI and large language models", "learn what LLMs are and what changed"],
        ["38–56", "Activity 1 · Human annotation", "label 20 texts, measure agreement"],
        ["56–76", "Activity 2 · AI annotation", "prompt an LLM, compare with humans"],
        ["76–90", "Insight, limits, research ideas, Q&A", "turn labels into decisions"]]
table(s, rows, 0.5, 1.75, 9.0, [0.1, 0.5, 0.4], size=14, row_h=0.5, row_fills={5: TINT, 6: NAVY_T})

# 4 nlp-def
s = add_slide(L_TITLE_ONLY, "NLP and Text Mining", "nlp-def", "Two names for one goal: making text measurable")
card(s, 0.5, 1.75, 4.4, 2.0, "Natural Language Processing (NLP)",
     "A subfield of AI on how computers process and generate human language.", size=16)
card(s, 5.1, 1.75, 4.4, 2.0, "Text Mining",
     "Deriving useful, structured information from unstructured text.", size=16)
for i, (n, l) in enumerate([("Volume", "Reviews, comments, news and posts grow faster than anyone can read."),
                            ("Decisions", "Offices, shops and platforms act on what people write."),
                            ("Labels", "Most applications start by classifying texts into categories.")]):
    big(s, 0.5 + i * 3.05, 4.2, 2.85, n, l, size=30, label_size=14)

# 5 nlp-history
s = add_slide(L_TITLE_ONLY, "Seventy Years of NLP", "nlp-history",
              "Each era moved work from people writing rules to models learning from data")
eras = [("1950s–80s", "Rules", "hand-written grammars and dictionaries; ELIZA (1966)"),
        ("1990s–2000s", "Statistics", "n-grams, Naive Bayes, SVM; topic models such as LDA (2003)"),
        ("2013", "Embeddings", "Word2Vec, GloVe: words become vectors that carry meaning"),
        ("2017–2020", "Transformers", "attention; BERT, GPT, T5: pretrain once, fine-tune per task"),
        ("2022–", "Generative AI", "ChatGPT, Claude, Gemini: one model, many tasks, plain-language prompts")]
for i, (yr, name, d) in enumerate(eras):
    y = 1.75 + i * 0.95
    box(s, 0.5, y, 9.0, 0.8, fill=TINT if i == 4 else GREY)
    text(s, 0.65, y + 0.2, 1.6, 0.45, yr, size=16, color=MAROON, bold=True)
    text(s, 2.3, y + 0.2, 1.9, 0.45, name, size=17, color=INK, bold=True)
    text(s, 4.2, y + 0.12, 5.2, 0.6, d, size=14, color=SOFT, anchor=MSO_ANCHOR.MIDDLE)

# 6 pipeline
s = add_slide(L_TITLE_ONLY, "The Classic Text-Mining Pipeline", "pipeline", "Every step needed code — and step 4 needed people")
steps = [("Collect", "scrape reviews or comments into a table"), ("Preprocess", "clean, tokenize, stopwords, lemmatize"),
         ("Represent", "BoW, TF-IDF, word embeddings"), ("Annotate", "humans assign labels to a training set"),
         ("Model", "Naive Bayes, SVM, CNN, transformers, LDA"), ("Use", "classify, segment, summarize, report")]
for i, (h, d) in enumerate(steps):
    x = 0.5 + (i % 3) * 3.05
    y = 1.75 + (i // 3) * 1.75
    fill = TINT if i == 3 else GREY
    box(s, x, y, 2.85, 1.55, fill=fill)
    text(s, x + 0.15, y + 0.08, 0.6, 0.6, str(i + 1), size=30, color=MAROON, bold=True)
    text(s, x + 0.7, y + 0.18, 2.1, 0.4, h, size=18, color=INK, bold=True)
    text(s, x + 0.15, y + 0.75, 2.6, 0.75, d, size=14, color=SOFT)
card(s, 0.5, 5.4, 9.0, 0.9, None, "**Toolbox (2025 lecture):** Python · NLTK · spaCy · scikit-learn · Hugging Face Transformers",
     fill=NAVY_T, size=15)

# 7 preprocess
s = add_slide(L_TITLE_ONLY, "Preprocessing on One Comment", "preprocess")
box(s, 0.5, 1.2, 9.0, 0.6, fill=GREY)
text(s, 0.65, 1.27, 8.7, 0.5, "“The rows of gates feel like walking through a tunnel of fire. Absolutely breathtaking!!”",
     size=15, italic=True)
rows = [["Step", "Result"],
        ["Normalize", "the rows of gates feel like walking through a tunnel of fire absolutely breathtaking"],
        ["Tokenize", "[the, rows, of, gates, feel, like, walking, …]"],
        ["Stopwords out", "[rows, gates, feel, walking, tunnel, fire, absolutely, breathtaking]"],
        ["Lemmatize", "[row, gate, feel, walk, tunnel, fire, absolutely, breathtaking]"],
        ["Bag of words", "{gate: 1, tunnel: 1, fire: 1, …} — word order is lost"],
        ["TF-IDF", "“tunnel”, “fire” score high (rare); “gate” lower (common)"]]
table(s, rows, 0.5, 2.0, 9.0, [0.22, 0.78], size=13, row_h=0.5)
text(s, 0.5, 5.75, 9.0, 0.5, "“Fire” is a metaphor here: bag-of-words cannot see that; context-aware models can.", size=14, color=SOFT)

# 8 bottleneck
s = add_slide(L_TITLE_ONLY, "Annotation Is the Bottleneck", "bottleneck")
card(s, 0.5, 1.4, 4.4, 2.6, "Manual annotation",
     ["• experts read and label every text", "• slow and expensive", "• unreliable when a text has several topics"],
     fill=TINT, size=16)
card(s, 5.1, 1.4, 4.4, 2.6, "Automatic classification",
     ["• a model trained on labelled data", "• fast, cheap per text", "• low precision on multi-topic texts (semantic noise)"],
     fill=NAVY_T, head_color=NAVY, size=16)
text(s, 0.5, 4.4, 9.0, 1.2, "Both routes start with the same question: **who decides the labels, and how do we know they are right?**",
     size=20)

# 9 lda
s = add_slide(L_TITLE_ONLY, "Topic Modeling with LDA", "lda", "Letting the data propose the labels")
text(s, 0.5, 1.75, 4.6, 3.5, ["LDA (Latent Dirichlet Allocation) is a generative probabilistic model:",
                              "a **document** is a mixture of topics", "a **topic** is a distribution over words",
                              "each **word** is drawn from one topic",
                              "The number of topics is chosen by experiment (coherence scores); humans then name each topic."],
     size=16, space=8)
card(s, 5.3, 1.75, 4.2, 1.15, "Topic 6 → “Beach”", "sea · wave · coast · beauty · white sand", size=14)
card(s, 5.3, 3.05, 4.2, 1.15, "Topic 1 → “Historical sites”", "museum · building · palace · dutch · old", size=14)
card(s, 5.3, 4.35, 4.2, 1.15, "One review", "Beach 0.32 · Natural place 0.25 · Things to buy 0.15 · …",
     fill=TINT, size=14)

# 10 study1
s = add_slide(L_TITLE_ONLY, "Study 1: Automated Annotation", "study1")
text(s, 1.69, 1.02, 7.84, 0.8, "A text segmentation approach for automated annotation of online customer reviews, based on topic modeling (Hananto et al., 2022, Applied Sciences)",
     size=15, color=SOFT, italic=True)
card(s, 0.5, 2.15, 4.4, 2.6, "Challenges",
     "Expert labelling is slow and expensive. Reviews are semantically noisy and often contain several topic-specific parts.", size=16)
card(s, 5.1, 2.15, 4.4, 2.6, "Research tasks",
     "Build models and algorithms for multi-topic text classification, and test them for automatic annotation of online reviews.", size=16)
text(s, 0.5, 5.1, 9.0, 0.8, "Core idea: cut a multi-topic text into segments first, then label each segment.", size=18, bold=True, color=MAROON)

# 11 framework
s = add_slide(L_TITLE_ONLY, "Study 1: Proposed Framework", "framework")
image(s, os.path.join(FIG, "framework.png"), 0.5, 1.15, 9.0, 4.95,
      "Framework: data crawling, topic model development, text segmentation with TopicDiff-LDA, classifier development, deployment")
for i, (h, d) in enumerate([("1 · Topic model", "humans only name the topics"),
                            ("2 · Segmentation", "TopicDiff-LDA splits each review"),
                            ("3 · Classifier", "trained on a “bronze standard”")]):
    x = 0.5 + i * 3.05
    box(s, x, 6.2, 2.85, 0.6, fill=TINT if i == 0 else GREY)
    text(s, x + 0.1, 6.24, 2.7, 0.55, f"**{h}** — {d}", size=11, anchor=MSO_ANCHOR.MIDDLE)

# 12 segment
s = add_slide(L_TITLE_ONLY, "TopicDiff-LDA", "segment", "Cut where the topic changes")
image(s, os.path.join(FIG, "topicdiff_window.png"), 0.5, 1.7, 9.0, 1.7, "Sliding boundary b over sentences s1 to sn")
for i, (h, d) in enumerate([("Slide a boundary", "Move a candidate boundary b sentence by sentence through the review."),
                            ("Compare topics", "Infer LDA topic distributions left and right of b; measure the difference."),
                            ("Cut and label", "Split where the difference peaks; give each segment its top topic.")]):
    card(s, 0.5 + i * 3.05, 3.75, 2.85, 2.3, h, d, size=15)

# 13 knowledge
s = add_slide(L_TITLE_ONLY, "A Tourism Knowledge Model", "knowledge", "Nine topics found by LDA; a human only gave the names")
topics9 = [("Historical sites", "museum, building, palace, dutch, old"), ("Protected area", "forest, animal, species, plant, conservation"),
           ("Natural place", "cave, location, district, road, hill"), ("Temple", "statue, stone, wall, king, base"),
           ("Mountain", "mount, crater, sea level, high, peak"), ("Beach", "sea, wave, coast, beauty, white sand"),
           ("General information", "park, travel, tour, facility, activity"), ("Things to buy", "market, batik, food, product, fruit"),
           ("Cultural heritage", "traditional, dance, ceremony, day, culture")]
for i, (h, d) in enumerate(topics9):
    card(s, 0.5 + (i % 3) * 3.05, 1.75 + (i // 3) * 1.5, 2.85, 1.3, h, d, size=13)

# 14 watudodol
s = add_slide(L_TITLE_ONLY, "One Text, One Label — or Three?", "watudodol",
              "Watu Dodol, Banyuwangi (East Java): a 14-sentence tourism description")
box(s, 0.5, 1.75, 3.0, 3.9, fill=GREY)
pill(s, 0.65, 1.9, 1.6, "Baseline LDA", fill=SOFT)
text(s, 0.65, 2.35, 2.7, 0.5, "Beach (0.32)", size=22, bold=True)
text(s, 0.65, 2.95, 2.7, 2.6, "The whole text gets one label; natural place (0.25), things to buy (0.15) and culture (0.13) are lost.",
     size=14, color=SOFT)
pill(s, 3.75, 1.75, 1.8, "TopicDiff-LDA")
segs = [("Natural place (0.54)", "location, distance, panoramic ocean, view of the Bali strait"),
        ("Things to buy (0.34)", "culinary activities, shell souvenirs, the Gandrung statue"),
        ("Historical sites (0.33)", "legend of the rock, Japanese occupation in WWII")]
for i, (h, d) in enumerate(segs):
    card(s, 3.75, 2.2 + i * 1.18, 5.75, 1.05, h, d, fill=TINT, size=14)

# 15 kappa
s = add_slide(L_TITLE_ONLY, "Key Result of Study 1", "kappa",
              "The machine agreed with humans as well as humans agreed with each other")
box(s, 0.5, 1.75, 9.0, 2.3, fill=TINT)
big(s, 0.9, 2.0, 4.0, "0.615", "Cohen’s κ, TopicDiff-LDA vs. humans", size=66, label_size=16)
big(s, 5.2, 2.0, 4.0, "0.609", "Cohen’s κ, human vs. human", size=66, label_size=16, color=NAVY)
text(s, 0.5, 4.4, 9.0, 1.0, "Both are “substantial” agreement. Human work shrank to naming the topics; the output is a usable bronze-standard training set.",
     size=17)

# 16 study2
s = add_slide(L_TITLE_ONLY, "Study 2: Segment, Then Summarize", "study2")
text(s, 1.69, 1.02, 7.84, 0.45, "Hananto, Santoso & Nurcahyawati · Transformer-based text segmentation for Indonesian · ICACS 2025",
     size=13, color=SOFT, italic=True, align=PP_ALIGN.CENTER)
image(s, os.path.join(FIG, "segmentation_summarization_system.png"), 0.4, 1.55, 6.0, 3.9,
      "System: preprocessing, segmentation methods, evaluation, segmented text passed with a pre-trained language model to summarization and user evaluation")
card(s, 6.6, 1.6, 2.9, 1.25, "Data", "60,798 Indonesian Wikipedia articles; section headings = gold boundaries", size=12)
card(s, 6.6, 2.95, 2.9, 1.25, "Benchmark", "10 methods. Best: Congen-IndoBERT, Pk 0.30 (TextTiling 0.47)", size=12)
card(s, 6.6, 4.3, 2.9, 1.25, "Downstream + people", "segments → BRIO summarizer → humans judge the summaries",
     fill=TINT, size=12)
text(s, 0.5, 5.75, 9.0, 0.8, "Long documents exceed summarizer input limits: cut them into coherent segments, summarize each, and let people judge the result.",
     size=15)

# 17 study2-eval
s = add_slide(L_TITLE_ONLY, "Study 2: Humans Judged the Summaries", "study2-eval")
big(s, 0.5, 1.2, 2.8, "3", "expert annotators, ranking independently", size=36, label_size=13)
big(s, 0.5, 2.55, 2.8, "30 × 4", "articles × summary versions, ranked on informativeness, coherence and conciseness",
    size=36, label_size=13)
box(s, 0.4, 4.05, 2.95, 1.75, fill=TINT)
big(s, 0.5, 4.1, 2.8, "W = 0.547", "Kendall’s W: moderate-to-strong agreement (p < 0.001)", size=30, label_size=13)
rows = [["Input to the summarizer", "Avg. rank", "Better than"],
        ["A · whole article (truncated)", "3.38", "—"],
        ["B · fixed-size chunks", "2.54", "—"],
        ["C · transformer segments", "**1.92 (best)**", "A"],
        ["D · gold Wikipedia sections", "2.16", "A"]]
table(s, rows, 3.6, 1.25, 5.9, [0.56, 0.22, 0.22], size=13, row_h=0.42, row_fills={3: TINT})
image(s, os.path.join(FIG, "human_eval_cd_diagram.png"), 3.6, 3.55, 5.9, 1.3,
      "Critical difference diagram: Set C 1.92, D 2.16, B 2.54 not significantly different; A 3.38 separate")
text(s, 3.6, 4.95, 5.9, 0.6, "Friedman p < 0.001; Nemenyi critical difference 0.86. Lower rank = better.", size=12, color=SOFT)
text(s, 0.5, 6.0, 9.0, 0.7, "No gold Indonesian summaries → no ROUGE/BERTScore. **Human judgement was the gold standard.**", size=15)

# 18 llm-basics
s = add_slide(L_TITLE_ONLY, "What Is a Large Language Model?", "llm-basics")
for i, (h, d) in enumerate([("Pretraining", "Predict the next word from trillions of words. Grammar, facts and style emerge from this one task."),
                            ("Instruction tuning", "Training on examples and human feedback teaches the model to follow instructions."),
                            ("Prompting", "Describe the task in plain language. Zero-shot: no examples. Few-shot: a handful in the prompt.")]):
    x = 0.5 + i * 3.05
    box(s, x, 1.4, 2.85, 3.6, fill=GREY)
    text(s, x + 0.15, 1.5, 0.8, 0.7, str(i + 1), size=36, color=MAROON, bold=True)
    text(s, x + 0.15, 2.25, 2.6, 0.45, h, size=18, bold=True)
    text(s, x + 0.15, 2.75, 2.6, 2.2, d, size=14, color=SOFT)
text(s, 0.5, 5.35, 9.0, 1.0, "An LLM generates the most **plausible** continuation — not a verified fact. That is both its power and its main risk.",
     size=18)

# 19 llm-tasks
s = add_slide(L_TITLE_ONLY, "One Model, Many NLP Tasks", "llm-tasks")
tasks = [("Classification", "sentiment, topic, intent, spam"), ("Information extraction", "names, places, dates, prices"),
         ("Summarization", "reports, news, meeting notes, reviews"), ("Translation", "including low-resource and mixed-language text"),
         ("Question answering", "over your own documents (RAG)"), ("Generation & rewriting", "drafting, paraphrasing, simplifying")]
for i, (h, d) in enumerate(tasks):
    card(s, 0.5 + (i % 3) * 3.05, 1.4 + (i // 3) * 1.55, 2.85, 1.35, h, d, size=13, fill=TINT if i == 0 else GREY)
card(s, 0.5, 4.75, 9.0, 1.2, None,
     "Before 2022 each task usually needed its own labelled dataset and model. Now one general model can attempt all of them — but someone still has to **check the results**.",
     fill=NAVY_T, size=15)

# 20 then-now
s = add_slide(L_TITLE_ONLY, "Classic NLP vs. Generative AI", "then-now", "Same task, new workflow")
rows = [["Step", "Classic NLP", "With an LLM"],
        ["Preprocessing", "language-specific pipelines", "raw text, any language"],
        ["Labels", "topic model proposes, humans name", "humans write a codebook"],
        ["Classifying", "train on labelled data", "zero- or few-shot prompt"],
        ["Multi-topic", "segmentation algorithm", "ask for primary + secondary"],
        ["Explanation", "topic–word probabilities", "a reason in plain language"],
        ["Main risk", "noisy topics, short texts", "hallucination, inconsistency, bias"]]
table(s, rows, 0.5, 1.75, 9.0, [0.2, 0.4, 0.4], size=14, row_h=0.5)
text(s, 0.5, 5.5, 9.0, 0.9, "What did **not** change: someone must define the labels and check them against human judgement.", size=17)

# 21 case
s = add_slide(L_TITLE_ONLY, "Hands-on Example: Practice Data", "case", "Online comments about a tourist spot")
text(s, 0.5, 1.75, 5.6, 4.5, ["Any text collection works: product reviews, survey answers, news, social media. Today: comments under a travel video about **Fushimi Inari Taisha**, Kyoto.",
                              "**Question:** what do people praise, what do they complain about, and what should be done?",
                              "An illustrative set of 60 comments composed for teaching, modelled on real comments. Swap in your own data with collect_youtube_comments.py."],
     size=16, space=12)
for i, (n, l) in enumerate([("60", "comments, no usernames"), ("EN · JA · ID", "50 English, 4 Japanese, 6 Indonesian"),
                            ("20", "for you to annotate by hand")]):
    box(s, 6.4, 1.75 + i * 1.45, 3.1, 1.3, fill=GREY)
    big(s, 6.55, 1.8 + i * 1.45, 2.9, n, l, size=26 if i == 1 else 30, label_size=12)

# 22 codebook
s = add_slide(L_TITLE_ONLY, "The Codebook", "codebook", "Seven topics, three sentiments — the same for humans and AI")
rows = [["Code", "Topic", "Use when the comment is mainly about…"],
        ["SCN", "Scenery & atmosphere", "views, gates, light, nature, mood"],
        ["CRW", "Crowds & overtourism", "visitor numbers, tourist behaviour, locals, policy"],
        ["CUL", "Culture, history & etiquette", "religion, symbols, rituals, manners"],
        ["PRC", "Practical tips & access", "transport, timing, hours, cost, what to bring"],
        ["FDS", "Food & shopping", "food, drinks, souvenirs, shop prices"],
        ["VID", "About the video / creator", "editing, music, camera, content"],
        ["OTH", "Other", "spam, self-promotion, off-topic personal stories"]]
table(s, rows, 0.5, 1.7, 9.0, [0.1, 0.33, 0.57], size=13, row_h=0.46)
text(s, 0.5, 5.6, 9.0, 0.7, "Sentiment: **POS** · **NEU** (facts, questions, tips, mixed) · **NEG** (complaints, sarcasm). One primary topic per comment.",
     size=14)

# 23 act1
s = add_slide(L_TITLE_ONLY, "Activity 1: Be the Annotators", "act1", "18 minutes · annotation_worksheet.xlsx (Excel or Google Sheets)")
acts = [("Team up", "groups of 3: annotators A1, A2, A3"), ("Label alone", "20 comments: one topic + one sentiment each. No talking."),
        ("Enter labels", "sheet 2_Annotate, columns A1–A3"), ("Read agreement", "sheet 3_Agreement: % agree and Fleiss’ κ"),
        ("Discuss", "which comments split you, and why?")]
for i, (h, d) in enumerate(acts):
    y = 1.7 + i * 0.78
    box(s, 0.5, y, 9.0, 0.66, fill=TINT if i == 1 else GREY)
    text(s, 0.65, y + 0.08, 0.5, 0.5, str(i + 1), size=22, color=MAROON, bold=True)
    text(s, 1.2, y + 0.13, 2.4, 0.45, h, size=17, bold=True)
    text(s, 3.6, y + 0.13, 5.8, 0.45, d, size=15, color=SOFT)
pill(s, 0.5, 5.75, 2.0, "10 min labelling")
pill(s, 2.7, 5.75, 2.0, "4 min agreement", fill=NAVY)
pill(s, 4.9, 5.75, 2.0, "4 min discussion", fill=SOFT)

# 24 tricky
s = add_slide(L_TITLE_ONLY, "Three Comments That Split the Room", "tricky")
tr = [("Sarcasm", MAROON, "“Great, another ‘hidden gem’ video that will bring 10,000 more people tomorrow 🙄”", None, "POS or NEG? CRW or VID?"),
      ("Two topics", NAVY, "“Lebih baik datang pagi-pagi, siang hari ramai sekali dan susah jalan.”",
       "Better come early; at midday it’s very crowded and hard to walk.", "a tip (PRC) or a complaint (CRW)?"),
      ("Cultural knowledge", SOFT, "“Bought a small fox ema to write my wish on. Such a nice souvenir and only 500 yen.”", None,
       "shopping (FDS) or ritual (CUL)?")]
for i, (tag, col, q, g, ask) in enumerate(tr):
    x = 0.5 + i * 3.05
    box(s, x, 1.4, 2.85, 4.6, fill=GREY)
    pill(s, x + 0.15, 1.55, 2.0, tag, fill=col)
    text(s, x + 0.15, 2.0, 2.55, 2.2, q, size=15)
    if g:
        text(s, x + 0.15, 3.55, 2.55, 1.0, g, size=12, color=SOFT, italic=True)
    text(s, x + 0.15, 4.95, 2.55, 0.9, ask, size=14, color=MAROON, bold=True)

# 25 agreement
s = add_slide(L_TITLE_ONLY, "Agreement Beyond Chance: Kappa", "agreement")
box(s, 0.5, 1.4, 5.0, 1.2, fill=TINT)
text(s, 0.5, 1.55, 5.0, 0.9, "κ = (Pₒ − Pₑ) / (1 − Pₑ)", size=32, bold=True, align=PP_ALIGN.CENTER, color=DEEP)
text(s, 0.5, 2.8, 5.0, 3.3, ["**Pₒ** observed agreement · **Pₑ** agreement expected by chance",
                             "Cohen’s κ: 2 annotators. Fleiss’ κ: 3 or more (your worksheet).",
                             "Raw “% agree” looks better than it is: with 3 labels, random guessing already agrees often."],
     size=15, space=10)
rows = [["κ", "Agreement"], ["< 0.00", "poor"], ["0.00–0.20", "slight"], ["0.21–0.40", "fair"],
        ["0.41–0.60", "moderate"], ["0.61–0.80", "substantial ← Study 1"], ["0.81–1.00", "almost perfect"]]
table(s, rows, 5.8, 1.4, 3.7, [0.4, 0.6], size=13, row_h=0.45, row_fills={5: TINT})
text(s, 5.8, 4.7, 3.7, 0.4, "Landis & Koch (1977)", size=11, color=SOFT)

# 26 class-results
s = add_slide(L_TITLE_ONLY, "How Much Did You Agree?", "class-results", "Fill in live as teams call out their numbers")
rows = [["Team", "% all agree (topic)", "Fleiss’ κ topic", "Fleiss’ κ sentiment"]] + \
       [[f"Team {i}", "[__]", "[__]", "[__]"] for i in range(1, 5)] + \
       [["Study 1 reference", "—", "0.609 (human–human)", "—"]]
table(s, rows, 0.5, 1.75, 9.0, [0.25, 0.25, 0.25, 0.25], size=15, row_h=0.55, row_fills={5: NAVY_T})
card(s, 0.5, 5.3, 9.0, 1.0, None, "Discuss: was topic or sentiment harder? Would a better codebook rule fix your worst comment — or is it genuinely ambiguous?",
     fill=TINT, size=15)

# 27 prompt-anatomy
s = add_slide(L_TITLE_ONLY, "A Prompt = Codebook + Instructions", "prompt-anatomy")
code(s, 0.5, 1.35, 6.3, 4.9,
     "You are an annotator for a tourism research\nproject. The texts are YouTube comments on a\ntravel video about Fushimi Inari Taisha (Kyoto),\n"
     "in English, Japanese or Indonesian.\n\nAssign exactly ONE primary topic:\nSCN Scenery · CRW Crowds · CUL Culture\nPRC Practical · FDS Food/shopping\n"
     "VID Video · OTH Other\nGive a secondary topic if clearly present.\nSentiment: POS / NEU / NEG.\nSarcasm counts by its intended meaning.\n\n"
     "Return a table: id | primary | secondary |\nsentiment | confidence | reason (≤12 words).\nDo not skip, merge or invent comments.", size=12)
for i, (lab, col) in enumerate([("Role", MAROON), ("Context", MAROON), ("Codebook", NAVY), ("Rules + format", SOFT)]):
    pill(s, 7.1, 1.5 + i * 0.5, 2.3, lab, fill=col, size=13)
text(s, 7.1, 3.6, 2.4, 2.6, "The codebook is the same one the human annotators used, so labels can be compared one-to-one.",
     size=14, color=SOFT)

# 28 zero-vs-codebook
s = add_slide(L_TITLE_ONLY, "Activity 2: Try Both Prompts", "zero-vs-codebook", "8 minutes · prompts.md")
text(s, 0.5, 1.7, 4.4, 0.4, "PROMPT A · zero-shot", size=14, bold=True, color=MAROON)
code(s, 0.5, 2.1, 4.4, 1.0, "What topic is each comment about?\nAlso give its sentiment.", size=12)
text(s, 0.5, 3.2, 4.4, 1.0, "Expect: invented categories, labels that change between runs, nothing to compare.", size=13, color=SOFT)
text(s, 5.1, 1.7, 4.4, 0.4, "PROMPT B · codebook", size=14, bold=True, color=MAROON)
code(s, 5.1, 2.1, 4.4, 1.0, "[role] + [context] + [7 codes]\n+ [rules] + [table format]", size=12)
text(s, 5.1, 3.2, 4.4, 1.0, "Expect: labels you can compare one-to-one with the human majority.", size=13, color=SOFT)
box(s, 0.5, 4.2, 9.0, 1.55, fill=TINT)
text(s, 0.65, 4.3, 8.7, 1.4, [
    "**1.** Paste Prompt B and the 20 comments into an AI chat (ChatGPT, Claude, Gemini…).",
    "**2.** Write the AI’s answers in the **AI** columns, next to your group’s labels.",
    "**3.** Ask again in a **new chat**. Did any label change? Then the AI is unsure about that comment.",
    "**4.** Compare with my AI labels: in the spreadsheet, right-click a tab → Unhide → **4_AI_labels**."],
    size=14, space=5)

# 29 topic-dist (native chart)
s = add_slide(L_TITLE_ONLY, "What People Talk About", "topic-dist", "Primary topic of 60 comments, labelled by an LLM with Prompt B")
cd = CategoryChartData()
cats = ["Other / spam", "About the video", "Food & shopping", "Culture & etiquette", "Crowds & overtourism",
        "Scenery & atmosphere", "Practical tips & access"]
cd.categories = cats
cd.add_series("Comments", (3, 7, 7, 10, 10, 11, 12))
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.4), Inches(1.6), Inches(6.2), Inches(4.6), cd)
ch = gf.chart
style_chart(ch, max_v=14)
ser = ch.plots[0].series[0]
ser.format.fill.solid()
ser.format.fill.fore_color.rgb = NAVY
pt = ser.points[4]
pt.format.fill.solid()
pt.format.fill.fore_color.rgb = MAROON
for i, (n, l, col) in enumerate([("42%", "positive (25)", MAROON), ("32%", "neutral (19)", NAVY), ("27%", "negative (16)", SOFT)]):
    box(s, 6.9, 1.7 + i * 1.45, 2.6, 1.3, fill=GREY)
    big(s, 7.05, 1.75 + i * 1.45, 2.4, n, l, color=col, size=32, label_size=13)
text(s, 0.5, 6.3, 9.0, 0.5, "18 of 60 comments (30%) also received a secondary topic.", size=13, color=SOFT)

# 30 heatmap
s = add_slide(L_TITLE_ONLY, "Topic × Sentiment", "heatmap", "Crowds are the one topic that is almost all negative")
hm = [("Scenery & atmosphere", 10, 0, 1), ("Crowds & overtourism", 0, 1, 9), ("Culture & etiquette", 3, 6, 1),
      ("Practical tips & access", 3, 9, 0), ("Food & shopping", 4, 1, 2), ("About the video", 4, 0, 3), ("Other / spam", 1, 2, 0)]
rows = [["Topic", "Positive", "Neutral", "Negative"]] + [[t, str(a), str(b), str(c)] for t, a, b, c in hm]
gt = table(s, rows, 0.5, 1.75, 6.0, [0.46, 0.18, 0.18, 0.18], size=14, row_h=0.5)
blue = [RGBColor(0xF4, 0xF4, 0xF4), RGBColor(0xDC, 0xE5, 0xF0), RGBColor(0x9F, 0xB6, 0xD3), RGBColor(0x4F, 0x6F, 0x97), RGBColor(0x1F, 0x49, 0x7D)]
red = [RGBColor(0xF4, 0xF4, 0xF4), RGBColor(0xF6, 0xDD, 0xD6), RGBColor(0xE9, 0xA7, 0x95), RGBColor(0xC9, 0x57, 0x3F), RGBColor(0x99, 0x00, 0x00)]


def lvl(v):
    return 0 if v == 0 else 1 if v <= 2 else 2 if v <= 4 else 3 if v <= 8 else 4


for i, (t, a, b, c) in enumerate(hm, start=1):
    for j, v in ((1, a), (2, b), (3, c)):
        cell = gt.table.cell(i, j)
        L = lvl(v)
        cell.fill.solid()
        cell.fill.fore_color.rgb = (red if j == 3 else blue)[L]
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        for r in p.runs:
            r.font.bold = True
            r.font.color.rgb = WHITE if L >= 3 else INK
box(s, 6.8, 1.75, 2.7, 1.75, fill=TINT)
big(s, 6.95, 1.85, 2.5, "9 / 10", "crowd comments are negative", size=34, label_size=13)
box(s, 6.8, 3.7, 2.7, 1.75, fill=NAVY_T)
big(s, 6.95, 3.8, 2.5, "10 / 11", "scenery comments are positive", size=34, label_size=13, color=NAVY)
text(s, 0.5, 6.0, 9.0, 0.5, "Counts of comments (n = 60). Blue: positive and neutral; red: negative. Darker = more.", size=12, color=SOFT)

# 31 classic-vs-llm (native chart)
s = add_slide(L_TITLE_ONLY, "Classic NLP vs. LLM Labels", "classic-vs-llm", "Cohen’s κ of 2022-style methods against the LLM topic labels (n = 60)")
cd = CategoryChartData()
cd.categories = ["LDA, 6 topics", "Seed words, all languages", "Seed words, English only*"]
cd.add_series("kappa", (0.16, 0.75, 0.91))
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.4), Inches(1.6), Inches(5.6), Inches(3.4), cd)
ch = gf.chart
style_chart(ch, max_v=1.0, fmt="0.00")
ser = ch.plots[0].series[0]
ser.format.fill.solid()
ser.format.fill.fore_color.rgb = NAVY
p0 = ser.points[0]
p0.format.fill.solid()
p0.format.fill.fore_color.rgb = MAROON
text(s, 0.5, 5.1, 5.5, 1.4, ["Seed words matched only 1 of 10 Japanese and Indonesian comments.",
                             "*Upper bound: the seed lists were written after reading these comments."], size=12, color=SOFT)
text(s, 6.3, 1.65, 3.2, 0.4, "LDA top words (short texts)", size=14, bold=True, color=MAROON)
for i, w in enumerate(["locals · yen · bring · summit · shoes", "kyoto · torii · shrine · travel · banget", "like · pagi · ramai · years · ago"]):
    card(s, 6.3, 2.1 + i * 0.85, 3.2, 0.7, None, w, size=13)
text(s, 6.3, 4.7, 3.2, 1.4, "Mixed, unnameable topics: short texts give LDA too few word co-occurrences.", size=13, color=SOFT)

# 32 disagree
s = add_slide(L_TITLE_ONLY, "Where Humans, Keywords and LLM Differ", "disagree")
rows = [["Comment (short)", "Keywords", "LLM", "Your team", "Why hard"],
        ["“Great, another ‘hidden gem’ video…” 🙄", "VID", "CRW+VID, NEG", "[__]", "sarcasm"],
        ["“Why do people say it’s spiritual? …for Instagram now.”", "CRW", "CUL+CRW, NEG", "[__]", "two topics"],
        ["“Kyoto should introduce a tourist tax…”", "OTH", "CRW, NEU", "[__]", "implicit topic"],
        ["“Bought a small fox ema… only 500 yen.”", "FDS", "FDS+CUL, POS", "[__]", "culture"],
        ["外国人観光客が多すぎて…", "OTH", "CRW+CUL, NEG", "[__]", "language"]]
table(s, rows, 0.5, 1.35, 9.0, [0.4, 0.12, 0.18, 0.12, 0.18], size=12, row_h=0.6)
card(s, 0.5, 5.2, 9.0, 1.1, None,
     "Disagreement is data: it shows where the **codebook** is unclear, not only where an annotator is wrong. Prompt C asks the LLM to explain each split.",
     fill=NAVY_T, size=15)

# 33 insight
s = add_slide(L_TITLE_ONLY, "Data → Information → Insight", "insight", "From labels to decisions")
card(s, 0.5, 1.75, 2.5, 2.3, "Data", "60 labelled comments, 7 topics × 3 sentiments", size=14)
arrow(s, 3.07, 2.75)
card(s, 3.5, 1.75, 2.6, 2.3, "Information", "Crowds: 9 of 10 negative. Scenery: 10 of 11 positive. Tips repeat “go early”, “go higher”.",
     size=13, head_color=NAVY)
arrow(s, 6.17, 2.75)
card(s, 6.6, 1.75, 2.9, 2.3, "Insight", "The experience people love exists — off-peak and on the upper trail. The problem is concentration, not the place.",
     fill=TINT, size=13)
for i, (h, d) in enumerate([("1 · Spread visitors", "promote early-morning visits and the trail beyond Yotsutsuji"),
                            ("2 · Multilingual etiquette", "culture and behaviour complaints overlap"),
                            ("3 · Keep listening", "re-run the pipeline monthly on real comments")]):
    text(s, 0.5 + i * 3.05, 4.45, 2.85, 0.45, h, size=15, bold=True, color=MAROON)
    text(s, 0.5 + i * 3.05, 4.9, 2.85, 1.2, d, size=13, color=SOFT)

# 34 pitfalls
s = add_slide(L_TITLE_ONLY, "LLM Annotation Needs a Human in the Loop", "pitfalls")
rows = [["Risk", "What it looks like", "Check"],
        ["Hallucination", "quotes or counts not in the data", "row count = input; quotes must exist"],
        ["Inconsistency", "labels flip between runs or models", "run twice; send flips to a human"],
        ["Bias", "cultural or language misreadings", "sample per language; native-speaker review"],
        ["Over-trust", "“the AI said so” replaces validation", "κ against a human-labelled sample"],
        ["Privacy & terms", "usernames or personal data in prompts", "anonymize; follow terms and ethics review"]]
table(s, rows, 0.5, 1.35, 9.0, [0.2, 0.38, 0.42], size=13, row_h=0.55)
text(s, 0.5, 5.0, 9.0, 1.2, "Rule of thumb: **humans define the labels and audit a sample; the AI does the volume.**", size=18)

# 35 research
s = add_slide(L_TITLE_ONLY, "Open Questions Worth a Thesis", "research")
for i, (h, d) in enumerate([("LLMs as annotators", "When does LLM–human κ reach human–human κ? Which codebook rules close the gap?"),
                            ("Multi-topic texts", "LLM segmentation vs. TopicDiff-LDA and embedding methods: which gives better segments, at what cost?"),
                            ("Low-resource languages", "Do LLM labels hold up for Javanese, Sundanese or regional Japanese dialects?"),
                            ("From bronze to small models", "Train a small, cheap classifier on LLM labels; compare accuracy, cost and energy.")]):
    card(s, 0.5 + (i % 2) * 4.6, 1.4 + (i // 2) * 2.45, 4.4, 2.25, h, d, size=15, head_size=17)

# 36 summary
s = add_slide(L_TITLE_ONLY, "What to Take Home", "summary")
for i, d in enumerate(["NLP turns text into measurable data: collect, clean, **label**, model, interpret.",
                       "Generative AI changed the workflow: prompts replace much of the training.",
                       "Humans still define the labels. A clear codebook matters more than the model.",
                       "Always validate against humans: agreement (κ, W) is your quality certificate."]):
    x, y = 0.5 + (i % 2) * 4.6, 1.4 + (i // 2) * 1.75
    box(s, x, y, 4.4, 1.55, fill=GREY)
    text(s, x + 0.15, y + 0.1, 0.6, 0.7, str(i + 1), size=30, color=MAROON, bold=True)
    text(s, x + 0.75, y + 0.15, 3.55, 1.3, d, size=15)
card(s, 0.5, 5.05, 9.0, 1.2, None,
     "**Challenge:** pick any text you care about — reviews, posts, news — label 20 items yourself, run a codebook prompt, and report your human–AI κ.",
     fill=TINT, size=15)

# 37 thanks
s = prs.slides.add_slide(prs.slide_layouts[L_TITLE])
s.shapes.title.text = "Thank you"
r = s.shapes.title.text_frame.paragraphs[0].runs[0]
r.font.size = Pt(40)
r.font.color.rgb = DEEP
st = s.placeholders[1].text_frame
st.text = ""
for i, (t, sz, col) in enumerate([("Questions & discussion", 20, INK), ("", 10, INK),
                                  ("Materials: annotation_worksheet.xlsx · prompts.md · fushimi_inari_comments.csv", 12, SOFT),
                                  ("References: Hananto et al. (2022) · Hananto, Santoso & Nurcahyawati (2025) · Landis & Koch (1977)", 12, SOFT)]):
    p = st.paragraphs[0] if i == 0 else st.add_paragraph()
    p.alignment = PP_ALIGN.CENTER
    if t:
        _runs(p, t, sz, col)
s.notes_slide.notes_text_frame.text = notes_for("thanks")

prs.core_properties.title = "Natural Language Processing in the Age of Generative AI"
prs.save(out)
print("saved", out, "slides:", len(prs.slides))
