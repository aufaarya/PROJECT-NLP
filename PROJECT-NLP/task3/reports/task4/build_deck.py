"""Builds reports/task4/Task4_Presentation.pptx (7-minute final presentation).
    python reports/task4/build_deck.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image as PI
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
RES, R4 = ROOT / "results", ROOT / "results" / "task4"
HERE = Path(__file__).resolve().parent
TMP = HERE / "deck_assets"
TMP.mkdir(exist_ok=True)
OUT = HERE / "Task4_Presentation.pptx"
TEAM = "SPPG Condongcatur"

# ------------------------------------------------------------------ palette & fonts
INK = RGBColor(0x1D, 0x27, 0x33)
NAVY = RGBColor(0x1D, 0x35, 0x57)
TIME = RGBColor(0x2F, 0x6D, 0xB5)
TEXT = RGBColor(0xD9, 0x82, 0x2B)
RED = RGBColor(0xC0, 0x39, 0x2B)
GREY = RGBColor(0x6B, 0x75, 0x80)
LIGHT = RGBColor(0xF1, 0xF4, 0xF8)
TIME_BG = RGBColor(0xE4, 0xEE, 0xF9)
TEXT_BG = RGBColor(0xFC, 0xEE, 0xDF)
RED_BG = RGBColor(0xFB, 0xE9, 0xE7)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
HEAD, BODY = "Cambria", "Calibri"
HEX = {"TIME": "#2f6db5", "TEXT": "#d9822b", "INK": "#1d2733", "RED": "#c0392b"}

# ------------------------------------------------------------------ data
abl = pd.read_csv(RES / "ablation_all.csv")
roll3 = pd.read_csv(RES / "rolling_origin.csv").groupby("model_id")["AUC"].mean()
ho = pd.read_csv(R4 / "tests_heldout_direction.csv").set_index("model")
ro = pd.read_csv(R4 / "tests_rolling.csv")
rd = ro[ro.track == "direction"].set_index("model")
rv = ro[ro.track == "volatility"].set_index("model")
s4 = json.load(open(R4 / "task4_summary.json"))
imp = pd.read_csv(RES / "importance_features.csv")


def ab(mid, split="test"):
    r = abl[(abl.track == "direction") & (abl.split == split) & (abl.model_id == mid)]
    return r.iloc[0]


# ------------------------------------------------------------------ deck figures
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#888"})
t = pd.read_csv(R4 / "test_daily.csv", parse_dates=["date"])
c = pd.read_parquet(ROOT / "data" / "processed" / "headline_corpus.parquet", columns=["date", "headline"])
c["date"] = pd.to_datetime(c["date"])
iran = c.assign(i=c.headline.str.contains(r"\biran|hormuz|tehran", regex=True)).groupby("date")["i"].mean()
t = t.merge(iran.rename("iran"), left_on="date", right_index=True, how="left")
big = pd.read_csv(R4 / "largest_mispredictions.csv", parse_dates=["date"]).head(5)
fig, ax = plt.subplots(figsize=(8.2, 4.3))
ax2 = ax.twinx()
ax2.bar(t["date"], t["iran"] * 100, width=1.0, color="#f0dcc9", zorder=0)
ax2.set_ylim(0, 100)
ax2.set_yticks([])
ax2.spines["right"].set_visible(False)
ax.set_zorder(ax2.get_zorder() + 1)
ax.patch.set_visible(False)
ax.plot(t["date"], t["usd_idr"], color=HEX["INK"], lw=2)
m = t.set_index("date")
for j, (_, r) in enumerate(big.sort_values("date").iterrows()):
    d = r["date"]
    ax.plot(d, m.loc[d, "usd_idr"], "X", color=HEX["RED"], ms=11, mec="white", mew=.8)
    off = {"2026-06-05": (-48, 4), "2026-06-12": (62, -48), "2026-05-13": (-62, 8),
           "2026-08-07": (6, 34), "2026-08-04": (-10, 22)}.get(f"{d:%Y-%m-%d}", (0, -36))
    ax.annotate(f"{d:%d %b}  {r['move_bp_next']:+.0f} bp", (d, m.loc[d, "usd_idr"]),
                xytext=off, textcoords="offset points", ha="center", fontsize=10.5,
                color=HEX["RED"], fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
                arrowprops=dict(arrowstyle="-", color=HEX["RED"], lw=0.8))
ax.set_ylim(16450, 18450)
ax.set_ylabel("JISDOR USD/IDR")
ax.text(0.01, 0.95, "beige bars = share of Iran / Hormuz headlines", transform=ax.transAxes,
        fontsize=10.5, color="#a0663a")
import matplotlib.dates as mdates
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 3, 5, 7, 9]))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
fig.tight_layout()
fig.savefig(TMP / "price.png", dpi=200, transparent=False, facecolor="white")
plt.close(fig)
im = PI.open(ROOT / "reports" / "figures" / "embedding_space.png")
im.crop((1455, 0, im.width, im.height)).save(TMP / "umap_year.png")

# ------------------------------------------------------------------ helpers
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
SW = 13.333


def _font(run, size, bold=False, color=INK, face=BODY, italic=False):
    f = run.font
    f.size, f.bold, f.italic, f.name = Pt(size), bold, italic, face
    f.color.rgb = color


def text(slide, x, y, w, h, parts, size=16, color=INK, face=BODY, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, margin=0.0, space_after=0, name=None):
    """parts: str | list of paragraphs; a paragraph is str or list of (text, {opts})."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    tf.vertical_anchor = anchor
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, Inches(margin))
    paras = parts if isinstance(parts, list) else [parts]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after)
        runs = para if isinstance(para, list) else [(para, {})]
        for txt, o in runs:
            r = p.add_run()
            r.text = txt
            _font(r, o.get("size", size), o.get("bold", bold), o.get("color", color),
                  o.get("face", face), o.get("italic", False))
    return tb


def bullets(slide, x, y, w, h, items, size=16, color=INK, space=8):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, Inches(0))
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space)
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(Emu(Inches(0.25))))
        pPr.set("indent", str(-Emu(Inches(0.25))))
        bu = pPr.makeelement(qn("a:buChar"), {"char": "•"})
        pPr.append(bu)
        runs = it if isinstance(it, list) else [(it, {})]
        for txt, o in runs:
            r = p.add_run()
            r.text = txt
            _font(r, o.get("size", size), o.get("bold", False), o.get("color", color))
    return tb


def box(slide, x, y, w, h, fill=LIGHT, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08,
        name=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        s.name = name
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(1.25)
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    s.text_frame.text = ""
    return s


def label_box(slide, x, y, w, h, title, body, fill, title_color, size=13, tsize=15):
    box(slide, x, y, w, h, fill=fill)
    text(slide, x + 0.15, y + 0.1, w - 0.3, 0.4, title, size=tsize, bold=True, color=title_color)
    text(slide, x + 0.15, y + 0.48, w - 0.3, h - 0.55, body, size=size, color=INK)


def arrow(slide, x1, y1, x2, y2, color=GREY, width=2):
    cn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    cn.line.color.rgb = color
    cn.line.width = Pt(width)
    ln = cn.line._get_or_add_ln()
    ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
    return cn


def chip(slide, x, y, label, fill, color=WHITE, w=None, size=11):
    w = w or (0.13 * len(label) + 0.35)
    s = box(slide, x, y, w, 0.32, fill=fill, radius=0.5)
    tf = s.text_frame
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    _font(r, size, True, color)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    return w


def header(slide, n, kicker, title, dark=False):
    col = WHITE if dark else INK
    text(slide, 0.6, 0.38, 9, 0.3, f"{n:02d}  ·  {kicker.upper()}", size=12, bold=True,
         color=TEXT, name="Kicker")
    text(slide, 0.6, 0.68, 12.1, 0.8, title, size=30, bold=True, color=col, face=HEAD, name="Title")
    text(slide, SW - 3.6, 7.05, 3.0, 0.3, f"{TEAM}  ·  {n}", size=10, color=GREY,
         align=PP_ALIGN.RIGHT, name="Footer")


def new_slide(dark=False):
    s = prs.slides.add_slide(BLANK)
    bg = s.background.fill
    bg.solid()
    bg.fore_color.rgb = NAVY if dark else WHITE
    return s


def stat(slide, x, y, w, big, small, color, size=40):
    text(slide, x, y, w, 0.8, big, size=size, bold=True, color=color, face=HEAD)
    text(slide, x, y + 0.8, w, 0.9, small, size=13, color=INK)


def style_chart(ch, legend=True):
    ch.font.size = Pt(12)
    ch.font.name = BODY
    ch.font.color.rgb = INK
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.TOP
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(12)
    va = ch.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor(0xE3, 0xE7, 0xEC)
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(11)
    va.tick_labels.font.color.rgb = GREY
    ca = ch.category_axis
    ca.tick_labels.font.size = Pt(12)
    ca.format.line.color.rgb = RGBColor(0xBB, 0xBB, 0xBB)
    ca.has_major_gridlines = False


# ================================================================== 1. title
s = new_slide(dark=True)
text(s, 0.8, 1.1, 6, 0.4, "NLP PROJECT  ·  FINAL PRESENTATION", size=14, bold=True, color=TEXT)
text(s, 0.8, 1.7, 11.5, 2.2, "Do geopolitical headlines predict the rupiah?", size=48, bold=True,
     color=WHITE, face=HEAD)
text(s, 0.8, 3.75, 11, 0.6, "Global geopolitical news vs next-day Bank Indonesia JISDOR USD/IDR, 2021–2026",
     size=20, color=RGBColor(0xC9, 0xD6, 0xE8))
chip(s, 0.8, 4.6, "X_time  exchange-rate history", TIME, w=3.3, size=12)
chip(s, 4.3, 4.6, "X_text  71,520 news headlines", TEXT, w=3.3, size=12)
text(s, 0.8, 5.6, 11.5, 0.4, f"Team {TEAM}", size=18, bold=True, color=WHITE)
text(s, 0.8, 6.05, 11.8, 0.4, "Rafaela Anabel Purba  ·  Aufaa Azzahra Aryawan  ·  Aurora Cindita Syachbudtari",
     size=15, color=RGBColor(0xC9, 0xD6, 0xE8))
text(s, 0.8, 6.45, 6, 0.4, "2 December 2026", size=13, color=RGBColor(0x9F, 0xB0, 0xC8))
s.notes_slide.notes_text_frame.text = (
    "~15 s. Our question: if something big happens in the world today, can the news tell us whether the "
    "rupiah weakens tomorrow? Blue = exchange-rate history, orange = news text; that colour code runs "
    "through the whole deck.")

# ================================================================== 2. overview
s = new_slide()
header(s, 2, "Project overview & strategy", "One question, tested against a time-series baseline")
box(s, 0.6, 1.75, 5.6, 4.9, fill=LIGHT)
text(s, 0.85, 1.95, 5.1, 0.4, "Core hypothesis", size=18, bold=True, color=NAVY, face=HEAD)
text(s, 0.85, 2.45, 5.1, 2.4, [
    [("H1  ", {"bold": True, "color": TEXT}),
     ("Adding geopolitical-news features to exchange-rate history improves next-day prediction of "
      "USD/IDR out of sample.", {})],
    [("H0  ", {"bold": True, "color": TIME}), ("News adds nothing beyond the time-series baseline.", {})]],
    size=16, space_after=10)
text(s, 0.85, 3.95, 5.1, 0.35, "How we test it", size=15, bold=True, color=NAVY)
bullets(s, 0.85, 4.35, 5.1, 2.2, [
    "Target: UP/DOWN of JISDOR at t+1 (also volatility)",
    "Chronological 70/15/15 split, scored once on 178 test days",
    "Primary pair fixed on validation, before the test set was opened",
    "Baseline = same model with exchange-rate history only"], size=15, space=7)
# funnel
text(s, 6.7, 1.8, 6, 0.4, "From 10.6 M events to one row per trading day", size=16, bold=True, color=NAVY)
steps = [("10.6 M", "GDELT events, Sep 2021 – Sep 2026 (chunked, de-duplicated)", 6.0),
         ("1.06 M", "headlines recovered from URL slugs · 84 international outlets", 5.2),
         ("71,520", "top-60 most-covered headlines per day, syndication removed", 4.4),
         ("1,181", "BI trading days with aligned news + JISDOR rate", 3.6)]
y = 2.3
for big_n, lab, w in steps:
    x = 6.7 + (6.0 - w) / 2
    box(s, x, y, w, 0.72, fill=TEXT_BG if big_n != "1,181" else TIME_BG)
    text(s, x + 0.15, y + 0.06, 1.4, 0.6, big_n, size=20, bold=True, color=TEXT if big_n != "1,181" else TIME,
         face=HEAD, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 1.5, y + 0.06, w - 1.6, 0.6, lab, size=12, anchor=MSO_ANCHOR.MIDDLE)
    y += 0.86
text(s, 6.7, 5.85, 6, 0.35, "Temporal alignment (Jakarta time, WIB)", size=14, bold=True, color=NAVY)
xx = 6.7
for lab, w in (("≤ 16:00 → same BI day", 1.7), ("after 16:00 → next day", 1.7),
               ("weekend / holiday → next day", 2.4)):
    xx += chip(s, xx, 6.3, lab, INK, size=10.5, w=w) + 0.1
s.notes_slide.notes_text_frame.text = (
    "~40 s. Hypothesis in one line. Data: GDELT events, we recover the headline from the URL slug, keep 84 "
    "international outlets and the 60 most widely covered stories per day. Everything is aligned to Bank "
    "Indonesia's 16:00 WIB fixing so the model never sees tomorrow's news.")

# ================================================================== 3. architecture
s = new_slide()
header(s, 3, "Model architecture", "The NLP model is the baseline plus a news block")
# lane labels
text(s, 0.6, 1.75, 4, 0.35, "BASELINE  ·  Model A", size=14, bold=True, color=TIME)
text(s, 0.6, 3.85, 6, 0.35, "MULTIMODAL NLP  ·  Model C", size=14, bold=True, color=TEXT)
# baseline lane
bw, by, bh = 2.65, 2.15, 1.1
xs = [0.6, 3.75, 6.9]
label_box(s, xs[0], by, bw, bh, "BI JISDOR", "USD/IDR daily rate\n2021-09 → 2026-08", TIME_BG, TIME)
label_box(s, xs[1], by, bw, bh, "X_time  (9 features)", "return lags 0–4, volatility\n5/20 d, momentum 5/20 d", TIME_BG, TIME)
label_box(s, xs[2], by, bw, bh, "Classifier", "LightGBM / LogReg\nARIMA for returns", TIME_BG, TIME)
for a, b in zip(xs[:-1], xs[1:]):
    arrow(s, a + bw + 0.05, by + bh / 2, b - 0.05, by + bh / 2, TIME)
# multimodal lane
cy = 4.25
cw = 2.0
cx = [0.6, 2.85, 5.1, 7.35]
label_box(s, cx[0], cy, cw, 1.6, "Headlines", "60 per day\nURL-slug text\nGDELT actors", TEXT_BG, TEXT, size=12)
label_box(s, cx[1], cy, cw, 1.6, "Encoders", "Static: Word2Vec, GloVe\nTransformer: MiniLM, FinBERT", TEXT_BG, TEXT, size=12)
label_box(s, cx[2], cy, cw, 1.6, "Daily X_text", "PCA(8) · 8 concept anchors\nnovelty · dispersion\ntopics · entities · decay", TEXT_BG, TEXT, size=12)
label_box(s, cx[3], cy, cw + 0.25, 1.6, "Fusion", "early: concat → LGBM\nlate: w·p_time + (1−w)·p_text\nattention over headlines", TEXT_BG, TEXT, size=12)
for a, b in zip(cx[:-1], cx[1:]):
    arrow(s, a + cw + 0.03, cy + 0.8, b - 0.03, cy + 0.8, TEXT)
# X_time also feeds fusion
arrow(s, xs[1] + bw / 2, by + bh + 0.05, cx[3] + 0.6, cy - 0.05, TIME)
# output
ox = 10.25
box(s, ox, 3.0, 2.45, 1.9, fill=INK)
text(s, ox + 0.15, 3.15, 2.15, 1.7, [[("P(UP) at t+1", {"bold": True, "size": 18, "color": WHITE, "face": HEAD})],
                                     [("USD/IDR rises = rupiah weakens", {"size": 12, "color": RGBColor(0xC9, 0xD6, 0xE8)})],
                                     [("also: P(high volatility)", {"size": 12, "color": RGBColor(0xC9, 0xD6, 0xE8)})]],
     space_after=6)
arrow(s, xs[2] + bw + 0.05, by + bh / 2, ox - 0.05, 3.4, TIME)
arrow(s, cx[3] + cw + 0.3, cy + 0.8, ox - 0.05, 4.7, TEXT)
text(s, 0.6, 6.25, 12.1, 0.6,
     "Leakage control: Word2Vec, LDA, k-means and every PCA fit on training text only · encoders frozen · "
     "tuned on validation, refit, scored once on test.", size=12, color=GREY)
s.notes_slide.notes_text_frame.text = (
    "~40 s. Top lane: the baseline sees only the exchange rate. Bottom lane: 60 headlines a day go through "
    "static or transformer encoders, are pooled into 18 interpretable daily features and fused with the same "
    "market features, early, late or with attention. Both lanes predict the same thing on the same days.")

# ================================================================== 4. results table
s = new_slide()
header(s, 4, "Experimental results & ablation", "Text won on validation, then lost on the held-out test")
rows = [("Always UP (naive)", None, None, "0.579", None, None),
        ("A  Time-series baseline", "A|LGBM", "TIME", None, None, None),
        ("B  Lexicon + VADER + LSA", "B|LGBM", None, None, None, None),
        ("Static  Word2Vec", "C-w2v|LogReg", None, None, None, None),
        ("Static  GloVe ★", "C-glove|LGBM", "TEXT", None, None, None),
        ("Transformer  MiniLM", "C-minilm|LGBM", None, None, None, None),
        ("Transformer  MiniLM + event", "C-minilm_ctx|LGBM", None, None, None, None),
        ("Transformer  FinBERT", "C-finbert|LGBM", None, None, None, None),
        ("Late fusion (GloVe)", "C-late-glove|LogReg", None, None, None, None),
        ("Attention fusion (FinBERT)", "C-attn-finbert|NN", None, None, None, None)]
hdr = ["Model", "Val macro-F1", "Test accuracy", "Test AUC", "Rolling AUC"]
tbl = s.shapes.add_table(len(rows) + 1, 5, Inches(0.6), Inches(1.75), Inches(8.3), Inches(4.7)).table
tbl.columns[0].width = Inches(3.1)
for j in range(1, 5):
    tbl.columns[j].width = Inches(1.3)
for j, h in enumerate(hdr):
    cell = tbl.cell(0, j)
    cell.text = h
    cell.fill.solid()
    cell.fill.fore_color.rgb = INK
for i, (name, mid, hl, acc, _, _) in enumerate(rows, start=1):
    if mid:
        v, te = ab(mid, "val"), ab(mid, "test")
        vals = [f"{v['MacroF1']:.3f}", f"{te['Accuracy']:.3f}", f"{te['AUC']:.3f}",
                f"{roll3[mid]:.3f}" if mid in roll3 else "–"]
    else:
        vals = ["–", acc, "–", "–"]
    for j, val in enumerate([name] + vals):
        cell = tbl.cell(i, j)
        cell.text = val
        cell.fill.solid()
        cell.fill.fore_color.rgb = {"TIME": TIME_BG, "TEXT": TEXT_BG}.get(hl, WHITE if i % 2 else LIGHT)
for i in range(len(rows) + 1):
    for j in range(5):
        cell = tbl.cell(i, j)
        cell.margin_left = cell.margin_right = Inches(0.08)
        cell.margin_top = cell.margin_bottom = Inches(0.03)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        for p in cell.text_frame.paragraphs:
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            for r in p.runs:
                _font(r, 13 if i else 12, bold=(i == 0 or (i in (2, 5) and j > 0)),
                      color=WHITE if i == 0 else INK)
# callouts
box(s, 9.3, 1.75, 3.45, 2.2, fill=TEXT_BG)
text(s, 9.5, 1.88, 3.1, 0.4, "Validation", size=14, bold=True, color=TEXT)
text(s, 9.5, 2.25, 3.1, 0.7, "0.587 vs 0.536", size=28, bold=True, color=INK, face=HEAD)
text(s, 9.5, 2.95, 3.1, 0.9, "GloVe beats the baseline on macro-F1, so it becomes our primary NLP model", size=12)
box(s, 9.3, 4.15, 3.45, 2.3, fill=TIME_BG)
text(s, 9.5, 4.28, 3.1, 0.4, "Held-out test (178 d)", size=14, bold=True, color=TIME)
text(s, 9.5, 4.65, 3.1, 0.7, "0.500 vs 0.551", size=28, bold=True, color=INK, face=HEAD)
text(s, 9.5, 5.35, 3.1, 1.0, "accuracy flips to the baseline, and 'always UP' (0.579) beats every model", size=12)
text(s, 0.6, 6.55, 8.4, 0.4, "★ chosen by validation macro-F1 · noise band on 178 test days ≈ ±7 accuracy points",
     size=11, color=GREY)
s.notes_slide.notes_text_frame.text = (
    "~45 s. Baseline vs static vs transformer. On validation every text block except FinBERT beats the "
    "baseline; GloVe is best, so it becomes our pre-registered NLP model. On the held-out test it drops to "
    "0.500 while the baseline holds 0.551, and a trivial 'always UP' rule beats everyone because the rupiah "
    "trended weaker. Rolling AUC is where text keeps a small edge: 0.568 vs 0.506.")

# ================================================================== 5. insight 1 static vs contextual
s = new_slide()
header(s, 5, "Feature exploration & insights  1/3", "Static word vectors matched the transformers")
cd = CategoryChartData()
reps = [("Word2Vec", "C-w2v|LogReg"), ("GloVe", "C-glove|LGBM"), ("MiniLM", "C-minilm|LGBM"),
        ("MiniLM\n+ event", "C-minilm_ctx|LGBM"), ("FinBERT", "C-finbert|LGBM")]
cd.categories = [r[0] for r in reps]
cd.add_series("Validation macro-F1", [round(ab(m, "val")["MacroF1"], 3) for _, m in reps])
cd.add_series("Test AUC", [round(ab(m)["AUC"], 3) for _, m in reps])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.5), Inches(1.65), Inches(7.6),
                        Inches(4.9), cd)
ch = gf.chart
style_chart(ch)
ch.value_axis.minimum_scale, ch.value_axis.maximum_scale = 0.45, 0.62
ch.value_axis.tick_labels.number_format = "0.00"
ch.value_axis.tick_labels.number_format_is_linked = False
plot = ch.plots[0]
plot.gap_width, plot.overlap = 60, -10
for ser, col in zip(plot.series, (RGBColor(0x8C, 0x9B, 0xAB), TEXT)):
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = col
    ser.data_labels.show_value = True
    ser.data_labels.number_format = "0.000"
    ser.data_labels.number_format_is_linked = False
    ser.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    ser.data_labels.font.size = Pt(11)
text(s, 0.7, 6.55, 7.4, 0.4, "Baseline A: validation F1 0.536, test AUC 0.505 · axis starts at 0.45",
     size=11, color=GREY)
cards = [("Static is enough", "GloVe and our own Word2Vec beat both transformers on validation. "
          "GloVe already 'knows' countries and leaders that a 5-year corpus sees rarely."),
         ("FinBERT's tone is flat", "Its sentiment head calls 53 % of headlines neutral and 43 % negative: "
          "conflict news reads as uniformly bad, so daily tone barely moves."),
         ("Who did what to whom helps", "Appending the GDELT event (actor + verb + actor) lifts MiniLM's "
          "test AUC 0.514 → 0.574, the best transformer result.")]
y = 1.75
for ttl, body in cards:
    box(s, 8.5, y, 4.25, 1.5, fill=LIGHT)
    text(s, 8.7, y + 0.12, 3.9, 0.35, ttl, size=15, bold=True, color=TEXT)
    text(s, 8.7, y + 0.5, 3.9, 1.0, body, size=12)
    y += 1.65
s.notes_slide.notes_text_frame.text = (
    "~1 min. First insight: static vs contextual. Grey = validation, orange = test AUC. Static vectors are as "
    "good as transformers. FinBERT, trained on financial text, fails because conflict news is all 'negative'. "
    "And giving the transformer the structured event, who did what to whom, is what helped most.")

# ================================================================== 6. insight 2 importance + attention
s = new_slide()
header(s, 6, "Feature exploration & insights  2/3", "The model leans on prices; the useful text is interpretable")
top = imp.sort_values("auc_drop", ascending=False).head(8).iloc[::-1]
nice = {"ret_lag1": "return, lag 1", "ret_lag2": "return, lag 2", "mom_20": "momentum 20 d",
        "glove_anchor_deescalation": "anchor: de-escalation", "mom_5": "momentum 5 d",
        "glove_novelty": "semantic novelty", "glove_anchor_escalation": "anchor: escalation",
        "glove_anchor_sanctions_trade": "anchor: sanctions / trade"}
cd = CategoryChartData()
cd.categories = [nice.get(f, f) for f in top["feature"]]
cd.add_series("AUC drop when shuffled", [round(v, 3) for v in top["auc_drop"]])
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.5), Inches(1.65), Inches(6.6),
                        Inches(4.9), cd)
ch = gf.chart
style_chart(ch, legend=False)
ch.has_title = True
ch.chart_title.text_frame.text = "Permutation importance, GloVe model on test (AUC drop)"
for r in ch.chart_title.text_frame.paragraphs[0].runs:
    _font(r, 13, True, INK)
ch.value_axis.tick_labels.number_format = "0.00"
ch.value_axis.tick_labels.number_format_is_linked = False
plot = ch.plots[0]
plot.gap_width = 45
ser = plot.series[0]
ser.data_labels.show_value = True
ser.data_labels.number_format = "0.000"
ser.data_labels.number_format_is_linked = False
ser.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
ser.data_labels.font.size = Pt(11)
for i, g in enumerate(top["group"]):
    pt = ser.points[i]
    pt.format.fill.solid()
    pt.format.fill.fore_color.rgb = TIME if g == "market" else TEXT
chip(s, 0.7, 6.6, "market", TIME, w=1.0)
chip(s, 1.85, 6.6, "news (GloVe)", TEXT, w=1.5)
text(s, 3.55, 6.6, 3.5, 0.32, "group drop: market 0.043 · news 0.023", size=11, color=GREY,
     anchor=MSO_ANCHOR.MIDDLE)
text(s, 7.5, 1.75, 5.3, 0.4, "What carries signal", size=17, bold=True, color=NAVY, face=HEAD)
bullets(s, 7.5, 2.2, 5.25, 2.0, [
    "Concept anchors (de-escalation, escalation, sanctions) and novelty matter; abstract PCA axes do not",
    "News ranks second to the exchange rate's own momentum"], size=14, space=6)
box(s, 7.5, 3.45, 5.25, 2.85, fill=TEXT_BG)
text(s, 7.7, 3.57, 4.9, 0.4, "Attention fusion picked, unprompted:", size=14, bold=True, color=TEXT)
text(s, 7.7, 4.0, 4.9, 1.8, [
    [("“uae says drones targeted barakah”", {"italic": True})],
    [("“saudi military downs drones targeting shaybah oil field”", {"italic": True})],
    [("“a us navy aircraft carrier is circling africa to reach the middle east”", {"italic": True})]],
    size=13, space_after=6)
text(s, 7.7, 5.7, 4.9, 0.5, "Military and energy-risk stories, the ones an FX analyst would read", size=12,
     color=GREY)
s.notes_slide.notes_text_frame.text = (
    "~1 min. Second insight: what the model actually uses. Blue bars, price features, dominate. The news "
    "features that survive are the human-readable ones: our hand-written de-escalation and escalation "
    "anchors and semantic novelty. The attention network, with no labels about topics, learned to focus on "
    "drone strikes on Gulf oil infrastructure and carrier movements.")

# ================================================================== 7. insight 3 drift
s = new_slide()
header(s, 7, "Feature exploration & insights  3/3", "News regimes drift, so what worked in 2022 fails in 2026")
s.shapes.add_picture(str(TMP / "umap_year.png"), Inches(0.6), Inches(1.7), height=Inches(4.6))
text(s, 0.6, 6.35, 5.3, 0.6, "UMAP of daily headline vectors: points sort by year, not by next-day volatility",
     size=11, color=GREY)
stat(s, 6.6, 1.7, 3.0, "2.6 % → 10 %", "Iran / Hormuz headlines: share in training vs test (34 % in Mar 2026)",
     TEXT, size=32)
stat(s, 9.8, 1.7, 3.0, "ρ = 0.094", "Gaza-cluster share vs next-day |move|, the strongest topic link (p = 0.003)",
     TEXT, size=32)
stat(s, 6.6, 3.65, 3.0, "0.526", "15-NN accuracy separating high- vs low-volatility days in embedding space",
     GREY, size=32)
stat(s, 9.8, 3.65, 3.0, "ρ < 0", "Middle-East and Russia–Ukraine shocks vs next-day move: priced in by peak coverage",
     GREY, size=32)
box(s, 6.6, 5.55, 6.15, 1.0, fill=LIGHT)
text(s, 6.8, 5.62, 5.8, 0.85, [[("Takeaway  ", {"bold": True, "color": TEXT}),
                                ("Embeddings capture what the news is about, but the topic mix of 2026 "
                                 "lies outside the space the model learned on 2021–2025.", {})]],
     size=14, anchor=MSO_ANCHOR.MIDDLE)
s.notes_slide.notes_text_frame.text = (
    "~1 min. Third insight, and the most important: drift. Colour is year: the news space moves steadily, "
    "so the model is always predicting in territory it has not seen. Concretely, Iran-related headlines were "
    "2.6% of training and 10% of the test period. Embeddings don't separate volatile from calm days (0.526), "
    "and big shocks correlate negatively with the next move: the market prices them first.")

# ================================================================== 8. verdict
s = new_slide()
header(s, 8, "Final verdict", "Hypothesis disproven for next-day direction")
box(s, 0.6, 1.75, 4.0, 4.75, fill=RED_BG)
text(s, 0.85, 1.95, 3.6, 0.4, "VERDICT", size=14, bold=True, color=RED)
text(s, 0.85, 2.35, 3.6, 1.0, "Disproven", size=44, bold=True, color=RED, face=HEAD)
text(s, 0.85, 3.4, 3.55, 3.0, "We fail to reject H0 on every pre-specified test. Neither static nor transformer "
     "embeddings, nor any fusion strategy, reliably beats the time-series baseline.", size=15)
text(s, 0.85, 5.55, 3.55, 0.8, "Primary pair fixed in advance: A|LGBM vs C-GloVe|LGBM · one-sided, α = 0.05",
     size=11, color=GREY)
ph, pr, ev = ho.loc["C-glove|LGBM"], rd.loc["C-glove|LGBM"], rv.loc["C-entity|LGBM"]
cols = [(4.95, f"{ph['acc_B']:.3f} vs {ph['acc_A']:.3f}", "held-out accuracy, GloVe vs baseline",
         f"McNemar p = {ph['mcnemar_p_mcnemar']:.2f} · DeLong AUC p = {ph['delong_p_one(B>A)']:.2f}"),
        (8.9, f"+{pr['boot_dAUC']:.3f} AUC", "rolling 6-fold gain, closest call",
         f"p = {pr['delong_p_one(B>A)']:.3f} alone → {pr['holm_p_delong_one']:.2f} after Holm (9 models)")]
for x, big_s, lab, sub in cols:
    box(s, x, 1.75, 3.8, 2.25, fill=LIGHT)
    text(s, x + 0.2, 1.9, 3.4, 0.7, big_s, size=30, bold=True, color=INK, face=HEAD)
    text(s, x + 0.2, 2.65, 3.4, 0.4, lab, size=13, bold=True)
    text(s, x + 0.2, 3.1, 3.4, 0.8, sub, size=12, color=GREY)
box(s, 4.95, 4.25, 3.8, 2.25, fill=LIGHT)
text(s, 5.15, 4.4, 3.4, 0.7, "0.2495 ≈ 0.25", size=30, bold=True, color=INK, face=HEAD)
text(s, 5.15, 5.15, 3.4, 0.4, "best Brier vs a coin flip", size=13, bold=True)
text(s, 5.15, 5.6, 3.4, 0.8, "lower loss came from hedging towards 0.5, not from information", size=12,
     color=GREY)
box(s, 8.9, 4.25, 3.8, 2.25, fill=TEXT_BG)
text(s, 9.1, 4.4, 3.4, 0.7, f"{ev['delong_auc_B']:.3f} vs {ev['delong_auc_A']:.3f}", size=30, bold=True,
     color=TEXT, face=HEAD)
text(s, 9.1, 5.15, 3.4, 0.4, "volatility AUC, entity news vs A", size=13, bold=True)
text(s, 9.1, 5.6, 3.4, 0.8, f"p = {ev['delong_p_one(B>A)']:.2f}: news may say how much, not which way (a lead, not proof)",
     size=12, color=GREY)
s.notes_slide.notes_text_frame.text = (
    "~45 s. Verdict: disproven for direction. On the held-out set the NLP model is worse, 0.500 vs 0.551, "
    "not significant either way. The closest call is the rolling AUC gain of 0.047, p 0.053 on its own, but "
    "0.47 once we correct for testing nine text models. Text models' lower Brier loss is just hedging: the "
    "best one is a coin flip. For volatility, entity news looks better but p = 0.19, so it's a lead, not a result.")

# ================================================================== 9. errors + recs
s = new_slide()
header(s, 9, "Error analysis & recommendations", "Biggest misses: a news regime the model never saw")
s.shapes.add_picture(str(TMP / "price.png"), Inches(0.5), Inches(1.6), width=Inches(7.0))
text(s, 0.6, 5.35, 6.9, 0.35, "Test period: JISDOR (line) · largest moves the text model got wrong (✕)", size=11,
     color=GREY)
fails = [("Iran-heavy days", f"text model right on 49 % vs 62 % for the baseline (n = 55)"),
         ("Base-rate inertia", f"called UP on {s4['pred_up_share']['C']:.0%} of days while the rupiah fell "
                               f"9 % ({s4['pred_up_share']['actual']:.0%} UP)"),
         ("Blind to Indonesia", "0.45 % of headlines mention Indonesia or the rupiah; 12 Jun −113 bp reversal had none")]
y = 5.75
x = 0.6
for ttl, body in fails:
    text(s, x, y, 2.25, 1.1, [[(ttl, {"bold": True, "color": RED, "size": 13})], [(body, {"size": 11.5})]],
         space_after=2)
    x += 2.35
box(s, 7.85, 1.65, 4.9, 4.45, fill=LIGHT)
text(s, 8.1, 1.8, 4.5, 0.4, "Recommendations", size=18, bold=True, color=NAVY, face=HEAD)
bullets(s, 8.1, 2.35, 4.45, 4.2, [
    [("FX-relevance filter ", {"bold": True}), ("and Indonesian sources (Kontan, Bisnis, CNBC Indonesia)", {})],
    [("Predict volatility ", {"bold": True}), ("or event-window moves, where news showed a lead", {})],
    [("Retrain on a rolling window ", {"bold": True}), ("and refresh topic / PCA spaces as regimes shift", {})],
    [("Stronger baseline: ", {"bold": True}), ("DXY, US 2-y yield, Brent, VIX, BI meeting dates", {})],
    [("Longer history ", {"bold": True}), ("(GDELT from 2015) to detect small effects", {})]], size=15, space=11)
s.notes_slide.notes_text_frame.text = (
    "~55 s. Where it broke. The worst misses sit after Iran-conflict news surged: on those days the text "
    "model was right only 49% of the time vs 62% for the baseline. It also kept the training base rate and "
    "under-called a 9% depreciation. And the corpus barely talks about Indonesia: the -113 bp reversal on "
    "12 June had no Indonesian headline at all. Fixes: filter for FX-relevant and Indonesian news, target "
    "volatility, retrain on rolling windows, add macro covariates. Thank you, happy to take questions.")

prs.core_properties.title = "Do geopolitical headlines predict the rupiah? — Final presentation"
prs.core_properties.author = f"Team {TEAM}"
prs.save(OUT)
print("->", OUT)
