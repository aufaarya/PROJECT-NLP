"""Builds reports/task4/Task4_Presentation_UGM.pptx on the official UGM template (4:3).
    python reports/task4/build_deck_ugm.py [path/to/UGM_template.pptx]
Keeps the template's title and closing slides, logo, footer bar and colours; content slides use
the template's 'Blank' layout (logo top-right, ugm.ac.id footer) and are drawn on top.
"""
import copy
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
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
TEMPLATE = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "ugm_template" / "ugm.pptx"
OUT = HERE / "Task4_Presentation_UGM.pptx"
TEAM = "SPPG Condongcatur"

# ------------------------------------------------------------------ UGM palette (from the template)
NAVY = RGBColor(0x01, 0x41, 0x6B)       # UGM navy: time-series / baseline
YEL = RGBColor(0xFD, 0xD4, 0x02)        # UGM yellow: news / NLP (fills only)
AMBER = RGBColor(0x8A, 0x61, 0x00)      # readable "news" text colour on white
INK = RGBColor(0x1D, 0x27, 0x33)
GREY = RGBColor(0x5F, 0x6B, 0x78)
LIGHT = RGBColor(0xEC, 0xF2, 0xF7)
YEL_BG = RGBColor(0xFF, 0xF4, 0xC2)
RED = RGBColor(0xC0, 0x39, 0x2B)
RED_BG = RGBColor(0xFB, 0xE9, 0xE7)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SILVER = RGBColor(0x9A, 0xA5, 0xB1)
FONT = "Calibri"
HEX = {"NAVY": "#01416b", "YEL": "#fdd402", "RED": "#c0392b"}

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


# ------------------------------------------------------------------ figures in UGM colours
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#888"})
t = pd.read_csv(R4 / "test_daily.csv", parse_dates=["date"])
iran = pd.read_csv(R4 / "iran_share_daily.csv", parse_dates=["date"]).set_index("date")["iran_share"]
t = t.merge(iran.rename("iran"), left_on="date", right_index=True, how="left")
big = pd.read_csv(R4 / "largest_mispredictions.csv", parse_dates=["date"]).head(5)
fig, ax = plt.subplots(figsize=(9.2, 3.9))
ax2 = ax.twinx()
ax2.bar(t["date"], t["iran"] * 100, width=1.0, color="#fbe7a1", zorder=0)
ax2.set_ylim(0, 100)
ax2.set_yticks([])
ax2.spines["right"].set_visible(False)
ax.set_zorder(ax2.get_zorder() + 1)
ax.patch.set_visible(False)
ax.plot(t["date"], t["usd_idr"], color=HEX["NAVY"], lw=2.2)
m = t.set_index("date")
for _, r in big.iterrows():
    d = r["date"]
    ax.plot(d, m.loc[d, "usd_idr"], "X", color=HEX["RED"], ms=11, mec="white", mew=.8)
    off = {"2026-06-05": (-58, 4), "2026-06-12": (62, -46), "2026-05-13": (-66, 8),
           "2026-08-07": (6, 34), "2026-08-04": (-10, 22)}.get(f"{d:%Y-%m-%d}", (0, -36))
    ax.annotate(f"{d:%d %b}  {r['move_bp_next']:+.0f} bp", (d, m.loc[d, "usd_idr"]),
                xytext=off, textcoords="offset points", ha="center", fontsize=11,
                color=HEX["RED"], fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
                arrowprops=dict(arrowstyle="-", color=HEX["RED"], lw=0.8))
ax.set_ylim(16450, 18450)
ax.set_ylabel("JISDOR USD/IDR")
ax.text(0.01, 0.94, "yellow bars = share of Iran / Hormuz headlines", transform=ax.transAxes,
        fontsize=11, color="#8a6100")
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 3, 5, 7, 9]))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
fig.tight_layout()
fig.savefig(TMP / "price_ugm.png", dpi=200, facecolor="white")
plt.close(fig)
im = PI.open(ROOT / "reports" / "figures" / "embedding_space.png")
im.crop((1455, 0, im.width, im.height)).save(TMP / "umap_year.png")

# ------------------------------------------------------------------ deck helpers
prs = Presentation(str(TEMPLATE))
SW, SH = prs.slide_width / 914400, prs.slide_height / 914400          # 10 x 7.5 in
BLANK = [l for l in prs.slide_layouts if l.name == "Blank"][0]
TITLE_SLIDE, CLOSING_SLIDE = prs.slides[0], prs.slides[3]
DROP = [prs.slides[1], prs.slides[2]]                                 # sample separator + empty
NEW = []


def _font(run, size, bold=False, color=INK, italic=False):
    f = run.font
    f.size, f.bold, f.italic, f.name = Pt(size), bold, italic, FONT
    f.color.rgb = color


def text(slide, x, y, w, h, parts, size=14, color=INK, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, space_after=0, name=None):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap, tf.auto_size, tf.vertical_anchor = True, None, anchor
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, Inches(0))
    paras = parts if isinstance(parts, list) else [parts]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment, p.space_after = align, Pt(space_after)
        for txt, o in (para if isinstance(para, list) else [(para, {})]):
            r = p.add_run()
            r.text = txt
            _font(r, o.get("size", size), o.get("bold", bold), o.get("color", color), o.get("italic", False))
    return tb


def bullets(slide, x, y, w, h, items, size=14, color=INK, space=6):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, Inches(0))
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space)
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(Emu(Inches(0.22))))
        pPr.set("indent", str(-Emu(Inches(0.22))))
        bu_clr = pPr.makeelement(qn("a:buClr"), {})
        bu_clr.append(bu_clr.makeelement(qn("a:srgbClr"), {"val": "01416B"}))
        pPr.append(bu_clr)
        pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "•"}))
        for txt, o in (it if isinstance(it, list) else [(it, {})]):
            r = p.add_run()
            r.text = txt
            _font(r, o.get("size", size), o.get("bold", False), o.get("color", color))
    return tb


def box(slide, x, y, w, h, fill=LIGHT, line=None, radius=0.06):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb, s.line.width = line, Pt(1.25)
    s.shadow.inherit = False
    s.adjustments[0] = radius
    return s


def label_box(slide, x, y, w, h, title, body, fill, tcolor, size=11.5, tsize=13):
    box(slide, x, y, w, h, fill=fill)
    text(slide, x + 0.12, y + 0.1, w - 0.24, 0.35, title, size=tsize, bold=True, color=tcolor)
    text(slide, x + 0.12, y + 0.45, w - 0.24, h - 0.5, body, size=size)


def arrow(slide, x1, y1, x2, y2, color=GREY, width=1.75):
    cn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    cn.line.color.rgb, cn.line.width = color, Pt(width)
    ln = cn.line._get_or_add_ln()
    ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))


def chip(slide, x, y, w, label, fill, color=WHITE, size=10.5):
    s = box(slide, x, y, w, 0.3, fill=fill, radius=0.5)
    tf = s.text_frame
    tf.margin_left = tf.margin_right = Inches(0.04)
    tf.margin_top = tf.margin_bottom = Inches(0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    _font(r, size, True, color)
    return w


def content_slide(n, kicker, title, notes):
    s = prs.slides.add_slide(BLANK)
    NEW.append(s)
    text(s, 0.5, 0.32, 7.6, 0.28, f"{n:02d}  ·  {kicker.upper()}", size=10.5, bold=True, color=AMBER,
         name="Kicker")
    text(s, 0.5, 0.62, 7.9, 0.8, title, size=24, bold=True, color=NAVY, name="Title")
    s.notes_slide.notes_text_frame.text = notes
    return s


def style_chart(ch, legend=True):
    ch.font.size, ch.font.name = Pt(11), FONT
    ch.font.color.rgb = INK
    ch.has_legend = legend
    if legend:
        ch.legend.position, ch.legend.include_in_layout = XL_LEGEND_POSITION.TOP, False
        ch.legend.font.size = Pt(11)
    va = ch.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor(0xE3, 0xE7, 0xEC)
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(10)
    va.tick_labels.font.color.rgb = GREY
    ca = ch.category_axis
    ca.tick_labels.font.size = Pt(11)
    ca.format.line.color.rgb = RGBColor(0xBB, 0xBB, 0xBB)
    ca.has_major_gridlines = False


def labels(ser, fmt="0.000"):
    dl = ser.data_labels
    dl.show_value, dl.number_format, dl.number_format_is_linked = True, fmt, False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size = Pt(10)
    dl.font.color.rgb = INK


def set_text(shape, paras, size, color, bold=False, italic=False, space_after=0):
    """Replace a template text box's text, keeping its position and paragraph settings."""
    tf = shape.text_frame
    first = tf.paragraphs[0]
    for p in list(tf.paragraphs)[1:]:
        p._p.getparent().remove(p._p)
    for r in list(first.runs):
        r._r.getparent().remove(r._r)
    for i, para in enumerate(paras):
        p = first if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        for txt, o in (para if isinstance(para, list) else [(para, {})]):
            r = p.add_run()
            r.text = txt
            _font(r, o.get("size", size), o.get("bold", bold), o.get("color", color), o.get("italic", italic))


def shape_named(slide, name, idx=0):
    return [sh for sh in slide.shapes if sh.name == name][idx]


# ================================================================== 1. title (template slide 1)
s = TITLE_SLIDE
ttl = shape_named(s, "TextBox 357")
set_text(ttl, ["Do Geopolitical Headlines", "Predict the Rupiah?"], 30, YEL, bold=True)
sub = [sh for sh in s.shapes if sh.shape_id == 373][0]
sub.width, sub.height = Inches(4.0), Inches(2.3)
set_text(sub, [[("Global news vs next-day Bank Indonesia JISDOR USD/IDR, 2021–2026", {"size": 13})],
               [("NLP Project · Final Presentation (Task 4)", {"size": 12})],
               [("Team " + TEAM, {"size": 13, "bold": True, "color": YEL})],
               [("Rafaela Anabel Purba · Aufaa Azzahra Aryawan · Aurora Cindita Syachbudtari", {"size": 11})],
               [("2 December 2026", {"size": 11})]], 12, WHITE, space_after=5)
s.notes_slide.notes_text_frame.text = (
    "~15 s. Our question: if something big happens in the world today, can the news tell us whether the "
    "rupiah weakens tomorrow? Navy = exchange-rate history, yellow = news text; that colour code runs "
    "through the whole deck.")

# ================================================================== 2. overview
s = content_slide(2, "Project overview & strategy", "One question, tested against a time-series baseline",
                  "~40 s. Hypothesis in one line. Data: GDELT events, we recover the headline from the URL slug, "
                  "keep 84 international outlets and the 60 most widely covered stories per day. Everything is "
                  "aligned to Bank Indonesia's 16:00 WIB fixing so the model never sees tomorrow's news.")
box(s, 0.5, 1.6, 4.35, 4.75, fill=LIGHT)
text(s, 0.7, 1.75, 4.0, 0.35, "Core hypothesis", size=16, bold=True, color=NAVY)
text(s, 0.7, 2.15, 3.95, 1.9, [
    [("H1  ", {"bold": True, "color": AMBER}),
     ("Adding geopolitical-news features to exchange-rate history improves next-day prediction of "
      "USD/IDR out of sample.", {})],
    [("H0  ", {"bold": True, "color": NAVY}), ("News adds nothing beyond the time-series baseline.", {})]],
    size=13.5, space_after=8)
text(s, 0.7, 3.95, 4.0, 0.3, "How we test it", size=13.5, bold=True, color=NAVY)
bullets(s, 0.7, 4.3, 3.95, 2.0, [
    "Target: UP/DOWN of JISDOR at t+1 (also volatility)",
    "Chronological 70/15/15 split; 178 test days scored once",
    "Primary pair fixed on validation, before opening the test set",
    "Baseline = same model with exchange-rate history only"], size=12, space=4)
text(s, 5.15, 1.62, 4.4, 0.3, "From 10.6 M events to one row per day", size=13.5, bold=True, color=NAVY)
steps = [("10.6 M", "GDELT events, Sep 2021 – Sep 2026", 4.35),
         ("1.06 M", "headlines from URL slugs · 84 outlets", 3.95),
         ("71,520", "top-60 most-covered per day", 3.55),
         ("1,181", "BI trading days, news + JISDOR", 3.15)]
y = 2.05
for big_n, lab, w in steps:
    x = 5.15 + (4.35 - w) / 2
    last = big_n == "1,181"
    box(s, x, y, w, 0.72, fill=LIGHT if last else YEL_BG)
    text(s, x + 0.12, y, 1.15, 0.72, big_n, size=17, bold=True, color=NAVY if last else AMBER,
         anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 1.25, y, w - 1.35, 0.72, lab, size=11, anchor=MSO_ANCHOR.MIDDLE)
    y += 0.84
text(s, 0.5, 6.48, 2.6, 0.3, "Alignment (Jakarta time, WIB):", size=11, bold=True, color=NAVY,
     anchor=MSO_ANCHOR.MIDDLE)
xx = 3.0
for lab, w in (("≤ 16:00 → same BI day", 1.85), ("after 16:00 → next day", 1.85),
               ("weekend / holiday → next day", 2.35)):
    xx += chip(s, xx, 6.48, w, lab, NAVY) + 0.1

# ================================================================== 3. architecture
s = content_slide(3, "Model architecture", "The NLP model is the baseline plus a news block",
                  "~40 s. Top row: the baseline sees only the exchange rate. Bottom row: 60 headlines a day go "
                  "through static or transformer encoders, are pooled into 18 interpretable daily features and "
                  "fused with the same market features, early, late or with attention. Both predict the same "
                  "thing on the same days.")
text(s, 0.5, 1.55, 4, 0.3, "BASELINE  ·  Model A", size=12, bold=True, color=NAVY)
bw, by, bh = 2.75, 1.9, 1.15
xs = [0.5, 3.62, 6.75]
label_box(s, xs[0], by, bw, bh, "BI JISDOR", "USD/IDR daily rate, 2021-09 → 2026-08", LIGHT, NAVY)
label_box(s, xs[1], by, bw, bh, "X_time (9 features)", "return lags 0–4, volatility 5/20 d, momentum 5/20 d", LIGHT, NAVY)
label_box(s, xs[2], by, bw, bh, "Classifier → P(UP)", "LightGBM / LogReg; ARIMA for returns", LIGHT, NAVY)
for a, b in zip(xs[:-1], xs[1:]):
    arrow(s, a + bw + 0.03, by + bh / 2, b - 0.03, by + bh / 2, NAVY)
text(s, 0.5, 3.35, 6, 0.3, "MULTIMODAL NLP  ·  Model C", size=12, bold=True, color=AMBER)
cy, cw, ch_ = 3.7, 2.05, 1.7
cx = [0.5, 2.82, 5.14, 7.46]
label_box(s, cx[0], cy, cw, ch_, "Headlines", "60 per day; URL-slug text; GDELT actors", YEL_BG, AMBER, size=11)
label_box(s, cx[1], cy, cw, ch_, "Encoders", "Static: Word2Vec, GloVe. Transformer: MiniLM, FinBERT", YEL_BG, AMBER, size=11)
label_box(s, cx[2], cy, cw, ch_, "Daily X_text", "PCA(8), 8 concept anchors, novelty, dispersion, topics, entities, decay", YEL_BG, AMBER, size=11)
label_box(s, cx[3], cy, cw, ch_, "Fusion → P(UP)", "+ the same X_time; early (concat → LGBM), late (weighted p) or attention", YEL_BG, AMBER, size=11)
for a, b in zip(cx[:-1], cx[1:]):
    arrow(s, a + cw + 0.02, cy + ch_ / 2, b - 0.02, cy + ch_ / 2, AMBER)
box(s, 0.5, 5.65, 9.0, 0.9, fill=NAVY)
text(s, 0.7, 5.65, 8.6, 0.9, [[("Both output P(UP) at t+1", {"bold": True, "size": 15, "color": YEL}),
                              ("   USD/IDR rises = rupiah weakens · also P(high volatility) · same days, same split",
                               {"size": 11.5, "color": WHITE})]], anchor=MSO_ANCHOR.MIDDLE)
text(s, 0.5, 6.7, 9.0, 0.3, "Leakage control: Word2Vec, LDA, k-means and every PCA fit on training text only · encoders frozen.",
     size=10, color=GREY)

# ================================================================== 4. results table
s = content_slide(4, "Experimental results & ablation", "Text won on validation, then lost on test",
                  "~45 s. Baseline vs static vs transformer. On validation every text block except FinBERT beats "
                  "the baseline; GloVe is best, so it becomes our pre-registered NLP model. On the held-out test it "
                  "drops to 0.500 while the baseline holds 0.551, and a trivial 'always UP' rule beats everyone "
                  "because the rupiah trended weaker. Rolling AUC keeps a small edge for text: 0.568 vs 0.506.")
rows = [("Always UP (naive)", None, None, "0.579"),
        ("A  Time-series baseline", "A|LGBM", "NAVY", None),
        ("B  Lexicon + VADER + LSA", "B|LGBM", None, None),
        ("Static  Word2Vec", "C-w2v|LogReg", None, None),
        ("Static  GloVe ★", "C-glove|LGBM", "YEL", None),
        ("Transformer  MiniLM", "C-minilm|LGBM", None, None),
        ("Transformer  MiniLM + event", "C-minilm_ctx|LGBM", None, None),
        ("Transformer  FinBERT", "C-finbert|LGBM", None, None),
        ("Late fusion (GloVe)", "C-late-glove|LogReg", None, None),
        ("Attention fusion (FinBERT)", "C-attn-finbert|NN", None, None)]
hdr = ["Model", "Val F1", "Test acc.", "Test AUC", "Rolling AUC"]
tbl = s.shapes.add_table(len(rows) + 1, 5, Inches(0.5), Inches(1.55), Inches(9.0), Inches(3.9)).table
tbl.columns[0].width = Inches(3.4)
for j in range(1, 5):
    tbl.columns[j].width = Inches(1.4)
for i, (name, mid, hl, acc) in enumerate([("", None, None, None)] + rows):
    if i == 0:
        vals = hdr
    elif mid:
        v, te = ab(mid, "val"), ab(mid, "test")
        vals = [name, f"{v['MacroF1']:.3f}", f"{te['Accuracy']:.3f}", f"{te['AUC']:.3f}",
                f"{roll3[mid]:.3f}" if mid in roll3 else "–"]
    else:
        vals = [name, "–", acc, "–", "–"]
    for j, val in enumerate(vals):
        c = tbl.cell(i, j)
        c.text = val
        c.fill.solid()
        c.fill.fore_color.rgb = NAVY if i == 0 else {"NAVY": LIGHT, "YEL": YEL_BG}.get(hl, WHITE if i % 2 else RGBColor(0xF6, 0xF8, 0xFA))
        c.margin_left = c.margin_right = Inches(0.08)
        c.margin_top = c.margin_bottom = Inches(0.02)
        c.vertical_anchor = MSO_ANCHOR.MIDDLE
        for p in c.text_frame.paragraphs:
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            for r in p.runs:
                _font(r, 12, bold=(i == 0 or (hl and j > 0)), color=WHITE if i == 0 else INK)
for x, ttl_, big_, body, fill, col in (
        (0.5, "Validation", "0.587 vs 0.536", "GloVe beats the baseline on macro-F1, so it becomes our primary NLP model", YEL_BG, AMBER),
        (5.1, "Held-out test (178 days)", "0.500 vs 0.551", "accuracy flips to the baseline; 'always UP' (0.579) beats every model", LIGHT, NAVY)):
    box(s, x, 5.6, 4.4, 1.32, fill=fill)
    text(s, x + 0.15, 5.68, 4.1, 0.3, ttl_, size=12, bold=True, color=col)
    text(s, x + 0.15, 5.95, 1.9, 0.9, big_, size=20, bold=True, color=INK, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 2.1, 5.98, 2.2, 0.9, body, size=10.5, anchor=MSO_ANCHOR.MIDDLE)

# ================================================================== 5. insight 1
s = content_slide(5, "Feature exploration & insights  1/3", "Static word vectors matched the transformers",
                  "~1 min. First insight: static vs contextual. Grey = validation, yellow = test AUC. Static "
                  "vectors are as good as transformers. FinBERT, trained on financial text, fails because conflict "
                  "news is all 'negative'. Giving the transformer the structured event, who did what to whom, "
                  "is what helped most.")
cd = CategoryChartData()
reps = [("Word2Vec", "C-w2v|LogReg"), ("GloVe", "C-glove|LGBM"), ("MiniLM", "C-minilm|LGBM"),
        ("MiniLM + event", "C-minilm_ctx|LGBM"), ("FinBERT", "C-finbert|LGBM")]
cd.categories = [r[0] for r in reps]
cd.add_series("Validation macro-F1", [round(ab(m, "val")["MacroF1"], 3) for _, m in reps])
cd.add_series("Test AUC", [round(ab(m)["AUC"], 3) for _, m in reps])
ch = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.4), Inches(1.45), Inches(9.2),
                        Inches(3.15), cd).chart
style_chart(ch)
ch.value_axis.minimum_scale, ch.value_axis.maximum_scale = 0.45, 0.62
ch.value_axis.tick_labels.number_format, ch.value_axis.tick_labels.number_format_is_linked = "0.00", False
plot = ch.plots[0]
plot.gap_width, plot.overlap = 70, -10
for ser, col in zip(plot.series, (SILVER, YEL)):
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = col
    labels(ser)
text(s, 0.5, 4.6, 9, 0.25, "Baseline A: validation F1 0.536, test AUC 0.505 · axis starts at 0.45", size=9.5, color=GREY)
cards = [("Static is enough", "GloVe and our own Word2Vec beat both transformers on validation; GloVe already 'knows' countries and leaders."),
         ("FinBERT's tone is flat", "53 % of headlines read neutral and 43 % negative: conflict news is uniformly bad, so daily tone barely moves."),
         ("Who did what to whom", "Appending the GDELT event (actor + verb + actor) lifts MiniLM's test AUC 0.514 → 0.574.")]
for k, (ttl_, body) in enumerate(cards):
    x = 0.5 + k * 3.05
    box(s, x, 4.95, 2.9, 1.7, fill=LIGHT)
    text(s, x + 0.14, 5.05, 2.62, 0.3, ttl_, size=13, bold=True, color=NAVY)
    text(s, x + 0.14, 5.42, 2.62, 1.45, body, size=11)

# ================================================================== 6. insight 2
s = content_slide(6, "Feature exploration & insights  2/3", "The model leans on prices; useful text is interpretable",
                  "~1 min. Second insight: what the model actually uses. Navy bars, price features, dominate. The "
                  "news features that survive are the human-readable ones: our hand-written de-escalation and "
                  "escalation anchors and semantic novelty. The attention network, with no topic labels, learned "
                  "to focus on drone strikes on Gulf oil infrastructure and carrier movements.")
top = imp.sort_values("auc_drop", ascending=False).head(8).iloc[::-1]
nice = {"ret_lag1": "return, lag 1", "ret_lag2": "return, lag 2", "mom_20": "momentum 20 d",
        "glove_anchor_deescalation": "de-escalation anchor", "mom_5": "momentum 5 d",
        "glove_novelty": "semantic novelty", "glove_anchor_escalation": "escalation anchor",
        "glove_anchor_sanctions_trade": "sanctions anchor"}
cd = CategoryChartData()
cd.categories = [nice.get(f, f) for f in top["feature"]]
cd.add_series("AUC drop", [round(v, 3) for v in top["auc_drop"]])
ch = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.35), Inches(1.5), Inches(5.0),
                        Inches(4.75), cd).chart
style_chart(ch, legend=False)
ch.has_title = True
ch.chart_title.text_frame.text = "Permutation importance on test (AUC drop)"
for r in ch.chart_title.text_frame.paragraphs[0].runs:
    _font(r, 12, True, INK)
ch.value_axis.tick_labels.number_format, ch.value_axis.tick_labels.number_format_is_linked = "0.00", False
ch.value_axis.minimum_scale, ch.value_axis.maximum_scale = 0.0, 0.045
ch.plots[0].gap_width = 45
ser = ch.plots[0].series[0]
labels(ser)
for i, g in enumerate(top["group"]):
    pt = ser.points[i]
    pt.format.fill.solid()
    pt.format.fill.fore_color.rgb = NAVY if g == "market" else YEL
chip(s, 0.55, 6.38, 0.95, "market", NAVY)
chip(s, 1.6, 6.38, 1.3, "news (GloVe)", YEL, color=INK)
text(s, 3.0, 6.38, 2.4, 0.3, "group: market 0.043 · news 0.023", size=10, color=GREY, anchor=MSO_ANCHOR.MIDDLE)
text(s, 5.6, 1.55, 3.9, 0.35, "What carries signal", size=15, bold=True, color=NAVY)
bullets(s, 5.6, 1.95, 3.9, 1.7, [
    "Concept anchors (de-escalation, escalation, sanctions) and novelty matter; PCA axes do not",
    "News ranks second to the exchange rate's own momentum"], size=12, space=5)
box(s, 5.6, 3.65, 3.9, 3.2, fill=YEL_BG)
text(s, 5.75, 3.75, 3.6, 0.3, "Attention fusion picked, unprompted:", size=12, bold=True, color=AMBER)
text(s, 5.75, 4.12, 3.6, 2.1, [
    [("“uae says drones targeted barakah”", {"italic": True})],
    [("“saudi military downs drones targeting shaybah oil field”", {"italic": True})],
    [("“a us navy aircraft carrier is circling africa to reach the middle east”", {"italic": True})]],
    size=11.5, space_after=6)
text(s, 5.75, 6.25, 3.6, 0.5, "Military and energy-risk stories, the ones an FX analyst would read", size=10, color=GREY)

# ================================================================== 7. insight 3
s = content_slide(7, "Feature exploration & insights  3/3", "News regimes drift: what worked in 2022 fails in 2026",
                  "~1 min. Third insight, the most important: drift. Colour is year: the news space moves steadily, "
                  "so the model always predicts in territory it has not seen. Iran-related headlines were 2.6% of "
                  "training and 10% of the test period. Embeddings don't separate volatile from calm days (0.526), "
                  "and big shocks correlate negatively with the next move: the market prices them first.")
s.shapes.add_picture(str(TMP / "umap_year.png"), Inches(0.45), Inches(1.5), height=Inches(3.9))
text(s, 0.5, 5.4, 4.2, 0.45, "UMAP of daily headline vectors: points sort by year, not by next-day volatility",
     size=9.5, color=GREY)
stats = [("2.6 % → 10 %", "Iran / Hormuz headlines, train vs test (34 % in Mar 2026)", AMBER),
         ("ρ = 0.094", "Gaza-cluster share vs next-day |move| (p = 0.003)", AMBER),
         ("0.526", "15-NN accuracy separating high- vs low-volatility days", NAVY),
         ("ρ < 0", "Middle-East / Russia–Ukraine shocks vs next move: priced in", NAVY)]
for k, (bigs, small, col) in enumerate(stats):
    x, y = 4.95 + (k % 2) * 2.3, 1.55 + (k // 2) * 1.95
    text(s, x, y, 2.2, 0.6, bigs, size=22, bold=True, color=col)
    text(s, x, y + 0.62, 2.15, 1.2, small, size=11)
box(s, 0.5, 5.95, 9.0, 0.95, fill=LIGHT)
text(s, 0.7, 5.95, 8.6, 0.95, [[("Takeaway  ", {"bold": True, "color": AMBER}),
                               ("Embeddings capture what the news is about, but the topic mix of 2026 lies outside "
                                "the space the model learned on 2021–2025.", {})]], size=13, anchor=MSO_ANCHOR.MIDDLE)

# ================================================================== 8. verdict
s = content_slide(8, "Final verdict", "Hypothesis disproven for next-day direction",
                  "~45 s. Verdict: disproven for direction. On the held-out set the NLP model is worse, 0.500 vs "
                  "0.551, not significant either way. The closest call is the rolling AUC gain of 0.047, p 0.053 on "
                  "its own but 0.47 after correcting for nine text models. Text models' lower Brier loss is just "
                  "hedging: the best one is a coin flip. For volatility, entity news looks better but p = 0.19, a "
                  "lead, not a result.")
ph, pr, ev = ho.loc["C-glove|LGBM"], rd.loc["C-glove|LGBM"], rv.loc["C-entity|LGBM"]
box(s, 0.5, 1.55, 9.0, 1.35, fill=RED_BG)
text(s, 0.7, 1.55, 2.6, 1.35, "Disproven", size=32, bold=True, color=RED, anchor=MSO_ANCHOR.MIDDLE)
text(s, 3.35, 1.55, 6.0, 1.35, "We fail to reject H0 on every pre-specified test (A|LGBM vs C-GloVe|LGBM, one-sided, "
     "α = 0.05). Neither static nor transformer embeddings, nor any fusion strategy, reliably beats the "
     "time-series baseline.", size=12.5, anchor=MSO_ANCHOR.MIDDLE)
cards = [(f"{ph['acc_B']:.3f} vs {ph['acc_A']:.3f}", "held-out accuracy, GloVe vs baseline",
          f"McNemar p = {ph['mcnemar_p_mcnemar']:.2f} · DeLong AUC p = {ph['delong_p_one(B>A)']:.2f}", LIGHT, INK),
         (f"+{pr['boot_dAUC']:.3f} AUC", "rolling 6-fold gain, the closest call",
          f"p = {pr['delong_p_one(B>A)']:.3f} alone → {pr['holm_p_delong_one']:.2f} after Holm (9 models)", LIGHT, INK),
         ("0.2495 ≈ 0.25", "best Brier score vs a coin flip",
          "lower loss came from hedging towards 0.5, not from information", LIGHT, INK),
         (f"{ev['delong_auc_B']:.3f} vs {ev['delong_auc_A']:.3f}", "volatility AUC, entity news vs A",
          f"p = {ev['delong_p_one(B>A)']:.2f}: news may say how much, not which way (a lead)", YEL_BG, AMBER)]
for k, (bigs, lab, sub, fill, col) in enumerate(cards):
    x, y = 0.5 + (k % 2) * 4.6, 3.1 + (k // 2) * 1.92
    box(s, x, y, 4.4, 1.78, fill=fill)
    text(s, x + 0.18, y + 0.1, 4.0, 0.55, bigs, size=22, bold=True, color=col)
    text(s, x + 0.18, y + 0.7, 4.0, 0.3, lab, size=12, bold=True)
    text(s, x + 0.18, y + 1.05, 4.0, 0.65, sub, size=10.5, color=GREY)

# ================================================================== 9. error analysis
s = content_slide(9, "Error analysis", "Biggest misses: a news regime the model never saw",
                  "~40 s. Where it broke. The worst misses sit after Iran-conflict news surged: on those days the "
                  "text model was right only 49% of the time vs 62% for the baseline. It kept the training base "
                  "rate and under-called a 9% depreciation. And the corpus barely talks about Indonesia: the "
                  "-113 bp reversal on 12 June had no Indonesian headline at all.")
s.shapes.add_picture(str(TMP / "price_ugm.png"), Inches(0.45), Inches(1.45), width=Inches(9.1))
text(s, 0.5, 5.3, 9, 0.25, "Test period: JISDOR (line) · ✕ = largest next-day moves the text model got wrong",
     size=9.5, color=GREY)
fails = [("Iran-heavy days", "text model right on 49 % vs 62 % for the baseline (55 days)"),
         ("Base-rate inertia", f"called UP on {s4['pred_up_share']['C']:.0%} of days while the rupiah fell 9 % "
                               f"({s4['pred_up_share']['actual']:.0%} UP days)"),
         ("Blind to Indonesia", "0.45 % of headlines mention Indonesia or the rupiah; none on 12 Jun (−113 bp)")]
for k, (ttl_, body) in enumerate(fails):
    x = 0.5 + k * 3.05
    box(s, x, 5.6, 2.9, 1.3, fill=RED_BG)
    text(s, x + 0.14, 5.68, 2.62, 0.3, ttl_, size=12.5, bold=True, color=RED)
    text(s, x + 0.14, 6.0, 2.62, 0.85, body, size=10.5)

# ================================================================== 10. recommendations
s = content_slide(10, "Recommendations", "What would give news a fair chance",
                  "~25 s. Fixes: filter for FX-relevant and Indonesian news, target volatility, retrain on rolling "
                  "windows, add macro covariates and a longer history. Thank you, happy to take questions.")
recs = [("FX-relevance filter + Indonesian sources", "keep monetary, trade, energy, sanctions and Indonesia/ASEAN stories; add Kontan, Bisnis, CNBC Indonesia"),
        ("Predict volatility or event windows", "where news already showed a lead, and timing matters less"),
        ("Retrain on a rolling window", "refresh topic and PCA spaces as news regimes shift"),
        ("Stronger baseline", "DXY, US 2-year yield, Brent, VIX and BI meeting dates"),
        ("Longer history", "GDELT goes back to 2015: enough days to detect small effects")]
for k, (ttl_, body) in enumerate(recs):
    y = 1.55 + k * 1.06
    num = box(s, 0.5, y + 0.12, 0.62, 0.62, fill=NAVY, radius=0.5)
    tf = num.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = str(k + 1)
    _font(r, 16, True, YEL)
    box(s, 1.3, y, 8.2, 0.88, fill=LIGHT if k % 2 == 0 else WHITE, line=None)
    text(s, 1.48, y + 0.06, 7.9, 0.35, ttl_, size=14, bold=True, color=NAVY)
    text(s, 1.48, y + 0.43, 7.9, 0.4, body, size=11.5)

# ================================================================== 11. closing (template slide 4)
s = CLOSING_SLIDE
q = shape_named(s, "TextBox 380")
q.top, q.height, q.width = Inches(2.4), Inches(3.4), Inches(4.4)
set_text(q, [[("Thank you", {"size": 34, "bold": True, "color": YEL})],
             [("News tells us what the world is talking about, not which way the rupiah moves tomorrow.",
               {"size": 16, "italic": True, "color": WHITE})],
             [("Questions?", {"size": 16, "bold": True, "color": WHITE})]], 16, WHITE, space_after=14)
s.notes_slide.notes_text_frame.text = "Q&A (10 minutes)."

# ------------------------------------------------------------------ order: title, new slides, closing; drop samples
sld = prs.slides._sldIdLst
order_ids = [str(x.slide_id) for x in [TITLE_SLIDE] + NEW + [CLOSING_SLIDE]]
drop_ids = {str(x.slide_id) for x in DROP}
els = {el.get("id"): el for el in list(sld)}
for el in list(sld):
    sld.remove(el)
for i in drop_ids:
    prs.part.drop_rel(els[i].get(qn("r:id")))
for i in order_ids:
    sld.append(els[i])
order = order_ids
prs.core_properties.title = "Do geopolitical headlines predict the rupiah? — Final presentation"
prs.core_properties.author = f"Team {TEAM}"
prs.save(OUT)
print("->", OUT, len(order), "slides")
