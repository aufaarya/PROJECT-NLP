"""Draws the Task 2 pipeline architecture -> reports/figures/pipeline_diagram.png"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent / "figures" / "pipeline_diagram.png"
INK, INK2 = "#0b0b0b", "#52514e"
FILL = {"data": "#eef4fc", "nlp": "#fdeee6", "mkt": "#e8f6f0", "model": "#f3f2ee", "eval": "#fdf5e1"}
EDGE = {"data": "#2a78d6", "nlp": "#eb6834", "mkt": "#1baf7a", "model": "#8a8983", "eval": "#c98500"}

fig, ax = plt.subplots(figsize=(13, 8.2))
ax.set_xlim(0, 130)
ax.set_ylim(0, 84)
ax.axis("off")


def box(x, y, w, h, title, body, kind):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc=FILL[kind], ec=EDGE[kind], lw=1.4))
    ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=9.5,
            fontweight="bold", color=INK)
    ax.text(x + w / 2, y + h - 5.0, body, ha="center", va="top", fontsize=7.6, color=INK2,
            linespacing=1.35)


def arrow(p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, lw=1.1, color=INK2))


def section(y, label):
    ax.text(1, y, label, fontsize=8, fontweight="bold", color=INK2, rotation=90, va="center")


# ---- row 1: Task 1 outputs ----
section(77, "TASK 1\nOUTPUTS")
box(6, 72, 56, 11, "GDELT 2.0 events  (news_cleaned.parquet)",
    "10.6 M events, Sep 2021 – Sep 2026, CAMEO root 10–20\nSOURCEURL, actors, NumSources, DATEADDED (UTC)", "data")
box(70, 72, 56, 11, "Bank Indonesia JISDOR  (bi_usd_cleaned.csv)",
    "USD/IDR daily reference rate\nBI trading days only, Sep 2021 – Sep 2026", "data")

# ---- row 2: headline recovery + alignment ----
section(61, "TEXT &\nALIGN")
box(6, 55, 56, 12.5, "Headline recovery  (src/news_corpus.py)",
    "84-outlet whitelist  •  URL slug → headline (5–30 words)\none row per article, syndicated duplicates dropped\n"
    "1.05 M aligned headlines  •  top 60 by NumSources / day", "nlp")
box(70, 55, 56, 12.5, "Trading-day table  (src/data_prep.py)",
    "Task 1 rule: ≤ 16:00 WIB → same BI day; later, weekend,\nholiday → next BI day (no news discarded)\n"
    "r(t+1) = ln P(t+1)/P(t)   •   UP(t+1) = 1[r(t+1) > 0]", "model")
arrow((34, 72), (34, 68.3))
arrow((98, 72), (98, 68.3))
arrow((62.5, 61), (69.5, 61))

# ---- row 3: features ----
section(42, "FEATURES\n(src/features.py)")
box(6, 35, 36, 14.5, "Market  (9)", "returns r(t) … r(t−4)\nvolatility 5 d, 20 d\nmomentum 5 d, 20 d", "mkt")
box(48, 35, 36, 14.5, "Lexicon  (19)", "5 categories, multi-label keyword match\nlog volume / calendar day, share,\nshock z vs past 20 d (shift 1)\n+ Task 1 GDELT event count", "nlp")
box(90, 35, 36, 14.5, "Text  (13)", "VADER: mean, % neg, % pos\nTF-IDF 1–2 gram → LSA (10)\nvocabulary + SVD fit on TRAIN\n(top-60 headlines per day)", "nlp")
# both row-2 boxes merge into one daily table, which feeds all three feature families
for x in (34, 98):
    ax.plot([x, x], [55, 52.6], color=INK2, lw=1.1)
ax.plot([24, 108], [52.6, 52.6], color=INK2, lw=1.1)
for x in (24, 66, 108):
    arrow((x, 52.6), (x, 50.3))

# ---- split bar ----
ax.add_patch(FancyBboxPatch((6, 26), 120, 4.5, boxstyle="round,pad=0.2,rounding_size=0.8",
                            fc="white", ec=INK2, lw=0.8))
ax.add_patch(plt.Rectangle((6, 26), 84, 4.5, fc="#f3f2ee", ec="none"))
ax.add_patch(plt.Rectangle((90, 26), 18, 4.5, fc="#e3eefb", ec="none"))
ax.add_patch(plt.Rectangle((108, 26), 18, 4.5, fc="#fde9df", ec="none"))
ax.text(48, 28.2, "TRAIN 70%  ·  826 days  ·  Sep 2021 – Feb 2025", ha="center", va="center", fontsize=8, fontweight="bold")
ax.text(99, 28.2, "VAL 15% · 177", ha="center", va="center", fontsize=8, fontweight="bold")
ax.text(117, 28.2, "TEST 15% · 178", ha="center", va="center", fontsize=8, fontweight="bold")
ax.text(66, 23.3, "strict chronological split, no shuffling; scalers, TF-IDF/LSA and ARIMA parameters fit on past data only",
        ha="center", fontsize=7.3, color=INK2, style="italic", zorder=5,
        bbox=dict(fc="white", ec="none", pad=1.5))
for x in (24, 66, 108):
    arrow((x, 35), (x, 30.8))

# ---- row 4: models ----
section(9, "MODELS\n& EVAL")
box(6, 2, 38, 15, "BASELINE  (history only)", "Random walk, Majority, Persistence\nARIMA(p,0,q), order by AIC on train\nLogReg / GBM on market features", "mkt")
box(50, 2, 38, 15, "COMBINED  (history + NLP)", "ARIMAX = ARIMA + news exog\n(exog set chosen on validation)\nLogReg / GBM on market + lexicon,\n+ text, + lexicon + text", "nlp")
box(94, 2, 32, 15, "Evaluation  (src/evaluate.py)", "Regression: RMSE, MAE (bp)\nDirection: Acc, macro-F1, MCC,\nAUC, binomial test vs 50 %\nVAL = tuning · TEST = once", "eval")
arrow((25, 26), (25, 17.8))
arrow((69, 26), (69, 17.8))
ax.add_patch(FancyArrowPatch((44.6, 9.5), (49.4, 9.5), arrowstyle="<|-|>", mutation_scale=10, lw=1.1, color=INK2))
ax.text(47, 11.2, "vs.", ha="center", fontsize=7.5, color=INK2, style="italic")
arrow((88.6, 9.5), (93.4, 9.5))

fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=220, bbox_inches="tight")
print("saved", OUT)
