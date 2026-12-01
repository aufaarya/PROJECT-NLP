"""Figures for the Task 2 report (run after python -m src.run_pipeline)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402

FIG = config.FIGURES
FIG.mkdir(parents=True, exist_ok=True)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e3e2dc"
BLUE, ORANGE, GREEN, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#a3a29c"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False})

df = pd.read_csv(config.DATA_PROCESSED / "full_features.csv", parse_dates=["date"])
mt = pd.read_csv(config.RESULTS / "metrics_test.csv")
summ = json.load(open(config.RESULTS / "run_summary.json"))

# ------------------------------------------------------------------ 1. JISDOR + split
fig, ax = plt.subplots(figsize=(9, 2.8))
col = {"train": "#f3f2ee", "val": "#e3eefb", "test": "#fde9df"}
for s in ("train", "val", "test"):
    d = df[df.split == s]
    ax.axvspan(d.date.min(), d.date.max(), color=col[s], lw=0)
    ax.text(d.date.min() + (d.date.max() - d.date.min()) / 2, df.usd_idr.max() * 1.005,
            f"{s.upper()}  {len(d)} d", ha="center", va="bottom", fontsize=8, color=INK2,
            fontweight="bold")
ax.plot(df.date, df.usd_idr, color=BLUE, lw=1.1)
ax.set_ylabel("USD/IDR (JISDOR)")
ax.set_ylim(df.usd_idr.min() * 0.98, df.usd_idr.max() * 1.03)
ax.grid(axis="y", color=GRID, lw=0.6)
fig.tight_layout()
fig.savefig(FIG / "jisdor_split.png", dpi=200)
plt.close(fig)

# ------------------------------------------------------------------ 2. ACF of train returns
tr = df[df.split == "train"]["ret"].dropna().to_numpy()
a = acf(tr, nlags=20)[1:]
band = 1.96 / np.sqrt(len(tr))
fig, ax = plt.subplots(figsize=(4.6, 2.6))
ax.bar(range(1, 21), a, color=[ORANGE if abs(v) > band else BLUE for v in a], width=0.6)
ax.axhspan(-band, band, color="#eef4fc", zorder=0)
ax.axhline(0, color=INK2, lw=0.6)
ax.set_xlabel("lag (trading days)")
ax.set_ylabel("autocorrelation")
ax.set_title("Train-period daily log returns", fontsize=9, color=INK)
fig.tight_layout()
fig.savefig(FIG / "returns_acf.png", dpi=200)
plt.close(fig)

# ------------------------------------------------------------------ 3. lexicon volume + shocks
cats = config.CATEGORIES
m = df.set_index("date")[cats + ["total_articles"]].resample("MS").sum()
share = m[cats].div(m["total_articles"], axis=0) * 100
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True,
                               gridspec_kw={"height_ratios": [1.3, 1]})
pal = [ORANGE, "#8d5bd6", GREEN, BLUE, "#c98500"]
for c, colr in zip(cats, pal):
    ax1.plot(share.index, share[c], color=colr, lw=1.2, label=c.replace("_", " "))
ax1.set_ylabel("% of headlines")
ax1.legend(ncol=5, fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.2))
ax1.grid(axis="y", color=GRID, lw=0.6)
s = df.set_index("date")["shock_military_conflict"]
ax2.plot(s.index, s, color=ORANGE, lw=0.7)
ax2.axhline(2, color=INK2, lw=0.6, ls="--")
ax2.set_ylabel("military shock z")
ax2.grid(axis="y", color=GRID, lw=0.6)
ax2.set_ylim(-5.5, 7.5)
for d, lab in (("2022-02-25", "Russia invades\nUkraine"), ("2023-10-10", "Hamas attack\non Israel"),
               ("2024-10-02", "Iran missiles\non Israel"), ("2026-03-02", "Iran / Hormuz\nescalation")):
    d = pd.Timestamp(d)
    ax2.annotate(lab, (d, s[d]), xytext=(0, 4), textcoords="offset points",
                 fontsize=6.8, ha="center", va="bottom", color=INK)
fig.tight_layout()
fig.savefig(FIG / "lexicon_volume.png", dpi=200)
plt.close(fig)

# ------------------------------------------------------------------ 4. test classification bars
c = mt[mt.track == "classification"].copy()


def role(r):
    if r.features in ("none",) or r.model in ("Persistence", "Majority"):
        return "naive"
    return "baseline" if r.features == "market" else "combined"


c["role"] = c.apply(role, axis=1)
c["label"] = c.model.str.replace("(0, 0, 2)", "", regex=False) + \
    np.where(c.features.isin(["none", "market"]), "", "\n" + c.features.str.replace("market+", "+", regex=False))
colr = c.role.map({"naive": GREY, "baseline": BLUE, "combined": ORANGE})
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
for ax, met, ref in ((axes[0], "Accuracy", 0.5), (axes[1], "MCC", 0.0)):
    ax.bar(range(len(c)), c[met], color=colr, width=0.7)
    ax.axhline(ref, color=INK2, lw=0.7, ls="--")
    ax.set_xticks(range(len(c)))
    ax.set_xticklabels(c.label, rotation=90, fontsize=6.6)
    ax.set_title(f"Test {met}", fontsize=9, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.6)
axes[0].set_ylim(0.4, 0.62)
fig.tight_layout()
fig.savefig(FIG / "test_classification.png", dpi=200)
plt.close(fig)
print("figures saved to", FIG)
