"""Task 4 figures -> reports/task4/figures/*.png      python reports/task4/make_figures.py"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "task4"
OUT = ROOT / "reports" / "task4" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

TIME, TEXT, GREY, RED, INK = "#2f6db5", "#d9822b", "#9aa3ad", "#c0392b", "#1d2733"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#555", "axes.titlesize": 10,
                     "axes.titleweight": "bold", "axes.titlelocation": "left"})
NICE = {"B|LGBM": "B  basic NLP", "C-w2v|LGBM": "Word2Vec", "C-glove|LGBM": "GloVe",
        "C-minilm|LGBM": "MiniLM", "C-minilm_ctx|LGBM": "MiniLM + event",
        "C-finbert|LGBM": "FinBERT", "C-topics|LGBM": "Topics", "C-entity|LGBM": "Entities",
        "C-full|LGBM": "C-full"}


def headline_share():
    c = pd.read_parquet(ROOT / "data" / "processed" / "headline_corpus.parquet",
                        columns=["date", "headline"])
    c["date"] = pd.to_datetime(c["date"])
    c["iran"] = c.headline.str.contains(r"\biran|hormuz|tehran", regex=True)
    return c.groupby("date")["iran"].mean()


# ------------------------------------------------------------------ 1. forest plot
ho = pd.read_csv(RES / "tests_heldout_direction.csv").set_index("model")
ro = pd.read_csv(RES / "tests_rolling.csv")
rd, rv = ro[ro.track == "direction"].set_index("model"), ro[ro.track == "volatility"].set_index("model")
ci = lambda s: np.array(eval(s))

fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"width_ratios": [1.6, 1]})
ax = axes[0]
models = list(NICE)
ypos = np.arange(len(models))[::-1]
for y, m in zip(ypos, models):
    for off, tab, col, lab in ((0.17, ho, GREY, "held-out test (178 d)"),
                               (-0.17, rd, TEXT, "rolling origin (355 d)")):
        if m not in tab.index:
            continue
        lo, hi = ci(tab.loc[m, "boot_dAUC_CI"])
        d = tab.loc[m, "boot_dAUC"]
        ax.plot([lo, hi], [y + off] * 2, color=col, lw=2, solid_capstyle="round")
        ax.plot(d, y + off, "o", color=col, ms=5.5, mec="white", mew=0.8,
                label=lab if m == "B|LGBM" else None)
ax.axvline(0, color=INK, lw=0.9)
ax.set_yticks(ypos, [NICE[m] for m in models])
ax.set_xlabel("Δ AUC vs time-series baseline A  (95 % block-bootstrap CI)")
ax.set_title("Direction: no text block is reliably better than A")
ax.legend(loc="lower right", frameon=False, fontsize=8)
ax.annotate("GloVe (primary):\nrolling CI just above 0,\nHolm-adjusted p = %.2f" %
            rd.loc["C-glove|LGBM", "holm_p_delong_one"],
            xy=(rd.loc["C-glove|LGBM", "boot_dAUC"], ypos[models.index("C-glove|LGBM")] - .17),
            xytext=(0.13, ypos[models.index("C-glove|LGBM")] + 1.3), fontsize=7.5,
            arrowprops=dict(arrowstyle="-", color="#666", lw=0.7))
ax.set_xlim(-0.2, 0.25)

ax = axes[1]
vm = ["B|LGBM", "C-glove|LGBM", "C-entity|LGBM", "C-full|LGBM"]
yp = np.arange(len(vm))[::-1]
for y, m in zip(yp, vm):
    lo, hi = ci(rv.loc[m, "boot_dAUC_CI"])
    ax.plot([lo, hi], [y, y], color=TEXT, lw=2)
    ax.plot(rv.loc[m, "boot_dAUC"], y, "o", color=TEXT, ms=5.5, mec="white", mew=.8)
    ax.text(0.115, y, f"p={rv.loc[m, 'delong_p_one(B>A)']:.2f}", va="center", fontsize=7.5,
            color="#444")
ax.axvline(0, color=INK, lw=0.9)
ax.set_yticks(yp, [NICE[m] for m in vm])
ax.set_xlim(-0.12, 0.15)
ax.set_xlabel("Δ AUC vs A, rolling origin")
ax.set_title("Volatility: entities best, still n.s.")
fig.tight_layout()
fig.savefig(OUT / "t4_forest.png", dpi=220)
plt.close(fig)

# ------------------------------------------------------------------ 2. test period errors
t = pd.read_csv(RES / "test_daily.csv", parse_dates=["date"])
t = t.merge(headline_share().rename("iran"), left_on="date", right_index=True, how="left")
big = pd.read_csv(RES / "largest_mispredictions.csv", parse_dates=["date"]).head(8)
mon = pd.read_csv(RES / "monthly_accuracy.csv")
mon = mon[mon.n >= 10]

fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), gridspec_kw={"height_ratios": [1.5, 1]})
ax = axes[0]
ax2 = ax.twinx()
ax2.bar(t["date"], t["iran"] * 100, width=1.0, color="#e9d3c0", zorder=0)
ax2.set_ylabel("Iran / Hormuz headlines (% of day)", color="#a0663a", fontsize=8)
ax2.set_ylim(0, 100)
ax2.spines["right"].set_visible(True)
ax.set_zorder(ax2.get_zorder() + 1)
ax.patch.set_visible(False)
ax.plot(t["date"], t["usd_idr"], color=INK, lw=1.4)
m = t.set_index("date")
for j, (_, r) in enumerate(big.sort_values("date").iterrows()):
    d = r["date"]
    ax.plot(d, m.loc[d, "usd_idr"], "X", color=RED, ms=8, mec="white", mew=.6)
    ax.annotate(f"{d:%d %b}\n{r['move_bp_next']:+.0f} bp", (d, m.loc[d, "usd_idr"]),
                xytext=((-16 if j % 2 else 16) if d.month == 8 else 0, 10 if r["move_bp_next"] > 0 else -22), textcoords="offset points",
                ha="center", fontsize=6.8, color=RED)
ax.set_ylabel("JISDOR USD/IDR")
ax.set_title("Test period (Dec 2025 – Aug 2026): rupiah fell 9 %, biggest misses cluster after Iran-conflict news surged")
ax.set_ylim(16400, 18500)
ax.text(0.01, 0.92, "✕ = largest next-day moves the text model (C-glove) got wrong",
        transform=ax.transAxes, fontsize=7.5, color=RED)

ax = axes[1]
x = np.arange(len(mon))
ax.bar(x - .2, mon["acc_A"], .38, color=TIME, label="A  time series")
ax.bar(x + .2, mon["acc_C"], .38, color=TEXT, label="C  + GloVe news")
ax.plot(x, mon["up_share"], "k--", lw=1, marker="o", ms=3, label="share of UP days")
ax.axhline(.5, color="#888", lw=.6)
ax.set_xticks(x, pd.to_datetime(mon["month"]).dt.strftime("%b %y"))
ax.set_ylim(0, 1)
ax.set_ylabel("accuracy")
ax.legend(ncol=3, frameon=False, fontsize=8, loc="upper left")
ax.set_title("Monthly accuracy")
fig.tight_layout()
fig.savefig(OUT / "t4_test_errors.png", dpi=220)
plt.close(fig)

# ------------------------------------------------------------------ 3. diagnostics
s = json.load(open(RES / "task4_summary.json"))
t["iran_hi"] = t["iran"] > 0.10
P = pd.read_csv(RES / "rolling_predictions_direction.csv")
yv = P["target_up_next"].values
fig, axes = plt.subplots(1, 3, figsize=(10, 3.0))
ax = axes[0]
vals = [s["pred_up_share"]["actual"], s["pred_up_share"]["A"], s["pred_up_share"]["C"]]
ax.bar(["actual", "A", "C"], vals, color=[INK, TIME, TEXT], width=.6)
for i, v in enumerate(vals):
    ax.text(i, v + .02, f"{v:.0%}", ha="center", fontsize=8)
ax.set_ylim(0, .8)
ax.set_title("(a) Share of days called UP")
ax = axes[1]
g = t.groupby("iran_hi")[["a_ok", "c_ok"]].mean()
n = t.groupby("iran_hi").size()
xx = np.arange(2)
ax.bar(xx - .2, g["a_ok"], .38, color=TIME, label="A")
ax.bar(xx + .2, g["c_ok"], .38, color=TEXT, label="C")
for i in range(2):
    ax.text(i - .2, g["a_ok"].iloc[i] + .02, f"{g['a_ok'].iloc[i]:.0%}", ha="center", fontsize=7.5)
    ax.text(i + .2, g["c_ok"].iloc[i] + .02, f"{g['c_ok'].iloc[i]:.0%}", ha="center", fontsize=7.5)
ax.set_xticks(xx, [f"other days\n(n={n[False]})", f"Iran >10 % of\nheadlines (n={n[True]})"])
ax.set_ylim(0, .8)
ax.axhline(.5, color="#888", lw=.6)
ax.legend(frameon=False, fontsize=8)
ax.set_title("(b) Test accuracy by news regime")
ax = axes[2]
names = ["const 0.5", "A|LGBM", "C-glove|LGBM", "C-finbert|LGBM"]
br = [0.25] + [float(((P[c] - yv) ** 2).mean()) for c in names[1:]]
cols = [GREY, TIME, TEXT, TEXT]
ax.barh(["coin flip (p=0.5)", "A", "C-GloVe", "C-FinBERT"][::-1], br[::-1], color=cols[::-1],
        height=.6)
for i, v in enumerate(br[::-1]):
    ax.text(v + .001, i, f"{v:.3f}", va="center", fontsize=7.5)
ax.set_xlim(0.23, 0.285)
ax.set_xlabel("Brier (lower = better), rolling")
ax.set_title("(c) Best Brier ≈ a coin flip")
fig.tight_layout()
fig.savefig(OUT / "t4_diagnostics.png", dpi=220)
plt.close(fig)
print("figures ->", OUT)
