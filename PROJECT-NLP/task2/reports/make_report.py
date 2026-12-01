"""Builds reports/Task2_Report.pdf from results/ + reports/figures/.
Run after: python -m src.run_pipeline; python reports/make_figures.py; python reports/make_diagram.py"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)
from statsmodels.tsa.stattools import adfuller

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402
from src.features import headline_categories  # noqa: E402

RES, FIG = config.RESULTS, config.FIGURES
OUT = ROOT / "reports" / "Task2_Report.pdf"
TEAM = "SPPG Condongcatur"
MEMBERS = ("Rafaela Anabel Purba (24/547080/PA/23218)<br/>Aufaa Azzahra Aryawan (24/546854/PA/23215)<br/>"
           "Aurora Cindita Syachbudtari (24/532921/PA/22554)")

mv = pd.read_csv(RES / "metrics_val.csv")
mt = pd.read_csv(RES / "metrics_test.csv")
summ = json.load(open(RES / "run_summary.json"))
exs = pd.read_csv(RES / "arimax_exog_selection.csv")
sp = summ["splits"]
order = tuple(summ["arima_order"])
df = pd.read_csv(config.DATA_PROCESSED / "full_features.csv", parse_dates=["date"])
adf_p = adfuller(df.loc[df.split == "train", "ret"].dropna())[1]
aligned = pd.read_parquet(config.DATA_INTERIM / "headlines_aligned.parquet", columns=["headline"])
cat_share = headline_categories(aligned["headline"]).mean()
corpus_sum = json.load(open(RES / "corpus_summary.json")) if (RES / "corpus_summary.json").exists() else None

ss = getSampleStyleSheet()
INK = colors.HexColor("#0b0b0b")
INK2 = colors.HexColor("#52514e")
GRID = colors.HexColor("#d9d8d2")
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=14, spaceBefore=10, spaceAfter=6, textColor=INK, keepWithNext=1)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=11.5, spaceBefore=8, spaceAfter=4, textColor=INK, keepWithNext=1)
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9.6, leading=13.4, spaceAfter=5)
BL = ParagraphStyle("BL", parent=B, leftIndent=12, bulletIndent=2, spaceAfter=2.5)
CAP = ParagraphStyle("CAP", parent=B, fontSize=8.2, textColor=INK2, alignment=TA_CENTER, spaceAfter=8)
TC = ParagraphStyle("TC", parent=B, fontSize=8, leading=10, spaceAfter=0)
TITLE = ParagraphStyle("T", parent=ss["Title"], fontSize=18, leading=22, spaceAfter=4)
SUB = ParagraphStyle("S", parent=B, alignment=TA_CENTER, textColor=INK2, fontSize=10)


def P(t, s=B):
    return Paragraph(t, s)


def bullets(items):
    return [Paragraph(i, BL, bulletText="•") for i in items]


def table(data, widths, highlight_rows=()):
    rows = [[Paragraph(str(c), TC) for c in r] for r in data]
    t = Table(rows, colWidths=widths, repeatRows=1)
    st = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef4fc")),
          ("LINEBELOW", (0, 0), (-1, 0), 0.8, INK2),
          ("LINEBELOW", (0, 1), (-1, -1), 0.3, GRID),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    for r in highlight_rows:
        st.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#fdeee6")))
    t.setStyle(TableStyle(st))
    return t


def img(path, width_cm):
    from PIL import Image as PILImage
    w, h = PILImage.open(path).size
    return Image(str(path), width=width_cm * cm, height=width_cm * cm * h / w)


def f(x, d=3):
    return "–" if pd.isna(x) else f"{x:.{d}f}"


def role(model, feats):
    if feats == "none" or model in ("Persistence", "Majority"):
        return "naive"
    return "baseline" if feats == "market" else "combined"


def clf_rows(m):
    c = m[m.track == "classification"]
    out = [["Model", "Features", "Role", "Acc.", "Macro-F1", "MCC", "AUC", "p (acc>0.5)"]]
    hl = []
    for i, (_, r) in enumerate(c.iterrows(), start=1):
        rl = role(r.model, r.features)
        if rl == "combined":
            hl.append(i)
        out.append([r.model, r.features, rl, f(r.Accuracy), f(r.MacroF1), f(r.MCC), f(r.AUC),
                    f(r["p_binom(acc>0.5)"])])
    return out, hl


def reg_rows(m):
    out = [["Model", "Features", "Role", "RMSE (bp)", "MAE (bp)", "Dir. Acc."]]
    hl = []
    for i, r in enumerate(m[m.track == "regression"].itertuples(), start=1):
        rl = "naive" if r.features == "none" else ("baseline" if r.features == "market" else "combined")
        if rl == "combined":
            hl.append(i)
        out.append([r.model, r.features, rl, f(r.RMSE_bp, 2), f(r.MAE_bp, 2), f(r.DirAcc)])
    return out, hl


def g(m, model, feats, col):
    return m[(m.model == model) & (m.features == feats)][col].iloc[0]


A = f"ARIMA{order}"
ex = summ["arimax_exog_set"]
rw_te, ar_te = g(mt, "RandomWalk (0)", "none", "RMSE_bp"), g(mt, A, "market", "RMSE_bp")
arx_te = g(mt, f"ARIMAX{order}", ex, "RMSE_bp")
maj_te = g(mt, "Majority", "none", "Accuracy")
clf_te = mt[(mt.track == "classification") & (mt.model.isin(["LogReg", "GBM"]))]
best_f1_te = clf_te.sort_values("MacroF1", ascending=False).iloc[0]
best_auc_te = clf_te.sort_values("AUC", ascending=False).iloc[0]
clf_va = mv[(mv.track == "classification") & (mv.model.isin(["LogReg", "GBM"]))]
best_va = clf_va.sort_values("MacroF1", ascending=False).iloc[0]
lsa = summ["lsa_top_terms"]

story = [P("Global Geopolitical Event Prediction:<br/>Impact on USD Exchange Rates", TITLE),
         P("Task 2 — Pipeline Proposal &amp; Baseline Experimentation (revised)", SUB),
         P(f"Team {TEAM}", SUB), P(MEMBERS, SUB),
         P('Code and data: <link href="https://github.com/aufaarya/PROJECT-NLP/tree/main/PROJECT-NLP/task2" color="#2a78d6">github.com/aufaarya/PROJECT-NLP/tree/main/PROJECT-NLP/task2</link>', SUB), Spacer(1, 10)]

# ------------------------------------------------------------------ summary
story += [P("Summary", H1), P(
    f"We predict the <b>next trading day's</b> move of Bank Indonesia's <b>JISDOR USD/IDR</b> rate "
    f"from <b>GDELT</b> geopolitical news, using exactly the two datasets produced in Task 1 "
    f"(Sep 2021 – Sep 2026, BI trading days, 16:00 WIB alignment rule). GDELT carries no article "
    f"text, so we recover the headline from each article's URL ({summ['aligned_headlines']:,} aligned "
    f"headlines from 84 international outlets). The task is formulated as <b>binary direction</b> "
    f"(UP/DOWN, primary) and <b>regression</b> of the next-day log return (secondary). NLP features are "
    f"classical only: a transparent five-category <b>keyword lexicon</b> (volume, mix, news-shock), "
    f"<b>VADER</b> sentiment and <b>TF-IDF → LSA</b> topics; no embeddings or transformers. Baselines "
    f"use exchange-rate history only (random walk, majority, persistence, {A}, LogReg/GBM); combined "
    f"models add the NLP features (ARIMAX, LogReg/GBM). On a strictly chronological held-out test set "
    f"({sp['test']['start']} – {sp['test']['end']}, {sp['test']['rows']} days) no model clearly beats the "
    f"'always UP' rule ({maj_te:.3f}; the best, LogReg on market features at {g(mt, 'LogReg', 'market', 'Accuracy'):.3f}, "
    f"is one day ahead and mostly predicts UP) and none is distinguishable from chance once the 58 % UP base rate "
    f"is taken into account. News features help on validation (best macro-F1 {best_va.MacroF1:.3f}, "
    f"{best_va.model} {best_va.features}) and raise macro-F1 on test, which motivates the richer text "
    f"representations of Task 3.")]

story += [P("Continuity with Task 1", H2), P(
    "This revision replaces our earlier Task 2 draft, which had been prototyped on a different "
    "dataset (NYT article counts and the FRED broad dollar index) and therefore did not continue "
    "from our Task 1 deliverable or follow the course's Bank Indonesia target. Every number in this "
    "report is computed from the Task 1 outputs: <font face='Courier'>news_cleaned.parquet</font> "
    "(GDELT) and <font face='Courier'>bi_usd_cleaned.csv</font> (JISDOR). The Task 1 table is already "
    "on the BI trading-day calendar, so no price is forward-filled and no weekend row carries a fake "
    "0 % move. The split, targets and features defined here are the ones Task 3 builds on.")]

# ------------------------------------------------------------------ 1 formulation
story += [P("1. Task formulation", H1), P("1.1 Target variable", H2), *bullets([
    "<b>Primary — binary classification:</b> UP(t+1) = 1 if r(t+1) &gt; 0, else 0, with "
    "r(t+1) = ln P(t+1) − ln P(t) the next BI trading day's log return of JISDOR. UP means the dollar "
    "strengthens and the rupiah weakens. Direction is what a hedging decision needs and is robust to "
    "the fat-tailed return distribution.",
    "<b>Secondary — regression:</b> r(t+1) itself, so ARIMA/ARIMAX can also be judged on the size of "
    "the error (RMSE/MAE in basis points).",
    "<b>Timing:</b> row t holds prices up to P(t) and news aligned to day t by the Task 1 rule "
    "(published up to 16:00 WIB on t, or after the cut-off / on the weekend or holiday that ends on t). "
    "Every feature is known at the end of day t, strictly before the target period. Rolling statistics "
    "use past windows only (shift 1); the notebook checks that truncating the data after day t leaves "
    "day t's features unchanged.",
])]

story += [P("1.2 Chronological split", H2), table([
    ["Split", "Period", "Trading days", "UP share", "Used for"],
    ["Train (70 %)", f"{sp['train']['start']} → {sp['train']['end']}", sp['train']['rows'], f"{sp['train']['up_share']:.3f}", "parameters, ARIMA order (AIC), scalers, TF-IDF vocabulary + SVD"],
    ["Validation (15 %)", f"{sp['val']['start']} → {sp['val']['end']}", sp['val']['rows'], f"{sp['val']['up_share']:.3f}", "hyper-parameters, ARIMAX exogenous-set choice"],
    ["Test (15 %)", f"{sp['test']['start']} → {sp['test']['end']}", sp['test']['rows'], f"{sp['test']['up_share']:.3f}", "evaluated once, after refitting on train + val"],
], [2.6 * cm, 4.6 * cm, 2.2 * cm, 1.7 * cm, 6.2 * cm]),
    P("No shuffling. The first 20 trading days are warm-up for the rolling features, so training "
      f"starts on {sp['train']['start']}. Files: <font face='Courier'>data/processed/{{train,val,test}}.csv</font>.", CAP),
    img(FIG / "jisdor_split.png", 16.5),
    P("Figure 1. JISDOR USD/IDR with the chronological split. The test period is a depreciation phase "
      f"({sp['test']['up_share']:.0%} UP days).", CAP)]

story += [P("1.3 Evaluation metrics", H2), *bullets([
    "<b>Accuracy</b> (directional accuracy): the headline number, read against 50 % and against the 'always UP' rule.",
    "<b>Macro-F1</b>: penalises a model that only predicts one class; it is also our model-selection criterion on validation.",
    f"<b>MCC</b>: 0 for any constant or random predictor, so it cannot be gamed by the shift in class balance (validation {sp['val']['up_share']:.0%} UP, test {sp['test']['up_share']:.0%} UP).",
    "<b>ROC-AUC</b>: quality of the predicted probabilities, independent of the 0.5 threshold.",
    "<b>One-sided binomial test</b> of accuracy &gt; 50 %: with ~178 test days the 95 % noise band is about ±7 points. Because the test set is 58 % UP, a constant predictor also 'passes' this test, so it is read together with MCC.",
    "<b>RMSE / MAE</b> (bp) for the regression track, always compared with the random walk (forecast = 0).",
])]

# ------------------------------------------------------------------ 2 NLP
story += [P("2. NLP feature extraction and justification", H1), P("2.1 Which text field?", H2), P(
    "Task 1's GDELT records contain coded events (actors, CAMEO code, tone, number of sources) and the "
    "<b>source URL</b>, but no article text: the <font face='Courier'>event_text</font> column is a "
    "synthetic string of codes. Full body text would require scraping hundreds of thousands of pages, "
    "with paywalls, copyright and reproducibility problems. Almost every news site, however, writes the "
    "<b>headline into the URL slug</b> "
    "(<font face='Courier' size=8>reuters.com/world/europe/russia-launches-massive-missile-strike-kyiv-2022-10-10/</font> "
    "→ 'russia launches massive missile strike kyiv'). We therefore use <b>headlines</b>: they are short, "
    "dense and written to state the event, which is what moves risk sentiment. Entities are left to Task 3 "
    "(GDELT actor fields).")]
story += [P("Headline recovery and filtering (src/news_corpus.py):", B), *bullets([
    "keep 84 internationally read English-language outlets (wires, finance, major US/UK/European, Middle East and Asia-Pacific titles incl. Indonesian English outlets); local outlets add crime and local-politics noise coded as 'conflict';",
    "slug → headline: take the path segment with the most alphabetic words; strip extensions, IDs and dates; keep 5–30 words;",
    "collapse events → articles (one row per URL), timestamp = earliest GDELT DATEADDED (UTC) → WIB, align to BI days with the Task 1 rule, drop syndicated duplicates within a day;",
    f"result: {summ['aligned_headlines']:,} aligned headlines (median {df.total_articles.median():.0f} per trading day). "
    f"For VADER and TF-IDF we keep the <b>60 most widely covered</b> headlines per day (ranked by GDELT NumSources; "
    f"{summ['corpus_headlines']:,} headlines), so each day has the same input size and the most-reported stories dominate.",
])]

story += [P("2.2 Lexicon features: volume, mix and shock (19 features)", H2), P(
    "Each headline is matched against a transparent keyword lexicon for five categories (multi-label, "
    "matched at the start of a word, so inflections such as 'sanctions' or 'elections' count):"),
    table([["Category", "Keywords", "% of headlines"]] + [
        [c.replace("_", " "), ", ".join(config.CATEGORY_KEYWORDS[c]), f"{cat_share[c]:.1%}"]
        for c in config.CATEGORIES], [3.2 * cm, 9.5 * cm, 2.6 * cm]),
    Spacer(1, 4), *bullets([
        "<b>log1p volume</b> per category and in total, divided by the calendar days in the bucket (a Monday holds Sat + Sun + Mon);",
        "<b>category share</b> of the day's headlines: the <i>mix</i> of news, independent of how much GDELT records overall;",
        "<b>news-shock z-score</b>: today's log volume against its mean and std over the previous 20 trading days (past only). "
        "Markets price <i>surprises</i>, not the steady background of war coverage. Example: 25 Feb 2022, the day after Russia's "
        "invasion, military shock z = 5.0; 2 Mar 2026 (Iran/Hormuz escalation) z = 4.0;",
        "the same log volume and shock for Task 1's all-source <b>GDELT event count</b>.",
    ]), P("Why a lexicon first: FX reacts to <i>risk and uncertainty</i> (safe-haven flows into the dollar), "
          "which is closer to 'how much alarming news of type X' than to positive/negative tone, and every "
          "feature can be traced back to the words that produced it.")]
story += [img(FIG / "lexicon_volume.png", 16.5),
          P("Figure 2. Monthly category shares (top) and the daily military-conflict shock (bottom); "
            "dashed line = z = 2.", CAP)]

story += [P("2.3 Text features: VADER and TF-IDF / LSA (13 features)", H2), *bullets([
    f"<b>VADER</b> compound score per headline → daily mean tone, share negative (≤ −0.05) and share positive "
    f"(≥ 0.05). VADER is a rule-based lexicon tuned for short, headline-like text. {summ['vader_neg_share']:.0%} of "
    f"headlines score negative and {summ['vader_pos_share']:.0%} positive, as expected for conflict news.",
    "<b>TF-IDF</b> (uni- and bi-grams, English stop-words, sublinear TF, min_df = 5, max_df = 0.5) → <b>TruncatedSVD "
    "(LSA)</b> with 10 components → daily mean loadings. Vocabulary and SVD are fit on <b>train-period headlines "
    "only</b>. Top terms of the first components: "
    + "; ".join(f"<i>{k}</i>: {', '.join(v[:4])}" for k, v in list(lsa.items())[:5]) + ".",
    "Loughran–McDonald was considered; it is built for financial filings and matches few words in conflict headlines.",
    "Per course rules, <b>no pre-trained embeddings or transformer models</b> are used.",
])]

# ------------------------------------------------------------------ 3 architecture
story += [KeepTogether([P("3. Pipeline architecture", H1), img(FIG / "pipeline_diagram.png", 17.5),
                        P("Figure 3. End-to-end Task 2 pipeline. Blue = Task 1 data, orange = NLP path, "
                          "green = history-only path.", CAP)]),
          table([["Module", "Responsibility"],
                 ["src/config.py", "paths, outlet whitelist, lexicon, alignment rule, windows, split ratios, seed"],
                 ["src/news_corpus.py", "GDELT events → URL-slug headlines → filter → align (16:00 WIB) → top-60 corpus"],
                 ["src/data_prep.py", "BI trading-day table, next-day targets, chronological split"],
                 ["src/features.py", "market features, lexicon volume / mix / shock, VADER + TF-IDF/LSA"],
                 ["src/models.py", "ARIMA order search (AIC), frozen-parameter walk-forward ARIMA/ARIMAX, LogReg/GBM tuned on validation"],
                 ["src/evaluate.py", "regression and classification metrics, binomial test"],
                 ["src/run_pipeline.py", "runs everything, writes data/processed/ and results/"]],
                [4.2 * cm, 13.1 * cm])]

# ------------------------------------------------------------------ 4 models & results
story += [P("4. Baseline and combined models", H1), *bullets([
    "<b>Random walk</b> (predict r = 0), <b>Majority</b> class (= 'always UP' here) and <b>Persistence</b> (tomorrow = today's direction).",
    f"<b>{A}</b>: baseline time-series model on log returns (ADF p = {adf_p:.0e}, so d = 0). Order chosen by AIC over "
    f"p, q ∈ {{0..3}} on train; parameters are frozen and one-step forecasts are produced by running the Kalman "
    f"filter forward (walk-forward, no look-ahead).",
    f"<b>ARIMAX{order}</b>: same order plus news features of day t as exogenous regressors. Four exogenous sets were "
    f"compared on validation RMSE: " + ", ".join(f"{r.exog_set} {r.val_RMSE_bp:.2f} bp" for r in exs.itertuples())
    + f"; '<b>{ex}</b>' won.",
    "<b>Logistic regression</b> (standardised, C tuned) and <b>gradient boosting</b> (depth, learning rate, iterations tuned) "
    "on four feature sets: market only (baseline), market + lexicon, market + text, market + lexicon + text (combined). "
    "Hyper-parameters are chosen by validation macro-F1; the model is then refit on train + val and scored once on test.",
])]

rr, hl = reg_rows(mt)
story += [KeepTogether([P("4.1 Test results — regression (next-day log return)", H2),
                        table(rr, [3.6 * cm, 2.8 * cm, 2 * cm, 2.5 * cm, 2.5 * cm, 2.3 * cm], highlight_rows=hl),
                        P(f"Random walk {rw_te:.2f} bp, {A} {ar_te:.2f} bp, ARIMAX {arx_te:.2f} bp. ARIMA is marginally "
                          f"better than 'no change'; adding news shocks does not reduce the error further.", CAP)])]

cr, hl = clf_rows(mt)
story += [KeepTogether([P("4.2 Test results — direction (UP/DOWN)", H2),
                        table(cr, [3.2 * cm, 3.0 * cm, 1.9 * cm, 1.3 * cm, 1.7 * cm, 1.3 * cm, 1.3 * cm, 1.9 * cm], highlight_rows=hl),
                        P("Orange rows = combined (history + NLP) models.", CAP)]),
          img(FIG / "test_classification.png", 17),
          P("Figure 4. Test accuracy and MCC; grey = naive, blue = history only, orange = history + NLP.", CAP)]

cr_v, hl_v = clf_rows(mv)
story += [KeepTogether([P("4.3 Validation results — direction", H2),
                        table(cr_v, [3.2 * cm, 3.0 * cm, 1.9 * cm, 1.3 * cm, 1.7 * cm, 1.3 * cm, 1.3 * cm, 1.9 * cm], highlight_rows=hl_v)])]

# ------------------------------------------------------------------ 5 discussion
lr_m, lr_l = g(mt, "LogReg", "market", "MacroF1"), g(mt, "LogReg", "market+lexicon", "MacroF1")
gb_m, gb_l = g(mt, "GBM", "market", "MacroF1"), g(mt, "GBM", "market+lexicon", "MacroF1")
lr_m_acc = g(mt, "LogReg", "market", "Accuracy")
story += [P("5. Interpretation, limitations and next steps", H1), *bullets([
    f"<b>No reliable edge yet.</b> 'Always UP' scores {maj_te:.3f} on test because the rupiah depreciated through "
    f"the period. LogReg on market features reaches {lr_m_acc:.3f}, but mostly by predicting UP (macro-F1 {lr_m:.3f}). "
    "Binomial p-values below 0.05 here reflect the 58 % base rate, not skill; MCC stays below 0.1 for every model.",
    f"<b>News helps the balance of predictions, not accuracy.</b> Adding lexicon features raises test macro-F1 from "
    f"{lr_m:.3f} to {lr_l:.3f} (LogReg) and from {gb_m:.3f} to {gb_l:.3f} (GBM). On validation the best model is "
    f"{best_va.model} with {best_va.features} (macro-F1 {best_va.MacroF1:.3f}, accuracy {best_va.Accuracy:.3f}, "
    f"binomial p = {best_va['p_binom(acc>0.5)']:.3f}). The best test AUC is {best_auc_te.AUC:.3f} "
    f"({best_auc_te.model}, {best_auc_te.features}). With ~178 days per split these gaps are inside the noise band, "
    "so we do <b>not</b> claim support for the hypothesis; that test is Task 4.",
    "<b>Text features are noisy in this form.</b> Adding VADER + LSA on top of the lexicon lowers validation scores: "
    "the 10 LSA axes explain only "
    f"{summ['lsa_explained_variance']:.1%} of TF-IDF variance and mostly track <i>which story</i> is in the news "
    "(Ukraine, Gaza, US courts, North Korea), which shifts from year to year.",
    "<b>Limitations.</b> URL slugs are truncated, lower-case headlines; the prefix match lets 'war' also catch 'warns' or 'warren', over-counting military conflict by about 2 points of headlines; counts measure <i>how much</i> news there is, "
    f"not <i>who</i> is involved; the outlet whitelist is international, so Indonesia-specific news is thin; "
    "the 16:00 WIB cut-off delays some late news by a day (conservative, never early).",
    "<b>Task 3 plan:</b> (1) learned text representations (static Word2Vec/GloVe vs contextual MiniLM/FinBERT) pooled "
    "into a few interpretable daily features; (2) topic models and entity filtering using GDELT actors; "
    "(3) fusion strategies (early, late, attention); (4) a volatility target, where geopolitical news is more "
    "likely to matter than for direction; (5) rolling-origin evaluation to reduce the variance of the comparison.",
])]

story += [P("Appendix — repository layout and how to run", H2), P(
    "Repository: <link href='https://github.com/aufaarya/PROJECT-NLP/tree/main/PROJECT-NLP/task2' color='#2a78d6'>https://github.com/aufaarya/PROJECT-NLP/tree/main/PROJECT-NLP/task2</link><br/>"
    "<font face='Courier' size=8>data/raw/ (Task 1 outputs: bi_usd_cleaned.csv, daily_aligned_dataset.csv, GDELT sample) • "
    "data/processed/ (train.csv, val.csv, test.csv, full_features.csv, headline corpus) • src/ (modules above) • "
    "notebook/task2_eda_and_baselines.ipynb • results/ (metrics_val.csv, metrics_test.csv, predictions_*.csv, "
    "arima_order_search.csv, arimax_exog_selection.csv, arimax_coefficients.csv, run_summary.json) • "
    "reports/ (this PDF, figures)</font><br/>"
    "Run: <font face='Courier'>pip install -r requirements.txt; python -m src.news_corpus; python -m src.run_pipeline; "
    "python reports/make_figures.py; python reports/make_diagram.py; python reports/make_report.py</font>")]


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(INK2)
    canvas.drawString(2 * cm, 1.2 * cm, "NLP Project — Task 2: Pipeline Proposal & Baseline Experimentation")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"{doc.page}")
    canvas.restoreState()


doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=1.9 * cm, rightMargin=1.9 * cm,
                        topMargin=1.7 * cm, bottomMargin=1.8 * cm, title="Task 2 Report",
                        author=f"Team {TEAM}")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("saved", OUT)
