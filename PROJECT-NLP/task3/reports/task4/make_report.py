"""Builds reports/task4/Task4_Final_Report.pdf (Task 1-3 synthesis + Task 4 hypothesis test).
    python -m src.task4_hypothesis && python reports/task4/make_figures.py
    python reports/task4/make_report.py
"""
import json
from pathlib import Path

import pandas as pd
from PIL import Image as PI
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

TEAM = "SPPG Condongcatur"
MEMBERS = ("Rafaela Anabel Purba (24/547080/PA/23218) &nbsp;·&nbsp; "
           "Aufaa Azzahra Aryawan (24/546854/PA/23215) &nbsp;·&nbsp; "
           "Aurora Cindita Syachbudtari (24/532921/PA/22554)")

ROOT = Path(__file__).resolve().parents[2]
RES, R4 = ROOT / "results", ROOT / "results" / "task4"
FIG3, FIG4, FIG2 = ROOT / "reports" / "figures", ROOT / "reports" / "task4" / "figures", \
    ROOT / "reports" / "task2" / "figures"
OUT = ROOT / "reports" / "task4" / "Task4_Final_Report.pdf"

abl = pd.read_csv(RES / "ablation_all.csv")
roll3 = pd.read_csv(RES / "rolling_origin.csv")
ho = pd.read_csv(R4 / "tests_heldout_direction.csv").set_index("model")
ro = pd.read_csv(R4 / "tests_rolling.csv")
rd = ro[ro.track == "direction"].set_index("model")
rv = ro[ro.track == "volatility"].set_index("model")
reg = pd.read_csv(RES / "regression_metrics.csv")
s4 = json.load(open(R4 / "task4_summary.json"))
big = pd.read_csv(R4 / "largest_mispredictions.csv")
regimes = pd.read_csv(R4 / "regimes.csv")
corp = json.load(open(RES / "corpus_summary.json"))

# ------------------------------------------------------------------ styles
ss = getSampleStyleSheet()
NAVY = colors.HexColor("#1d3557")
B = ParagraphStyle("b", parent=ss["BodyText"], fontName="Helvetica", fontSize=9.4, leading=12.6,
                   alignment=TA_JUSTIFY, spaceAfter=4)
BL = ParagraphStyle("bl", parent=B, leftIndent=11, bulletIndent=1, spaceAfter=2)
H1 = ParagraphStyle("h1", parent=B, fontName="Helvetica-Bold", fontSize=13, leading=16,
                    spaceBefore=10, spaceAfter=5, textColor=NAVY, alignment=0)
H2 = ParagraphStyle("h2", parent=B, fontName="Helvetica-Bold", fontSize=10.2, leading=13,
                    spaceBefore=6, spaceAfter=3, alignment=0)
CAP = ParagraphStyle("cap", parent=B, fontSize=8, leading=10, textColor=colors.HexColor("#444"),
                     alignment=0, spaceAfter=8)
TC = ParagraphStyle("tc", parent=B, fontSize=8, leading=9.6, alignment=0, spaceAfter=0)
TITLE = ParagraphStyle("t", parent=B, fontName="Helvetica-Bold", fontSize=17, leading=21,
                       alignment=TA_CENTER, textColor=NAVY, spaceAfter=3)
SUB = ParagraphStyle("s", parent=B, fontSize=10, leading=13, alignment=TA_CENTER, spaceAfter=2)
BOX = ParagraphStyle("box", parent=B, fontSize=9.4, leading=12.6, spaceAfter=0)


import matplotlib
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
pdfmetrics.registerFont(TTFont("DejaVu", str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf")))


def fx(t):
    t = str(t)
    for ch in ("Δ", "r̂", "★", "✕"):
        t = t.replace(ch, f"<font name='DejaVu'>{ch}</font>")
    return t


def P(t, st=B):
    return Paragraph(fx(t), st)


def bullets(items):
    return [Paragraph(fx(t), BL, bulletText="•") for t in items]


def table(rows, widths, hl=(), fs=None, bold_first_col=False):
    data = [[Paragraph(fx(c), TC) for c in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1)
    st = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dfe7f1")),
          ("LINEBELOW", (0, 0), (-1, 0), 0.7, colors.HexColor("#555")),
          ("LINEBELOW", (0, -1), (-1, -1), 0.5, colors.HexColor("#999")),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 1.8), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.8)]
    for r, c in hl:
        st.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor(c)))
    t.setStyle(TableStyle(st))
    return t


def img(path, width):
    w, h = PI.open(path).size
    return Image(str(path), width=width, height=width * h / w)


def box(flow, bg="#fff4e6", border="#d9822b"):
    t = Table([[flow]], colWidths=[17 * cm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(bg)),
                           ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor(border)),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                           ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    return t


f3 = lambda x: "–" if pd.isna(x) else f"{x:.3f}"
f2 = lambda x: "–" if pd.isna(x) else f"{x:.2f}"
pv = lambda x: "<0.001" if x < 0.001 else f"{x:.3f}"


def ab(mid, split="test", track="direction"):
    r = abl[(abl.track == track) & (abl.split == split) & (abl.model_id == mid)]
    return r.iloc[0] if len(r) else None


rmean = roll3.groupby("model_id")["AUC"].mean()
prim_h, prim_r = ho.loc["C-glove|LGBM"], rd.loc["C-glove|LGBM"]
ent_v = rv.loc["C-entity|LGBM"]
iran_acc = None

# ------------------------------------------------------------------ content
story = []
story += [P("Do Geopolitical Headlines Predict the Rupiah?", TITLE),
          P("Global Geopolitical Event Prediction: Impact on USD Exchange Rates — Final Report (Task 4)", SUB),
          P(f"Team <b>{TEAM}</b> &nbsp;·&nbsp; {MEMBERS}", SUB),
          P("Natural Language Processing Project · December 2026", SUB), Spacer(1, 8)]

story.append(box(P(
    "<b>Abstract.</b> We test whether global geopolitical news improves next-day prediction of Bank "
    "Indonesia's JISDOR USD/IDR rate beyond what the exchange-rate history already gives. From 10.6 M GDELT "
    "events (Sep 2021 – Sep 2026) we recover 71,520 headlines (60 most widely covered stories per BI trading "
    "day, 84 international outlets) and align them to 1,181 trading days with a 16:00 WIB cut-off. A "
    "time-series baseline (lagged returns, volatility, momentum; LightGBM / logistic regression / ARIMA) is "
    "compared with multimodal models that add a Task 2 lexicon block, static embeddings (Word2Vec, GloVe), "
    "contextual embeddings (MiniLM, FinBERT), topics, entity filtering and three fusion strategies. "
    f"<b>Verdict: the hypothesis is disproven for direction.</b> The pre-specified NLP model (GloVe + market, "
    f"chosen on validation) scores {prim_h['acc_B']:.3f} test accuracy against {prim_h['acc_A']:.3f} for the "
    f"baseline (McNemar p = {prim_h['mcnemar_p_mcnemar']:.2f}); its AUC gain is not significant on the test set "
    f"(DeLong p = {prim_h['delong_p_one(B>A)']:.2f}) nor over six rolling folds after Holm correction "
    f"(p = {prim_r['holm_p_delong_one']:.2f}), and no model beats a coin flip on Brier score. For a volatility "
    f"target, entity-filtered news gives the best AUC ({ent_v['delong_auc_B']:.3f} vs {ent_v['delong_auc_A']:.3f}), "
    f"but this is not significant either (p = {ent_v['delong_p_one(B>A)']:.2f}). Error analysis shows why: "
    "the test period is dominated by Iran-conflict headlines that were rare in training (2.6 % → 10 % of the corpus), "
    "only 0.45 % of headlines mention Indonesia at all, and the text model inherited the training-period base rate "
    "and under-called a 9 % rupiah depreciation.", BOX)))
story.append(Spacer(1, 6))

# 1 -----------------------------------------------------------------
story.append(P("1. Introduction", H1))
story.append(P(
    "Exchange rates react to geopolitical shocks through safe-haven flows: when risk rises, investors buy "
    "dollars and sell emerging-market currencies such as the rupiah. The project asks whether this can be "
    "<i>predicted</i> from news text, one trading day ahead, using only information available before the "
    "Bank Indonesia JISDOR fixing. The scope is five years (1 Sep 2021 – 1 Sep 2026), English-language global "
    "news recovered from GDELT, and the official BI JISDOR USD/IDR rate as the target."))
story.append(P("<b>Research questions.</b>"))
story += bullets([
    "<b>RQ1</b> Does adding NLP features to exchange-rate history improve out-of-sample prediction of the next-day USD/IDR move?",
    "<b>RQ2</b> Which text representation works best: static (Word2Vec, GloVe) or contextual transformer (MiniLM, FinBERT), general or finance-domain?",
    "<b>RQ3</b> Which fusion strategy (early, late, attention) combines text and time series most reliably?",
    "<b>RQ4</b> Is news more informative about <i>how much</i> the rupiah moves (volatility) than about <i>which way</i> (direction)?"])
story.append(box(P(
    "<b>Formal hypothesis.</b> <b>H1:</b> a model using geopolitical-news features together with exchange-rate history "
    "predicts the next-day direction of USD/IDR better out of sample than the same model using exchange-rate history "
    "alone. <b>H0:</b> it does not. <b>Test:</b> primary pair A|LGBM (time series) vs C-glove|LGBM (time series + GloVe "
    "news block), fixed in Task 3 by validation macro-F1 <i>before</i> the test set was opened; one-sided tests at "
    "α = 0.05 (McNemar on accuracy, DeLong on AUC, Diebold–Mariano on Brier and log loss), with Holm correction "
    "when every text block is compared with A. Secondary target: high next-day volatility.",
    BOX), bg="#eef3fa", border="#1d3557"))

# 2 -----------------------------------------------------------------
story.append(P("2. Data Pipeline (Task 1 summary)", H1))
story.append(P(
    "<b>News source.</b> We use the GDELT 2.0 Event database rather than scraping individual sites: it is "
    "large, machine-readable and reproducible, and every event carries actors, CAMEO event code, tone, "
    "Goldstein score, number of covering sources and the source URL. The 2.19 GB TSV (22 columns) is read in "
    "100,000-row chunks, filtered to the analysis window, records with neither an event ID nor a URL are "
    "dropped, and events are de-duplicated on GlobalEventID (fallback key source | actor1 | event code | actor2 "
    "| date, keeping the earliest record). This leaves 10,601,190 unique events out of 10,623,426 raw rows. "
    "Text fields are stripped of HTML and whitespace, and numeric fields (GoldsteinScale, NumMentions, "
    "NumSources, NumArticles, AvgTone) are converted to numbers."))
story.append(P(
    "<b>From events to headlines (Task 3).</b> GDELT has no article text, but most news sites put the headline "
    "in the URL slug (<i>/russia-launches-massive-missile-strike-kyiv-2022-10-10/</i>). We keep CAMEO root "
    "codes 10–20 (demand … mass violence) and 84 whitelisted international outlets (wires, financial press, "
    "major international dailies) and recover 5–30-word slugs. Local outlets are excluded because a city "
    f"crime story coded as 'assault' is not an FX driver. This yields {corp['articles_with_headline']:,} "
    "headlines. Syndicated duplicates are removed per day and the 60 headlines with the most covering "
    f"sources are kept, giving <b>{corp['corpus_rows']:,} headlines over {corp['days_covered']:,} days</b>."))
story.append(P(
    "<b>Temporal alignment.</b> UTC timestamps (DATEADDED; SQLDATE at 00:00 UTC as fallback) are converted to "
    "Asia/Jakarta (WIB) because BI publishes JISDOR in local time. Rules: published ≤ 16:00 WIB on a BI day → "
    "same day; after 16:00 → next BI day; weekend or holiday → next BI day; no valid BI date → dropped. Every "
    "record keeps an <i>alignment_reason</i> label so the rule is auditable. On trading day t the model "
    "therefore only sees news that existed before the fixing it is predicting <i>from</i>, and the target is "
    "the move to t+1."))
ar = corp["align_reasons"]
tot = sum(ar.values())
story.append(table([
    ["Parameter", "Value"],
    ["Analysis window", "1 Sep 2021 – 1 Sep 2026 (JISDOR: 1,202 observations, 1,181 usable trading days)"],
    ["Raw GDELT events → unique cleaned events", "10,623,426 → 10,601,190"],
    ["Whitelisted outlets / usable headlines", f"84 / {corp['articles_with_headline']:,} (5–30-word URL slug, 1 row per URL)"],
    ["Final corpus", f"{corp['corpus_rows']:,} headlines, top-60 per day by NumSources, {corp['days_covered']:,} days"],
    ["Alignment reasons (headlines)", f"same day ≤16:00 {ar['same_day_before_cutoff'] / tot:.0%} · after cut-off "
                                      f"{ar['after_cutoff'] / tot:.0%} · weekend/holiday {ar['weekend_or_holiday'] / tot:.0%}"],
    ["Split (chronological 70/15/15)", "train 2021-09-29 → 2025-02-25 (826 d) · val → 2025-11-25 (177 d) · test → 2026-08-31 (178 d)"],
], [5.2 * cm, 11.8 * cm]))
story.append(P("Table 1. Final dataset parameters.", CAP))

# 3 -----------------------------------------------------------------
story.append(P("3. Methodology and Baselines (Task 2 summary)", H1))
story.append(P(
    "<b>Task formulation.</b> Row t holds prices up to P<sub>t</sub> and news aligned to day t. The primary "
    "target is binary direction, UP<sub>t+1</sub> = 1[r<sub>t+1</sub> &gt; 0] with r<sub>t+1</sub> = "
    "ln(P<sub>t+1</sub>/P<sub>t</sub>) (UP = the rupiah weakens). Direction is what a hedging decision needs "
    "and is robust to fat tails. Secondary targets are the log return itself (regression, RMSE/MAE in basis "
    "points) and, from Task 3, high volatility, 1[|r<sub>t+1</sub>| &gt; train median = 18.5 bp]. Task 2 "
    "discovered that the Task 1 calendar-day grid forward-filled prices over weekends, so 31.5 % of rows had "
    "a zero change labelled DOWN and an 'always DOWN' rule scored 66 %. All later work uses trading days only, "
    "with weekend news summed onto Monday."))
story.append(P(
    "<b>Pure time-series baseline (Model A).</b> Nine market features (log-return lags 0–4, 5- and 20-day "
    "volatility, 5- and 20-day momentum) feed logistic regression and LightGBM; ARIMA(p,0,q) with the order "
    "chosen by AIC on train (now (0,0,2)) covers the regression track. Naive references are random walk "
    "(r̂ = 0), majority class and persistence. Every model is tuned on validation (macro-F1), refit on "
    "train + val and scored <i>once</i> on test; a perturbation test confirms no look-ahead."))
story.append(P(
    "<b>Initial pipeline and Task 2 result.</b> Task 2 ran on the FRED broad dollar index with NYT article "
    "counts: a five-category keyword lexicon (military conflict, sanctions, diplomacy, trade conflict, political "
    "crisis) turned into log volume, category mix and 20-day news-shock z-scores (Model B), with a VADER + "
    "TF-IDF/LSA layer. No model was distinguishable from chance (best test accuracy 0.551, binomial p = 0.093) "
    "and none beat the random-walk RMSE. Task 3 moved to the course-mandated BI series and re-ran Models A and "
    "B on it so that every ablation arm shares the same days, split and labels."))
story.append(img(FIG2 / "pipeline_diagram.png", 15.5 * cm))
story.append(P("Figure 1. Initial (Task 2) pipeline: history-only path (blue/green) and NLP path (orange).", CAP))

# 4 -----------------------------------------------------------------
story.append(P("4. Feature Exploration and Multimodal Fusion (Task 3 summary)", H1))
story.append(P("<b>4.1 Static vs contextual embeddings.</b> Four representation families test two contrasts, static vs contextual and general vs domain-specific. None is fine-tuned on the labels, so the encoders cannot leak the target."))
story.append(table([
    ["Representation", "Type", "Headline vector"],
    ["Word2Vec (ours)", "static, in-domain", "skip-gram NS, 100-d, trained on 300 k train-period headlines; SIF-weighted mean, 1st PC removed"],
    ["GloVe 6B-300d", "static, general", "mean of word vectors; knows world entities a 5-year corpus sees rarely"],
    ["all-MiniLM-L6-v2", "contextual, general", "6-layer sentence transformer, masked mean pooling, 384-d; '+ event' variant appends GDELT actor–verb–actor"],
    ["FinBERT", "contextual, finance", "masked mean of last layer (768-d) + sentiment head P(pos/neg/neu)"],
], [3.3 * cm, 3.2 * cm, 10.5 * cm]))
story.append(P("Table 2. Text representations compared in the ablation.", CAP))
story.append(P(
    "<b>4.2 Feature engineering.</b> With 826 training days, raw 384–768-d inputs would over-fit, so each "
    "representation is compressed into 18 interpretable daily features: (i) salience-weighted mean vector "
    "(weight log(1 + NumSources)) → PCA(8) fit on train; (ii) cosine similarity to eight hand-written concept "
    "anchors (escalation, de-escalation, sanctions/trade, monetary, energy, EM stress, US politics, "
    "China–Taiwan); (iii) semantic novelty, 1 − cos(today's centroid, previous-20-day centroid); (iv) dispersion. "
    "Each block can be smoothed by an exponential decay over past days (half-life h ∈ {0,1,3,5}, chosen on "
    "validation). Further experiments: LDA(12) topics and BERTopic-style k-means(12) clusters on MiniLM vectors, "
    "and an entity gazetteer (central banks, US, China, Russia–Ukraine, Middle East, Indonesia/ASEAN, economy) "
    "giving share and shock features plus an embedding block on the 49 % of headlines that name a nation or "
    "central bank."))
story.append(P(
    "<b>4.3 Multimodal architecture.</b> X<sub>text</sub> and X<sub>time</sub> are merged three ways (Figure 2): "
    "<i>early fusion</i> concatenates the market features with one text block (LogReg or LightGBM); <i>late "
    "fusion</i> averages the probabilities of a time-only and a text-only model with weight w tuned on "
    "validation; <i>attention fusion</i> is a small network that reads the raw stream of 60 headline vectors per "
    "day, learns a softmax attention over headlines and concatenates the pooled vector with an MLP encoding of "
    "the market features (5-seed ensemble)."))
story.append(img(FIG3 / "architecture.png", 16.5 * cm))
story.append(P("Figure 2. Multimodal architecture: GDELT headlines (X_text, orange) + BI USD/IDR history (X_time, blue).", CAP))

rows = [["Model", "clf (h)", "Val F1", "Test Acc", "Test F1", "Test MCC", "Test AUC", "Roll-6 AUC"]]
spec = [("A|LGBM", "A  time series only (baseline)"), ("B|LGBM", "B  + Task 2 basic NLP"),
        ("C-w2v|LogReg", "C  + Word2Vec (static)"), ("C-glove|LGBM", "C  + GloVe (static) ★"),
        ("C-minilm|LGBM", "C  + MiniLM (transformer)"), ("C-minilm_ctx|LGBM", "C  + MiniLM + event context"),
        ("C-finbert|LGBM", "C  + FinBERT (transformer, finance)"), ("C-topics|LGBM", "C  + LDA / cluster topics"),
        ("C-entity|LGBM", "C  + entity filter"), ("C-full|LogReg", "C  + B + GloVe + topics + entity"),
        ("C-late-glove|LogReg", "C  late fusion"), ("C-attn-finbert|NN", "C  attention fusion (FinBERT)")]
for mid, name in spec:
    v, t = ab(mid, "val"), ab(mid, "test")
    clf = mid.split("|")[1] + (f" ({int(v['halflife'])})" if mid.split("|")[1] != "NN" else "")
    rows.append([name, clf, f3(v["MacroF1"]), f3(t["Accuracy"]), f3(t["MacroF1"]), f3(t["MCC"]),
                 f3(t["AUC"]), f3(rmean.get(mid, float("nan")))])
rows.append(["Naive: always UP", "–", "–", "0.579", "0.367", "0.000", "–", "–"])
story.append(KeepTogether([P("<b>4.4 Ablation study.</b>", H2),
    table(rows, [5.6 * cm, 2.0 * cm, 1.3 * cm, 1.5 * cm, 1.4 * cm, 1.6 * cm, 1.6 * cm, 1.9 * cm],
          hl=[(1, "#e3edf9"), (4, "#fdebd8")]),
    P("Table 3. Next-day direction of USD/IDR; per block, the classifier and decay half-life h with the best "
      "validation macro-F1. Test = 178 days scored once (95 % noise band on accuracy ≈ ±7 points). Roll-6 = mean "
      "AUC over six expanding-window folds covering val + test. ★ = best text model by validation, the "
      "pre-specified Task 4 primary comparison.", CAP)]))
story.append(P("<b>4.5 Key insights from feature exploration.</b>"))
story += bullets([
    "<b>Validation favours text, test does not.</b> Every text block except FinBERT beat A on validation "
    "(GloVe 0.587 vs 0.536 macro-F1), but on test GloVe scored 0.500 accuracy vs 0.551 for A.",
    "<b>Static ≈ contextual.</b> GloVe and our own Word2Vec beat the transformers on validation. FinBERT was "
    "weakest: its sentiment head labels 53 % of headlines neutral and 43 % negative (conflict news reads as "
    "uniformly negative), so its daily tone barely moves. Finance-domain pre-training did not transfer to "
    "geopolitics. Adding the coded GDELT event ('who did what to whom') to MiniLM raised test AUC (LogReg "
    "0.534 → 0.579) and gave the highest test MCC of all models (0.156).",
    "<b>Fusion.</b> Late fusion chose w<sub>time</sub> = 0 on validation (trusted text alone) and generalised "
    "worst; attention fusion was the most stable but stayed near chance. A regularised early-fusion model is "
    "the safest choice at this sample size.",
    "<b>What the model uses.</b> Permutation importance on test: market group first (AUC drop 0.043), GloVe "
    "group second (0.023). The text features that matter are the interpretable ones (de-escalation anchor "
    "+0.019, semantic novelty +0.015, escalation and sanctions anchors), not the PCA axes. The attention "
    "network learned on its own to focus on military and energy-risk headlines (drone strikes on Gulf oil "
    "fields, carriers heading to the Middle East).",
    "<b>Topics and drift.</b> k-means clusters are clean themes (Gaza/Israel, Russia–Ukraine, China–Taiwan, "
    "North Korea). The Gaza cluster share has the strongest link with next-day |move| (Spearman ρ = 0.094, "
    "p = 0.003); Middle-East and Russia–Ukraine count shocks correlate <i>negatively</i> with the next move, as "
    "if markets had priced the event by the time coverage peaks. A UMAP of daily mean vectors is ordered by "
    "<i>year</i>, not by volatility (Figure 3): news regimes drift, so features tuned on one period fail on the next."])
story.append(img(FIG3 / "embedding_space.png", 16.5 * cm))
story.append(P("Figure 3. Left: t-SNE of MiniLM headline vectors on high- vs low-volatility days (15-NN separates "
               "them at only 0.526). Middle/right: UMAP of daily vectors coloured by next-day |r| and by year.", CAP))

# 5 -----------------------------------------------------------------
story.append(P("5. Hypothesis Testing and Discussion (Task 4)", H1))
story.append(P(
    "Task 3 compared models on point metrics. Task 4 asks whether the differences are larger than chance, "
    "using two bodies of evidence: (1) the 178-day held-out test set, scored once with the Task 3 "
    "predictions; (2) the six rolling-origin folds (355 days, expanding window, refit before each fold) re-run "
    "so the daily out-of-sample predictions can be pooled. Our re-run reproduces Task 3's fold AUCs exactly "
    f"(max difference {s4['reproduces_task3_max_abs_auc_diff']:.0e}). Tests: exact McNemar (do the two models "
    "make different numbers of errors?), paired DeLong (AUC), Diebold–Mariano with the Harvey–Leybourne–Newbold "
    "correction (Brier and log loss), a 5-day moving-block bootstrap of ΔAUC and ΔAccuracy (2,000 resamples, "
    "keeps short-range dependence), and a sign test over folds."))


def test_rows(tab, models, names):
    out = [["Text model vs A|LGBM", "Acc A → C", "McNemar p", "AUC A → C", "ΔAUC [95 % CI]",
            "DeLong p (Holm)", "DM Brier p"]]
    for m in models:
        r = tab.loc[m]
        lo, hi = eval(r["boot_dAUC_CI"])
        out.append([names[m], f"{r['acc_A']:.3f} → {r['acc_B']:.3f}", pv(r["mcnemar_p_mcnemar"]),
                    f"{r['delong_auc_A']:.3f} → {r['delong_auc_B']:.3f}",
                    f"{r['boot_dAUC']:+.3f} [{lo:+.3f}, {hi:+.3f}]",
                    f"{pv(r['delong_p_one(B>A)'])} ({pv(r['holm_p_delong_one'])})",
                    pv(r["dm_brier_p_one(B<A loss)"])])
    return out


NM = {"B|LGBM": "B basic NLP", "C-w2v|LGBM": "Word2Vec", "C-glove|LGBM": "GloVe ★ (primary)",
      "C-minilm|LGBM": "MiniLM", "C-minilm_ctx|LGBM": "MiniLM + event", "C-finbert|LGBM": "FinBERT",
      "C-topics|LGBM": "Topics", "C-entity|LGBM": "Entities", "C-full|LGBM": "C-full",
      "C-attn-finbert|NN": "Attention (FinBERT)", "C-minilm_ctx|LogReg": "MiniLM + event (LogReg)"}
mods = ["B|LGBM", "C-w2v|LGBM", "C-glove|LGBM", "C-minilm|LGBM", "C-minilm_ctx|LGBM",
        "C-finbert|LGBM", "C-topics|LGBM", "C-entity|LGBM", "C-full|LGBM"]
W = [3.0 * cm, 2.45 * cm, 1.8 * cm, 2.45 * cm, 3.3 * cm, 2.3 * cm, 1.7 * cm]
story.append(KeepTogether([table(test_rows(ho, mods + ["C-attn-finbert|NN"], NM), W, hl=[(3, "#fdebd8")]),
    P("Table 4. Held-out test (178 days), direction. One-sided p-values for 'text model better than A'; "
      "Holm = adjusted over the ten text models. DM Brier tests whether C has lower Brier loss than A.", CAP)]))
story.append(KeepTogether([table(test_rows(rd, mods, NM), W, hl=[(3, "#fdebd8")]),
    P("Table 5. Rolling origin (6 folds, 355 days pooled), direction. Same tests on out-of-sample predictions "
      "from expanding-window refits.", CAP)]))
story.append(img(FIG4 / "t4_forest.png", 16.5 * cm))
story.append(P("Figure 4. ΔAUC of every text model against the time-series baseline with 95 % block-bootstrap "
               "intervals. Left: direction, held-out (grey) and rolling (orange). Right: volatility target, "
               "rolling origin, with one-sided DeLong p-values.", CAP))
story.append(P("<b>Reading the evidence.</b>"))
story += bullets([
    f"<b>Primary test fails.</b> On the held-out set the GloVe model is <i>less</i> accurate than A "
    f"({prim_h['acc_B']:.3f} vs {prim_h['acc_A']:.3f}; A alone right on {int(prim_h['mcnemar_only_A_right'])} days, "
    f"C alone on {int(prim_h['mcnemar_only_B_right'])}, McNemar p = {prim_h['mcnemar_p_mcnemar']:.2f}). Its AUC is "
    f"higher ({prim_h['delong_auc_B']:.3f} vs {prim_h['delong_auc_A']:.3f}) but DeLong p = "
    f"{prim_h['delong_p_one(B>A)']:.2f} and the bootstrap interval spans zero.",
    f"<b>Rolling origin is the closest call.</b> Pooled over 355 days, GloVe's AUC is {prim_r['delong_auc_B']:.3f} vs "
    f"{prim_r['delong_auc_A']:.3f} (DeLong p = {prim_r['delong_p_one(B>A)']:.3f}, bootstrap ΔAUC "
    f"{prim_r['boot_dAUC']:+.3f} with an interval just above zero, better in {int(prim_r['folds_text_better_auc'])} of 6 "
    f"folds, sign-test p = {prim_r['sign_test_p_one']:.2f}). Once the nine text blocks are tested together the "
    f"Holm-adjusted p is {prim_r['holm_p_delong_one']:.2f}, and accuracy is unchanged ({prim_r['acc_A']:.3f} → "
    f"{prim_r['acc_B']:.3f}, McNemar p = {prim_r['mcnemar_p_mcnemar']:.2f}). We read this as a faint ranking signal "
    "that the 0.5 threshold never turns into correct calls.",
    "<b>Brier gains are calibration, not information.</b> Several text blocks (FinBERT, topics, C-full, Word2Vec) "
    "have significantly lower rolling Brier loss than A. Their probabilities are simply closer to 0.5: the "
    "baseline's Brier (0.275) is worse than a constant p = 0.5 forecast (0.250), and the best model, FinBERT "
    "(0.2495, mean |p − 0.5| = 0.06), essentially <i>is</i> a coin flip. Lower loss from shrinking towards "
    "ignorance is not evidence that news carries information.",
    f"<b>Volatility (RQ4).</b> Entity-filtered news is the only block with higher rolling AUC than A for "
    f"high-volatility days ({ent_v['delong_auc_B']:.3f} vs {ent_v['delong_auc_A']:.3f}; held-out test MCC 0.211 vs "
    f"0.051 in Task 3), but DeLong p = {ent_v['delong_p_one(B>A)']:.2f} and the interval spans zero. The direction "
    "of the effect fits the safe-haven story, yet it is not established.",
    "<b>Regression.</b> No model beats the random walk: test RMSE 29.19 bp (random walk) vs 28.95 (ARIMA(0,0,2)), "
    "29.16 (ARIMAX + lexicon shocks) and 29.30 (ARIMAX + GloVe anchors and novelty)."])
story.append(Spacer(1, 4))
story.append(box(P(
    "<b>Verdict — H1 is DISPROVEN for next-day direction.</b> We fail to reject H0 on every pre-specified test: "
    f"held-out accuracy {prim_h['acc_B']:.3f} vs {prim_h['acc_A']:.3f} (McNemar p = {prim_h['mcnemar_p_mcnemar']:.2f}), "
    f"AUC DeLong p = {prim_h['delong_p_one(B>A)']:.2f} on test and {prim_r['holm_p_delong_one']:.2f} (Holm) over rolling "
    "folds, and no model beats a constant forecast on Brier score. Neither static nor transformer embeddings, nor any "
    "fusion strategy, gives a reliable improvement over the time-series baseline. For volatility the evidence "
    "points the other way (entity features help in 4 of 6 folds) but is <b>not significant</b>; we report it as a "
    "lead, not a finding.", BOX), bg="#fdecea", border="#c0392b"))
story.append(P(
    "<b>Why might the hypothesis fail?</b> Three reasons recur in the analysis. (1) Daily FX returns are close to "
    "white noise; even the market-only model is at chance (A's held-out accuracy 0.551 does not beat 'always UP', "
    f"0.579). (2) Geopolitical news is priced quickly. By the time a story is widely covered, the move has "
    "often already happened, which is consistent with the negative shock correlations in Section 4.5. (3) The "
    "relationship drifts: topics in 2026 are not those of 2022 (Figure 3), so a mapping learnt on 826 training "
    "days does not carry forward. Section 6 shows how this played out on specific dates."))

# 6 -----------------------------------------------------------------
story.append(P("6. Error Analysis and Recommendations", H1))
story.append(img(FIG4 / "t4_test_errors.png", 16.5 * cm))
story.append(P("Figure 5. Top: JISDOR over the test period with the share of Iran/Tehran/Hormuz headlines per day "
               "(bars) and the largest next-day moves the text model got wrong (✕). Bottom: monthly accuracy of A "
               "and C with the share of UP days.", CAP))
story.append(img(FIG4 / "t4_diagnostics.png", 16.5 * cm))
story.append(P("Figure 6. (a) Share of test days each model calls UP; (b) test accuracy on Iran-dominated days vs "
               "other days; (c) rolling Brier score against a constant 0.5 forecast.", CAP))

mrows = [["Date (t)", "Next-day move", "p(UP) A / C", "Headlines the model saw on day t (top by coverage)"]]
for _, r in big.head(7).iterrows():
    hl = r["top_headlines"].split(" | ")
    pick = [h for h in hl if len(h.split()) > 4][:2]
    mrows.append([r["date"], f"{r['actual']} {r['move_bp_next']:+.0f} bp", f"{r['p_up_A']:.2f} / {r['p_up_C']:.2f}",
                  "; ".join(f"'{h}'" for h in pick)])
story.append(KeepTogether([table(mrows, [1.9 * cm, 2.3 * cm, 2.1 * cm, 10.7 * cm]),
    P("Table 6. The seven largest next-day moves the GloVe model got wrong (headlines are recovered URL slugs).", CAP)]))
st = s4["error_by_true_class"]
story.append(P("<b>6.1 What went wrong, date by date.</b>"))
story += bullets([
    "<b>An out-of-distribution news regime.</b> Headlines about Iran, Tehran or the Strait of Hormuz were 2.6 % of "
    "the training corpus and 1.7 % of validation, but 10 % of the test corpus and 34 % in March 2026 (Figure 5). "
    "On the 55 test days where they exceed 10 % of the headlines, the text model is right only 49 % of the time, "
    "against 62 % for the market-only model. The text features had never seen a regime like this, while momentum "
    "simply followed the trend.",
    "<b>Reversals after peaks.</b> The worst miss is 12 Jun 2026: after a +73 bp jump on 5 Jun took JISDOR to its "
    "18,171 peak, the rate fell 113 bp, and both models called UP (p = 0.65 / 0.69). The same happens on 4 and 7 Aug "
    "(−56 and −66 bp). Sharp reversals like these usually come from domestic policy or market-microstructure "
    "factors (central-bank action, foreign flows) that a global geopolitical corpus does not describe; the headlines "
    "that day were about UK defence politics, Indian parliamentary politics and a screwworm outbreak.",
    "<b>The corpus hardly mentions the rupiah.</b> Only 323 of 71,520 headlines (0.45 %) mention Indonesia, Jakarta, "
    "the rupiah or Bank Indonesia, and almost none mention the Fed or interest rates. The text block describes "
    "world events and does not describe the transmission channel to USD/IDR. When a relevant story does appear "
    "it is diluted: on 13 May one of the 60 headlines was 'dpr calls on government to address rupiahs weakening' "
    "and the rupiah weakened another 97 bp the next day, but pooled with 59 unrelated stories the text model's "
    "p(UP) was 0.47.",
    f"<b>Base-rate inertia.</b> The training period was 48 % UP and the test period 58 % UP (a 9 % depreciation). "
    f"The text model called UP on only {s4['pred_up_share']['C']:.0%} of test days (recall on UP days "
    f"{st['C_recall_UP']:.0%}, on DOWN days {st['C_recall_DOWN']:.0%}), while A followed momentum and called UP on "
    f"{s4['pred_up_share']['A']:.0%} (UP recall {st['A_recall_UP']:.0%}). In Jul–Aug 2026, when the trend turned, "
    "the roles swapped: A kept calling UP and C did better (Figure 5, bottom).",
    f"<b>Noise is everywhere, not just on error days.</b> On an average day {s4['noise_share_mean_all_days']:.0%} of "
    "headlines fall in non-FX clusters (crime trials, US courts, Indian politics, misc.). This share is the same on "
    f"days the model gets wrong and days it gets right (Mann–Whitney p = {s4['noise_share_wrong_gt_right_p']:.2f}), so "
    "noise lowers the signal everywhere rather than causing specific misses.",
    "<b>Novelty regimes are mixed.</b> In the pooled rolling predictions, text helps on <i>low</i>-novelty days "
    "(accuracy 0.54 vs 0.41, n = 85) and on mid-size moves (0.62 vs 0.54) but hurts on high-novelty days (0.48 vs "
    "0.53). This contradicts the Task 3 single-split reading and shows how unstable sub-group effects are at this "
    "sample size."])
story.append(P("<b>6.2 Model limitations.</b>"))
story += bullets([
    "<b>Text quality.</b> URL slugs are truncated headlines with no body, no date context and frequent non-English "
    "transliterations; salience (NumSources) favours widely syndicated stories, not FX-relevant ones.",
    "<b>Sample size and power.</b> 178 test days give a ±7-point noise band on accuracy and ±0.08 on AUC; a real but "
    "small effect (ΔAUC ≈ 0.03–0.05) cannot be detected without a much longer history.",
    "<b>Missing drivers.</b> No macro or market covariates beyond USD/IDR itself (US rates, DXY, oil, BI policy dates, "
    "foreign equity flows), so the baseline is weak and text has to stand in for everything else.",
    "<b>Drift.</b> All unsupervised text models (Word2Vec, LDA, k-means, PCA) are fit on 2021–2025 text and frozen; "
    "a 2026 war regime falls outside the space they describe."])
story.append(P("<b>6.3 Recommendations for future research.</b>"))
story += bullets([
    "<b>FX-relevance filter.</b> Train a light classifier (or use zero-shot NLI) to keep only headlines about "
    "monetary policy, trade, energy, sanctions, capital flows and Indonesia/ASEAN before pooling; add "
    "Indonesian-language sources (Kontan, Bisnis, CNBC Indonesia) so domestic drivers are covered.",
    "<b>Better targets.</b> Move from direction to volatility or risk-regime targets (realised volatility, "
    "large-move days), where the evidence already points; and test intraday or event-window returns around "
    "major headlines, where the timing problem is smaller.",
    "<b>Adaptive models.</b> Retrain on a rolling window and refit the topic/PCA spaces periodically, or use "
    "regime-switching models, so a new conflict does not fall outside the learned space.",
    "<b>Stronger baseline and covariates.</b> Add DXY, US 2-year yields, Brent, VIX and BI meeting dates; "
    "news should then be judged on what it adds to a realistic macro model.",
    "<b>Longer and pre-registered evaluation.</b> Extend the history (GDELT goes back to 2015) and fix the "
    "primary comparison and tests in advance, as we did here, so that a positive result can be trusted."])

# 7 -----------------------------------------------------------------
story.append(P("7. Conclusion", H1))
story.append(P(
    "Over four tasks we built a leakage-safe pipeline from 10.6 M GDELT events to a 71,520-headline corpus aligned "
    "to BI trading days, a time-series baseline, and a broad multimodal ablation covering static and contextual "
    "embeddings, topics, entities and three fusion strategies. The answer to the core question is clear: <b>adding "
    "geopolitical-news features does not improve next-day directional prediction of USD/IDR</b> (RQ1). Static "
    "embeddings were as good as transformers and finance-domain FinBERT was the weakest (RQ2). Simple regularised "
    "early fusion was the most reliable, and late fusion over-fitted validation (RQ3). News looks more related to "
    "<i>how much</i> the rupiah moves than to its direction, but not significantly so (RQ4). The error analysis "
    "points to concrete next steps: an FX-relevance filter, Indonesian sources, volatility targets and adaptive "
    "retraining."))

story.append(P("Appendix — Reproducibility", H2))
story.append(P(
    "Code: <font face='Courier'>src/</font> (Task 1–3 pipeline) and <font face='Courier'>src/task4_hypothesis.py</font> "
    "(this report's tests and error analysis; runs on the processed features, no encoders needed). Run "
    "<font face='Courier'>python -m src.task4_hypothesis; python reports/task4/make_figures.py; python "
    "reports/task4/make_report.py</font>. Outputs in <font face='Courier'>results/task4/</font>: "
    "tests_heldout_direction.csv, tests_rolling.csv, rolling_predictions_*.csv, regimes.csv, "
    "largest_mispredictions.csv, monthly_accuracy.csv, task4_summary.json.", CAP))
story.append(P(
    "References: Leetaru &amp; Schrodt (2013) GDELT; Pennington et al. (2014) GloVe; Mikolov et al. (2013) "
    "Word2Vec; Arora et al. (2017) SIF; Reimers &amp; Gurevych (2019) Sentence-BERT; Araci (2019) FinBERT; "
    "DeLong et al. (1988); Diebold &amp; Mariano (1995); Harvey, Leybourne &amp; Newbold (1997); McNemar (1947); "
    "Holm (1979).", CAP))


def footer(c, d):
    c.saveState()
    c.setFont("Helvetica", 7.5)
    c.setFillColor(colors.HexColor("#666666"))
    c.drawString(2 * cm, 1.2 * cm, f"NLP Project — Task 4 Final Report · Team {TEAM}")
    c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, str(d.page))
    c.restoreState()


doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                        topMargin=1.7 * cm, bottomMargin=1.8 * cm,
                        title="Task 4 Final Report — Geopolitical News and USD/IDR",
                        author=f"Team {TEAM}")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("->", OUT)
