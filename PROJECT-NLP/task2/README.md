# Global Geopolitical Event Prediction — Impact on USD Exchange Rates
## Task 2: Pipeline Proposal & Baseline Experimentation (revised)

**Team SPPG Condongcatur:** Rafaela Anabel Purba (24/547080/PA/23218) · Aufaa Azzahra Aryawan (24/546854/PA/23215) ·
Aurora Cindita Syachbudtari (24/532921/PA/22554)

Task 2 continues directly from our Task 1 outputs:
* **Target:** Bank Indonesia **JISDOR USD/IDR**, 1 Sep 2021 – 1 Sep 2026, BI trading days.
* **News:** **GDELT** events (CAMEO 10–20). GDELT has no article text, so the headline is recovered
  from each article's URL slug (84 international outlets → 1,048,778 aligned headlines; the 60 most
  widely covered per day = 71,520 headlines for VADER / TF-IDF).
* **Alignment:** the Task 1 rule. News up to 16:00 WIB counts for that BI day; news after 16:00, on
  weekends or on holidays counts for the next BI trading day.

> This version replaces our earlier Task 2 draft, which was prototyped on NYT article counts and the
> FRED dollar index and therefore did not continue from Task 1.

```
data/
  raw/         Task 1 outputs: bi_usd_cleaned.csv, daily_aligned_dataset.csv, GDELT sample
  processed/   train.csv, val.csv, test.csv (chronological 70/15/15), full_features.csv,
               headline_corpus.parquet (+ csv sample)
  interim/     (git-ignored) headlines_all / headlines_aligned parquet
src/
  config.py        paths, outlet whitelist, lexicon, alignment rule, windows, split
  news_corpus.py   GDELT events -> URL-slug headlines -> filter -> align -> top-60 per day
  data_prep.py     BI trading-day table, next-day targets, chronological split
  features.py      market, lexicon (volume / mix / shock), VADER + TF-IDF/LSA
  models.py        ARIMA / ARIMAX (walk-forward), LogReg / GBM tuned on validation
  evaluate.py      RMSE/MAE, accuracy, macro-F1, MCC, AUC, binomial test
  run_pipeline.py  runs everything -> data/processed/, results/
notebook/task2_eda_and_baselines.ipynb   EDA, leakage checks, results (executed)
results/         metrics_val.csv, metrics_test.csv, predictions_*.csv, arima_order_search.csv,
                 arimax_exog_selection.csv, arimax_coefficients.csv, run_summary.json
reports/         Task2_Report.pdf, figures/, make_report.py, make_figures.py, make_diagram.py
```

### Run
```bash
pip install -r requirements.txt
python -m src.news_corpus     # needs Task 1's news_cleaned.parquet (path in src/config.py)
python -m src.run_pipeline
python reports/make_figures.py && python reports/make_diagram.py && python reports/make_report.py
python notebook/_build_notebook.py
python -m nbconvert --to notebook --execute --inplace notebook/task2_eda_and_baselines.ipynb
```

### Task formulation
* Primary: **UP(t+1) = 1[r(t+1) > 0]**, r = next-day log return of JISDOR (UP = rupiah weakens).
* Secondary: regression of r(t+1) (RMSE/MAE in bp vs the random walk).
* Split: train 2021-09-29 → 2025-02-25 (826 days), val → 2025-11-25 (177), test → 2026-08-31 (178).
* Metrics: accuracy, macro-F1 (model selection), MCC, ROC-AUC, binomial test; RMSE/MAE.

### NLP features (no embeddings / transformers, per course rule)
| Family | Features |
|---|---|
| Lexicon (19) | 5 categories (military conflict, sanctions, diplomacy, trade conflict, political crisis): log volume, share, 20-day news-shock z; GDELT event count volume + shock |
| Text (13) | VADER mean / % negative / % positive; TF-IDF (1–2 grams) → LSA 10 components, fit on train only |

### Result
No model clearly beats "always UP" (0.579) on the depreciation-heavy test period: the best,
LogReg on market features (0.584), is one day ahead and mostly predicts UP. Lexicon features improve
validation macro-F1 (LogReg 0.478 → 0.567) and test macro-F1, but not accuracy, and all gaps are
within noise. This is the baseline that Task 3 refines.
