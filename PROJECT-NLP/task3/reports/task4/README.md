# Task 4 — Hypothesis testing, error analysis, final report and deck

Builds on the Task 3 pipeline in this folder (`PROJECT-NLP/task3`). Run everything from
`PROJECT-NLP/task3`, after `python -m src.run_task3` has produced `results/` and
`data/processed/` (the Task 4 script needs no text encoders).

```bash
python -m src.task4_hypothesis        # formal tests + error analysis -> results/task4/
python reports/task4/make_figures.py  # figures -> reports/task4/figures/
python reports/task4/make_report.py   # reports/task4/Task4_Final_Report.pdf
python reports/task4/make_docx.py     # same report as .docx (needs python-docx)
python reports/task4/build_deck.py    # 16:9 presentation (needs python-pptx)
python reports/task4/build_deck_ugm.py "path/to/UGM template.pptx"   # deck on the UGM template
```

## What `src/task4_hypothesis.py` does

- **Hypothesis.** H1: news features + exchange-rate history beat exchange-rate history alone out of
  sample (next-day USD/IDR direction). Primary pair fixed in Task 3 by validation:
  `A|LGBM` vs `C-glove|LGBM`.
- **Held-out test (178 days):** exact McNemar, paired DeLong (AUC), Diebold–Mariano with the
  Harvey–Leybourne–Newbold correction (Brier and log loss), and a 5-day moving-block bootstrap of
  ΔAUC and Δaccuracy, Holm-corrected across text models.
- **Rolling origin (6 folds, 355 days):** re-runs Task 3's expanding-window evaluation, keeps the
  daily predictions, and applies the same tests plus a per-fold sign test, for direction and
  volatility.
- **Regimes and error analysis:** accuracy by news-novelty and move-size tercile, monthly
  accuracy, the largest and most confident mispredictions with the headlines seen that day, and the
  daily share of Iran/Hormuz headlines.

## Outputs in `results/task4/`

tests_heldout_direction.csv, tests_rolling.csv, rolling_fold_metrics.csv,
rolling_predictions_direction.csv, rolling_predictions_volatility.csv, regimes.csv,
monthly_accuracy.csv, test_daily.csv, largest_mispredictions.csv, confident_mispredictions.csv,
iran_share_daily.csv, task4_summary.json.

**Verdict:** H1 is disproven for next-day direction (held-out accuracy 0.500 vs 0.551, McNemar
p = 0.28; rolling ΔAUC +0.047, Holm-adjusted p = 0.47). Entity-filtered news gives the best
volatility AUC (0.627 vs 0.605) but it is not significant (p = 0.19).
