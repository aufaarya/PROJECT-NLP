"""
run_pipeline.py
---------------
End-to-end Task 2 run:  python -m src.run_pipeline   (from the repo root, after
python -m src.news_corpus has produced the aligned headline files)

  1. trading-day table from the Task 1 outputs (BI JISDOR + GDELT)   (data_prep)
  2. market, lexicon and VADER + TF-IDF/LSA features                  (features)
  3. strict chronological train / val / test split   -> data/processed/
  4. baselines (history only) and combined models (history + NLP)     (models)
  5. VAL = model selection, TEST = scored once       -> results/
"""
import json

import numpy as np
import pandas as pd

from . import config
from .data_prep import build_base_table, chronological_split
from .evaluate import classification_metrics, regression_metrics
from .features import (add_lexicon_features, add_market_features, lexicon_feature_cols,
                       market_feature_cols, text_daily, text_feature_cols)
from .models import arima_walk_forward, select_arima_order, tune_and_fit_classifier


def build_dataset(verbose=True):
    aligned = pd.read_parquet(config.DATA_INTERIM / "headlines_aligned.parquet",
                              columns=["date", "headline"])
    corpus = pd.read_parquet(config.CORPUS_FILE)

    df = add_market_features(build_base_table())
    df = add_lexicon_features(df, aligned)
    need = market_feature_cols() + lexicon_feature_cols() + ["target_ret_next"]
    df = df.dropna(subset=need).reset_index(drop=True)      # warm-up rows + last day
    df = chronological_split(df)
    train_end = df.loc[df["split"] == "train", "date"].max()

    txt, top_terms, vader, evr = text_daily(corpus, df["date"], train_end)
    df = df.merge(txt, on="date", how="left")
    df[text_feature_cols()] = df[text_feature_cols()].fillna(0.0)

    mk, lx, tx = market_feature_cols(), lexicon_feature_cols(), text_feature_cols()
    feature_sets = {"market": mk, "market+lexicon": mk + lx, "market+text": mk + tx,
                    "market+lexicon+text": mk + lx + tx}
    info = {"lsa_top_terms": top_terms, "lsa_explained_variance": evr,
            "aligned_headlines": int(len(aligned)), "corpus_headlines": int(len(corpus)),
            "vader_neg_share": float((vader <= -0.05).mean()),
            "vader_pos_share": float((vader >= 0.05).mean())}
    # per-headline annotations for the notebook
    ann = corpus[["date", "headline", "source", "rank_in_day"]].copy()
    ann["vader"] = vader
    if verbose:
        print(f"days {len(df)}  train_end {train_end.date()}  aligned headlines {len(aligned):,}"
              f"  corpus {len(corpus):,}")
    return df, feature_sets, info, ann


def save_splits(df):
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    for s in ("train", "val", "test"):
        df[df["split"] == s].to_csv(config.DATA_PROCESSED / f"{s}.csv", index=False)
    df.to_csv(config.DATA_PROCESSED / "full_features.csv", index=False)


def run(verbose=True):
    df, feature_sets, info, ann = build_dataset(verbose)
    save_splits(df)
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    ann.to_parquet(config.DATA_INTERIM / "headline_vader.parquet", index=False)

    train, val, test = (df[df["split"] == s].reset_index(drop=True)
                        for s in ("train", "val", "test"))
    m_tr = (df["split"] == "train").to_numpy()
    m_trva = df["split"].isin(["train", "val"]).to_numpy()
    idx_val = np.where(df["split"] == "val")[0]
    idx_te = np.where(df["split"] == "test")[0]

    split_info = {s: {"rows": int((df["split"] == s).sum()),
                      "start": str(df.loc[df["split"] == s, "date"].min().date()),
                      "end": str(df.loc[df["split"] == s, "date"].max().date()),
                      "up_share": float(df.loc[df["split"] == s, "target_up_next"].mean())}
                  for s in ("train", "val", "test")}
    if verbose:
        print(json.dumps(split_info, indent=2))

    rows_val, rows_test = [], []
    preds = pd.DataFrame({"date": test["date"], "y_ret": test["target_ret_next"],
                          "y_up": test["target_up_next"]})
    preds_val = pd.DataFrame({"date": val["date"], "y_up": val["target_up_next"]})

    def add(track, model, feats, split, metrics):
        (rows_val if split == "val" else rows_test).append(
            {"track": track, "model": model, "features": feats, **metrics})

    # ---------------- naive benchmarks ----------------
    for split, d in (("val", val), ("test", test)):
        add("regression", "RandomWalk (0)", "none", split,
            regression_metrics(d["target_ret_next"], np.zeros(len(d))))
        fit_rows = train if split == "val" else pd.concat([train, val])
        maj = int(fit_rows["target_up_next"].mean() >= 0.5)
        add("classification", "Majority", "none", split,
            classification_metrics(d["target_up_next"], np.full(len(d), maj)))
        add("classification", "Persistence", "market", split,
            classification_metrics(d["target_up_next"], (d["ret"] > 0).astype(int)))

    # ---------------- ARIMA baseline ----------------
    order, aic_table = select_arima_order(train)
    aic_table.to_csv(config.RESULTS / "arima_order_search.csv", index=False)
    if verbose:
        print("ARIMA order (AIC on train):", order)
    p_val, _ = arima_walk_forward(df, m_tr, order)
    p_te, _ = arima_walk_forward(df, m_trva, order)
    for split, p, d in (("val", p_val[idx_val], val), ("test", p_te[idx_te], test)):
        add("regression", f"ARIMA{order}", "market", split,
            regression_metrics(d["target_ret_next"], p))
        add("classification", f"ARIMA{order}-sign", "market", split,
            classification_metrics(d["target_up_next"], (p > 0).astype(int)))
    preds["ARIMA"] = p_te[idx_te]

    # ---------------- ARIMAX (combined): exogenous set chosen on validation RMSE ------------
    cats = config.CATEGORIES + ["total_articles", "gdelt_events"]
    exog_candidates = {
        "lexicon shock z": [f"shock_{c}" for c in cats],
        "lexicon log-volume": [f"log_{c}" for c in cats],
        "VADER tone": ["vader_mean", "vader_neg_share", "vader_pos_share"],
        "lexicon all": lexicon_feature_cols(),
    }
    ex_table, best_ex = [], None
    for name, cols in exog_candidates.items():
        p, _ = arima_walk_forward(df, m_tr, order, exog_cols=cols)
        rmse = regression_metrics(val["target_ret_next"], p[idx_val])["RMSE_bp"]
        ex_table.append({"exog_set": name, "n_features": len(cols), "val_RMSE_bp": rmse})
        if best_ex is None or rmse < best_ex[1]:
            best_ex = (name, rmse, p)
    pd.DataFrame(ex_table).to_csv(config.RESULTS / "arimax_exog_selection.csv", index=False)
    ex_name, _, p_val_x = best_ex
    p_te_x, res_arimax = arima_walk_forward(df, m_trva, order,
                                            exog_cols=exog_candidates[ex_name])
    for split, p, d in (("val", p_val_x[idx_val], val), ("test", p_te_x[idx_te], test)):
        add("regression", f"ARIMAX{order}", ex_name, split,
            regression_metrics(d["target_ret_next"], p))
        add("classification", f"ARIMAX{order}-sign", ex_name, split,
            classification_metrics(d["target_up_next"], (p > 0).astype(int)))
    preds["ARIMAX"] = p_te_x[idx_te]
    pd.DataFrame({"coef": pd.Series(res_arimax.params, index=res_arimax.param_names),
                  "p_value": pd.Series(res_arimax.pvalues, index=res_arimax.param_names)}
                 ).to_csv(config.RESULTS / "arimax_coefficients.csv")

    # ---------------- ML classifiers: baseline vs combined ----------------
    chosen = {}
    for model_name in ("LogReg", "GBM"):
        for fs_name, cols in feature_sets.items():
            out = tune_and_fit_classifier(model_name, cols, train, val, test)
            chosen[f"{model_name}|{fs_name}"] = out["params"]
            for split, proba, d in (("val", out["val_proba"], val),
                                    ("test", out["test_proba"], test)):
                add("classification", model_name, fs_name, split,
                    classification_metrics(d["target_up_next"], (proba >= 0.5).astype(int),
                                           proba))
            preds[f"{model_name}|{fs_name}"] = out["test_proba"]
            preds_val[f"{model_name}|{fs_name}"] = out["val_proba"]

    mv, mt = pd.DataFrame(rows_val), pd.DataFrame(rows_test)
    mv.to_csv(config.RESULTS / "metrics_val.csv", index=False)
    mt.to_csv(config.RESULTS / "metrics_test.csv", index=False)
    preds.to_csv(config.RESULTS / "predictions_test.csv", index=False)
    preds_val.to_csv(config.RESULTS / "predictions_val.csv", index=False)

    summary = {"splits": split_info, "arima_order": list(order),
               "arimax_exog_set": ex_name, "classifier_params": chosen,
               "feature_sets": feature_sets, **info}
    with open(config.RESULTS / "run_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    if verbose:
        pd.set_option("display.width", 200)
        print("\n=== VALIDATION ===\n", mv.round(4).to_string(index=False))
        print("\n=== TEST ===\n", mt.round(4).to_string(index=False))
    return df, mv, mt, summary


if __name__ == "__main__":
    run()
