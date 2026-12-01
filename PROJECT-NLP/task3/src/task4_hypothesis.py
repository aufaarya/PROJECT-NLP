"""
task4_hypothesis.py  -  formal hypothesis test + error analysis (Task 4)
-----------------------------------------------------------------------
    python -m src.task4_hypothesis          (after src.run_task3; needs no encoders)

Hypothesis (stated before looking at the Task 4 numbers)
    H1  Adding geopolitical-news features (NLP) to exchange-rate history improves the
        out-of-sample prediction of the next-day USD/IDR move compared with a model that
        uses exchange-rate history only.
    H0  The NLP model is no better than the time-series baseline.

Primary comparison (fixed in Task 3 by validation macro-F1, so not cherry-picked on test):
    A|LGBM (time series only)   vs   C-glove|LGBM (time series + GloVe news block)
Secondary: every other text block vs A (Holm-corrected), and the volatility target.

Evidence used
    1. Held-out test period (178 trading days, scored once): McNemar, DeLong (AUC),
       Diebold-Mariano (Brier / log loss), moving-block bootstrap of the differences.
    2. Rolling origin (6 expanding-window folds, 355 days = val + test): the same tests on
       the pooled out-of-sample predictions, plus a per-fold sign test.
    3. Regime analysis: is news more useful on high-novelty days or big-move days?
    4. Error analysis: largest mispredicted moves with the headlines the model saw.
"""
import json
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from . import config
from .evaluate import classification_metrics
from .features_advanced import apply_decay
from .fusion_models import BUILD

warnings.filterwarnings("ignore")
OUT = config.RESULTS / "task4"
OUT.mkdir(parents=True, exist_ok=True)
Y, YV = "target_up_next", "target_highvol_next"
RNG = np.random.default_rng(42)


# ---------------------------------------------------------------------------- tests
def _midrank(x):
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1
        i = k
    out = np.empty(n)
    out[j] = t
    return out


def delong(y, p1, p2):
    """Paired DeLong test for two correlated ROC AUCs (Sun & Xu 2014 fast version)."""
    y = np.asarray(y).astype(int)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    m, n = len(pos), len(neg)
    preds = np.vstack([p1, p2])
    aucs, v01, v10 = [], [], []
    for p in preds:
        tx, ty, tz = _midrank(p[pos]), _midrank(p[neg]), _midrank(np.r_[p[pos], p[neg]])
        aucs.append((tz[:m].sum() - m * (m + 1) / 2) / (m * n))
        v01.append((tz[:m] - tx) / n)
        v10.append(1.0 - (tz[m:] - ty) / m)
    v01, v10 = np.array(v01), np.array(v10)
    s = np.cov(v01) / m + np.cov(v10) / n
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    z = (aucs[1] - aucs[0]) / np.sqrt(var) if var > 0 else 0.0
    return {"auc_A": aucs[0], "auc_B": aucs[1], "z": z,
            "p_two": 2 * stats.norm.sf(abs(z)), "p_one(B>A)": stats.norm.sf(z)}


def diebold_mariano(loss_a, loss_b):
    """DM test with Harvey-Leybourne-Newbold correction, h = 1. Positive stat = B better."""
    d = np.asarray(loss_a) - np.asarray(loss_b)
    n = len(d)
    dm = d.mean() / np.sqrt(d.var(ddof=0) / n)
    hln = dm * np.sqrt((n + 1 - 2 + 0) / n)
    return {"mean_loss_diff": d.mean(), "DM": hln,
            "p_two": 2 * stats.t.sf(abs(hln), n - 1), "p_one(B<A loss)": stats.t.sf(hln, n - 1)}


def mcnemar(y, ya, yb):
    a, b = ya == y, yb == y
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    p = stats.binomtest(n10, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {"only_A_right": n01, "only_B_right": n10, "p_mcnemar": p}


def block_bootstrap(y, pa, pb, n_boot=2000, block=5):
    """Moving-block bootstrap (keeps short-range dependence) of dAcc and dAUC (B - A)."""
    y, pa, pb = map(np.asarray, (y, pa, pb))
    n = len(y)
    starts = np.arange(n - block + 1)
    dacc, dauc = [], []
    for _ in range(n_boot):
        idx = np.concatenate([np.arange(s, s + block) for s in
                              RNG.choice(starts, int(np.ceil(n / block)))])[:n]
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        dacc.append(((pb[idx] >= .5) == yy).mean() - ((pa[idx] >= .5) == yy).mean())
        dauc.append(roc_auc_score(yy, pb[idx]) - roc_auc_score(yy, pa[idx]))
    q = lambda v: np.percentile(v, [2.5, 97.5]).tolist()
    return {"dAcc": float(((pb >= .5) == y).mean() - ((pa >= .5) == y).mean()),
            "dAcc_CI": q(dacc),
            "dAUC": float(roc_auc_score(y, pb) - roc_auc_score(y, pa)), "dAUC_CI": q(dauc),
            "P(dAUC>0)": float(np.mean(np.array(dauc) > 0))}


def compare(y, pa, pb):
    y = np.asarray(y).astype(int)
    pa, pb = np.clip(pa, 1e-6, 1 - 1e-6), np.clip(pb, 1e-6, 1 - 1e-6)
    brier_a, brier_b = (pa - y) ** 2, (pb - y) ** 2
    ll_a = -(y * np.log(pa) + (1 - y) * np.log(1 - pa))
    ll_b = -(y * np.log(pb) + (1 - y) * np.log(1 - pb))
    out = {"n": len(y),
           "acc_A": float(((pa >= .5) == y).mean()), "acc_B": float(((pb >= .5) == y).mean()),
           **{f"mcnemar_{k}": v for k, v in mcnemar(y, (pa >= .5).astype(int),
                                                     (pb >= .5).astype(int)).items()},
           **{f"delong_{k}": v for k, v in delong(y, pa, pb).items()},
           **{f"dm_brier_{k}": v for k, v in diebold_mariano(brier_a, brier_b).items()},
           **{f"dm_logloss_{k}": v for k, v in diebold_mariano(ll_a, ll_b).items()},
           **{f"boot_{k}": v for k, v in block_bootstrap(y, pa, pb).items()}}
    return out


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


# ---------------------------------------------------------------------------- data
def load():
    df = pd.read_csv(config.DATA_PROCESSED / "full_features.csv", parse_dates=["date"])
    meta = json.load(open(config.DATA_PROCESSED / "feature_groups.json"))
    summary = json.load(open(config.RESULTS / "run_summary.json"))
    return df, meta, summary


def block_cols(G, bid, best_rep="glove"):
    B = G["lexicon"] + G["basic_text"]
    if bid == "A":
        return []
    if bid == "B":
        return B
    if bid == "C-full":
        return B + G[best_rep] + G["topics"] + G["entity"]
    return G[bid[2:]]


def rolling_preds(df, G, mid, info, target, n_folds=6):
    """Same protocol as run_task3.rolling_origin, but keeps the daily predictions."""
    bid, model = mid.split("|")
    cols_text = block_cols(G, bid)
    d = apply_decay(df, cols_text, info["halflife"]) if cols_text else df
    d = d.dropna(subset=["target_ret_next"]).reset_index(drop=True)
    start = int((d["split"] == "train").sum())
    edges = np.linspace(start, len(d), n_folds + 1).astype(int)
    cols = G["market"] + cols_text
    parts = []
    for k in range(n_folds):
        fit, ev = d.iloc[:edges[k]], d.iloc[edges[k]:edges[k + 1]]
        m = BUILD[model](info["params"]).fit(fit[cols].to_numpy(float), fit[target].to_numpy())
        parts.append(pd.DataFrame({"date": ev["date"].values, "fold": k + 1,
                                   "p": m.predict_proba(ev[cols].to_numpy(float))[:, 1]}))
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------- main
def main():
    df, meta, summary = load()
    G, chosen = meta["groups"], summary["chosen"]
    base = df.dropna(subset=["target_ret_next"]).reset_index(drop=True)
    res = {"hypothesis": {"H1": "NLP features + exchange-rate history beat exchange-rate "
                                "history alone out of sample (next-day USD/IDR)",
                          "H0": "no improvement", "alpha": 0.05,
                          "primary_pair": "A|LGBM vs C-glove|LGBM"}}

    # ---------------- 1. held-out test (predictions from run_task3) ----------------
    pt = pd.read_csv(config.RESULTS / "predictions_test.csv", parse_dates=["date"])
    y = pt["y_up"].astype(int).to_numpy()
    test_rows = []
    text_models = ["B|LGBM", "C-w2v|LGBM", "C-glove|LGBM", "C-minilm|LGBM",
                   "C-minilm_ctx|LGBM", "C-finbert|LGBM", "C-topics|LGBM", "C-entity|LGBM",
                   "C-full|LGBM", "C-attn-finbert|NN", "C-minilm_ctx|LogReg"]
    for mid in text_models:
        r = compare(y, pt["A|LGBM"].to_numpy(), pt[mid].to_numpy())
        test_rows.append({"model": mid, **r})
    test_tab = pd.DataFrame(test_rows)
    test_tab["holm_p_delong_one"] = holm(test_tab["delong_p_one(B>A)"])
    test_tab.to_csv(OUT / "tests_heldout_direction.csv", index=False)
    res["heldout_primary"] = test_tab.set_index("model").loc["C-glove|LGBM"].to_dict()
    res["heldout_majority_acc"] = float(y.mean())
    res["heldout_binom_always_up_vs_A"] = stats.binomtest(
        int(((pt["A|LGBM"] >= .5) == y).sum()), len(y), y.mean(), alternative="greater").pvalue

    # ---------------- 2. rolling origin, pooled ----------------
    roll_models_dir = ["A|LGBM", "B|LGBM", "C-w2v|LGBM", "C-glove|LGBM", "C-minilm|LGBM",
                       "C-minilm_ctx|LGBM", "C-finbert|LGBM", "C-topics|LGBM",
                       "C-entity|LGBM", "C-full|LGBM"]
    roll_models_vol = ["A|LGBM", "B|LGBM", "C-glove|LGBM", "C-entity|LGBM", "C-full|LGBM"]
    rolled = {}
    for track, target, models in (("direction", Y, roll_models_dir),
                                  ("volatility", YV, roll_models_vol)):
        P = None
        for mid in models:
            r = rolling_preds(df, G, mid, chosen[f"{track}|{mid}"], target)
            r = r.rename(columns={"p": mid})
            P = r if P is None else P.merge(r[["date", mid]], on="date")
        P = P.merge(base[["date", target, "target_ret_next", "glove_novelty",
                          "minilm_novelty", "usd_idr"]], on="date")
        rolled[track] = P
        P.to_csv(OUT / f"rolling_predictions_{track}.csv", index=False)

    roll_rows, fold_rows = [], []
    for track, target, models in (("direction", Y, roll_models_dir),
                                  ("volatility", YV, roll_models_vol)):
        P = rolled[track]
        yy = P[target].astype(int).to_numpy()
        for mid in models:
            for k, g in P.groupby("fold"):
                m = classification_metrics(g[target], (g[mid] >= .5).astype(int), g[mid])
                fold_rows.append({"track": track, "model": mid, "fold": k, **m})
            if mid == "A|LGBM":
                continue
            r = compare(yy, P["A|LGBM"].to_numpy(), P[mid].to_numpy())
            fa = [roc_auc_score(g[target], g["A|LGBM"]) for _, g in P.groupby("fold")]
            fb = [roc_auc_score(g[target], g[mid]) for _, g in P.groupby("fold")]
            wins = int(np.sum(np.array(fb) > np.array(fa)))
            r["folds_text_better_auc"] = wins
            r["sign_test_p_one"] = stats.binomtest(wins, len(fa), 0.5,
                                                   alternative="greater").pvalue
            roll_rows.append({"track": track, "model": mid, **r})
    roll_tab = pd.DataFrame(roll_rows)
    for track in ("direction", "volatility"):
        m = roll_tab.track == track
        roll_tab.loc[m, "holm_p_delong_one"] = holm(roll_tab.loc[m, "delong_p_one(B>A)"])
    roll_tab.to_csv(OUT / "tests_rolling.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(OUT / "rolling_fold_metrics.csv", index=False)
    res["rolling_primary_direction"] = roll_tab[(roll_tab.track == "direction") &
                                                (roll_tab.model == "C-glove|LGBM")].iloc[0].to_dict()
    res["rolling_volatility_entity"] = roll_tab[(roll_tab.track == "volatility") &
                                                (roll_tab.model == "C-entity|LGBM")].iloc[0].to_dict()

    # sanity check: our pooled re-run reproduces Task 3's per-fold numbers
    t3 = pd.read_csv(config.RESULTS / "rolling_origin.csv")
    fm = pd.DataFrame(fold_rows)
    chk = fm[(fm.track == "direction") & fm.model.isin(["A|LGBM", "C-glove|LGBM"])]
    chk = chk.merge(t3, left_on=["model", "fold"], right_on=["model_id", "fold"],
                    suffixes=("", "_t3"))
    res["reproduces_task3_max_abs_auc_diff"] = float((chk["AUC"] - chk["AUC_t3"]).abs().max())

    # ---------------- 3. regimes (pooled rolling, direction + volatility) ----------------
    trn = base[base.split == "train"]
    q_nov = trn["glove_novelty"].quantile([1 / 3, 2 / 3]).to_numpy()
    q_mov = trn["target_ret_next"].abs().quantile([1 / 3, 2 / 3]).to_numpy()
    reg_rows = []
    for track, target, mid in (("direction", Y, "C-glove|LGBM"),
                               ("volatility", YV, "C-entity|LGBM")):
        P = rolled[track].copy()
        P["novelty"] = pd.cut(P["glove_novelty"], [-np.inf, *q_nov, np.inf],
                              labels=["low", "mid", "high"])
        P["move"] = pd.cut(P["target_ret_next"].abs(), [-np.inf, *q_mov, np.inf],
                           labels=["small", "mid", "large"])
        for by in ("novelty", "move"):
            if track == "volatility" and by == "move":
                continue          # the volatility label IS the move size
            for lvl, g in P.groupby(by, observed=True):
                row = {"track": track, "by": by, "level": str(lvl), "n": len(g)}
                for name, col in (("A", "A|LGBM"), ("C", mid)):
                    row[f"acc_{name}"] = float(((g[col] >= .5) == g[target]).mean())
                    row[f"auc_{name}"] = (roc_auc_score(g[target], g[col])
                                          if g[target].nunique() > 1 else np.nan)
                reg_rows.append(row)
    pd.DataFrame(reg_rows).to_csv(OUT / "regimes.csv", index=False)

    # ---------------- 4. error analysis on the held-out test ----------------
    corpus = pd.read_parquet(config.CORPUS_FILE)
    corpus["date"] = pd.to_datetime(corpus["date"])
    # daily share of Iran / Tehran / Hormuz headlines (used by the figures and both decks)
    corpus.assign(iran_share=corpus["headline"].str.contains(r"\biran|hormuz|tehran", regex=True)) \
        .groupby("date")["iran_share"].mean().to_csv(OUT / "iran_share_daily.csv")
    cl_terms = meta["cluster_terms"]
    e = pt[["date", "y_up", "y_ret", "A|LGBM", "C-glove|LGBM"]].copy()
    e["move_bp"] = e["y_ret"] * 1e4
    e["a_ok"] = (e["A|LGBM"] >= .5) == e["y_up"]
    e["c_ok"] = (e["C-glove|LGBM"] >= .5) == e["y_up"]
    e = e.merge(base[["date", "usd_idr", "glove_novelty", "ret"] + G["topics"][12:]],
                on="date", how="left")
    e["month"] = e["date"].dt.to_period("M").astype(str)
    monthly = e.groupby("month").agg(n=("y_up", "size"), up_share=("y_up", "mean"),
                                     acc_A=("a_ok", "mean"), acc_C=("c_ok", "mean"),
                                     pred_up_C=("C-glove|LGBM", lambda s: (s >= .5).mean()),
                                     pred_up_A=("A|LGBM", lambda s: (s >= .5).mean()))
    monthly.to_csv(OUT / "monthly_accuracy.csv")
    # predicted-UP bias
    res["pred_up_share"] = {"actual": float(e["y_up"].mean()),
                            "A": float((e["A|LGBM"] >= .5).mean()),
                            "C": float((e["C-glove|LGBM"] >= .5).mean())}
    res["error_by_true_class"] = {
        "C_recall_UP": float(e.loc[e.y_up == 1, "c_ok"].mean()),
        "C_recall_DOWN": float(e.loc[e.y_up == 0, "c_ok"].mean()),
        "A_recall_UP": float(e.loc[e.y_up == 1, "a_ok"].mean()),
        "A_recall_DOWN": float(e.loc[e.y_up == 0, "a_ok"].mean())}
    # large-move errors
    big = e[~e["c_ok"]].assign(abs_bp=lambda x: x["move_bp"].abs()).nlargest(12, "abs_bp")
    rows = []
    for _, r in big.iterrows():
        day = corpus[corpus["date"] == r["date"]].sort_values("max_sources", ascending=False)
        top_cluster = max(range(12), key=lambda k: r[f"clu_{k}"])
        rows.append({"date": r["date"].date(), "actual": "UP" if r["y_up"] else "DOWN",
                     "move_bp_next": round(r["move_bp"], 1), "usd_idr": r["usd_idr"],
                     "p_up_A": round(r["A|LGBM"], 3), "p_up_C": round(r["C-glove|LGBM"], 3),
                     "A_right": bool(r["a_ok"]), "novelty": round(r["glove_novelty"], 4),
                     "dominant_topic": " ".join(cl_terms[f"clu_{top_cluster}"][:4]),
                     "dominant_topic_share": round(r[f"clu_{top_cluster}"], 3),
                     "top_headlines": " | ".join(day["headline"].head(5))})
    pd.DataFrame(rows).to_csv(OUT / "largest_mispredictions.csv", index=False)
    # confident errors
    e["conf_C"] = (e["C-glove|LGBM"] - .5).abs()
    conf = e[~e["c_ok"]].nlargest(8, "conf_C")
    crow = []
    for _, r in conf.iterrows():
        day = corpus[corpus["date"] == r["date"]].sort_values("max_sources", ascending=False)
        crow.append({"date": r["date"].date(), "actual": "UP" if r["y_up"] else "DOWN",
                     "p_up_C": round(r["C-glove|LGBM"], 3), "move_bp_next": round(r["move_bp"], 1),
                     "top_headlines": " | ".join(day["headline"].head(4))})
    pd.DataFrame(crow).to_csv(OUT / "confident_mispredictions.csv", index=False)
    # streaks of errors (regime breaks)
    e[["date", "usd_idr", "y_up", "move_bp", "a_ok", "c_ok", "A|LGBM", "C-glove|LGBM",
       "glove_novelty"]].to_csv(OUT / "test_daily.csv", index=False)
    # relevance of headlines on error days vs correct days (share of FX-relevant topics)
    fx_rel = ["clu_0", "clu_4", "clu_5", "clu_6", "clu_9", "clu_11"]   # geopolitical clusters
    noise = ["clu_1", "clu_7", "clu_8", "clu_10"]                      # crime, courts, India, misc
    e["geo_share"] = e[fx_rel].sum(axis=1)
    e["noise_share"] = e[noise].sum(axis=1)
    res["topic_mix_by_outcome"] = (e.groupby("c_ok")[["geo_share", "noise_share"]].mean()
                                   .rename(index={True: "C_right", False: "C_wrong"})
                                   .round(3).to_dict(orient="index"))
    u = stats.mannwhitneyu(e.loc[~e.c_ok, "noise_share"], e.loc[e.c_ok, "noise_share"],
                           alternative="greater")
    res["noise_share_wrong_gt_right_p"] = float(u.pvalue)
    # whole-sample: share of headlines in noise clusters
    res["noise_share_mean_all_days"] = float(base[noise].sum(axis=1).mean())

    with open(OUT / "task4_summary.json", "w") as fh:
        json.dump(res, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    pd.set_option("display.width", 250)
    show = ["model", "acc_A", "acc_B", "mcnemar_p_mcnemar", "delong_auc_A", "delong_auc_B",
            "delong_p_one(B>A)", "holm_p_delong_one", "dm_brier_DM", "dm_brier_p_one(B<A loss)",
            "boot_dAUC", "boot_dAUC_CI"]
    print("=== HELD-OUT TEST, direction (A|LGBM vs text) ===")
    print(test_tab[show].round(3).to_string(index=False))
    print("\n=== ROLLING ORIGIN (pooled 355 d) ===")
    print(roll_tab[["track"] + show + ["folds_text_better_auc", "sign_test_p_one"]]
          .round(3).to_string(index=False))
    print("\n=== REGIMES ===\n", pd.DataFrame(reg_rows).round(3).to_string(index=False))
    print("\n=== MONTHLY ===\n", monthly.round(3).to_string())
    print(json.dumps({k: v for k, v in res.items() if k not in
                      ("heldout_primary", "rolling_primary_direction",
                       "rolling_volatility_entity")}, indent=1, default=str))
    print(pd.DataFrame(rows)[["date", "actual", "move_bp_next", "p_up_A", "p_up_C",
                              "dominant_topic"]].to_string(index=False))
    return res


if __name__ == "__main__":
    main()
