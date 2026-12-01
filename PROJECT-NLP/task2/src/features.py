"""
features.py
-----------
Turns the JISDOR series and the GDELT headline stream into one feature row per trading day.

Three feature families
----------------------
1. MARKET  (exchange-rate history only)                          -> the baseline
     r_t ... r_{t-4}, rolling volatility 5 / 20 d, momentum 5 / 20 d
2. LEXICON (how MUCH geopolitical news of each type)             -> combined model
     a transparent keyword lexicon assigns each headline to 0..5 categories
     (military_conflict, sanctions, diplomacy, trade_conflict, political_crisis; multi-label)
     * log1p count per category and total, per calendar day of the bucket
     * category share of the day's headlines           -> the news MIX, independent of volume
     * news-shock z-score vs the previous 20 trading days (shift(1), past only)
     * the same log volume + shock for Task 1's all-source GDELT event count
   Counted over ALL aligned headlines of the day, because volume needs the full stream.
3. TEXT    (WHAT the news says)                                   -> combined model
     * VADER compound score per headline -> daily mean, share negative, share positive
     * TF-IDF (1-2 grams) -> TruncatedSVD / LSA, 10 components, daily mean loadings
   Computed on the 60 most widely covered headlines of each day. The TF-IDF vocabulary and
   the SVD are fit on TRAIN-period headlines only, so no validation / test text leaks.

No pre-trained embeddings or transformer models are used (course rule for Task 2).
"""
import re

import numpy as np
import pandas as pd

from . import config

EPS = 1e-9


# ----------------------------------------------------------------------------
# 1. Market features
# ----------------------------------------------------------------------------
def add_market_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for k in range(config.RETURN_LAGS):
        out[f"ret_lag{k}"] = out["ret"].shift(k)            # ret_lag0 = r_t (today)
    for w in config.VOL_WINDOWS:
        out[f"vol_{w}"] = out["ret"].rolling(w).std()
    out["mom_5"] = out["ret"].rolling(5).sum()               # 1-week momentum
    out["mom_20"] = out["ret"].rolling(20).sum()             # 1-month momentum
    return out


def market_feature_cols():
    cols = [f"ret_lag{k}" for k in range(config.RETURN_LAGS)]
    cols += [f"vol_{w}" for w in config.VOL_WINDOWS]
    return cols + ["mom_5", "mom_20"]


# ----------------------------------------------------------------------------
# 2. Lexicon features
# ----------------------------------------------------------------------------
def lexicon_regex(words):
    """Word-start (prefix) match, so inflections count: sanction -> sanctions, sanctioned;
    attack -> attacks; election -> elections. Known limitation: a prefix also catches a few
    unrelated words ('war' -> 'warns', 'warren'), which over-counts military_conflict by
    about 2 percentage points of headlines. Kept identical to Task 3's Model B so the
    Task 2 -> Task 3 ablation uses exactly the same lexicon features."""
    alt = "|".join(re.escape(w) for w in words)
    return re.compile(r"\b(?:" + alt + r")", re.I)


def headline_categories(headlines: pd.Series) -> pd.DataFrame:
    """0/1 matrix headline x category (multi-label)."""
    return pd.DataFrame({cat: headlines.str.contains(lexicon_regex(words)).astype(int)
                         for cat, words in config.CATEGORY_KEYWORDS.items()},
                        index=headlines.index)


def lexicon_daily_counts(aligned: pd.DataFrame, trading_dates) -> pd.DataFrame:
    out = headline_categories(aligned["headline"])
    out["date"] = aligned["date"].values
    out["total_articles"] = 1
    daily = out.groupby("date").sum().reindex(pd.DatetimeIndex(trading_dates), fill_value=0)
    daily.index.name = "date"
    return daily.reset_index()


def _log_and_shock(out, col, raw, window=config.SHOCK_WINDOW):
    out[f"log_{col}"] = np.log1p(raw / out["n_calendar_days"].clip(lower=1))
    hist = out[f"log_{col}"].shift(1).rolling(window, min_periods=window)   # past only
    # rare categories can have a near-zero std window -> clip extremes
    out[f"shock_{col}"] = ((out[f"log_{col}"] - hist.mean()) / (hist.std() + EPS)).clip(-5, 5)


def add_lexicon_features(df: pd.DataFrame, aligned: pd.DataFrame) -> pd.DataFrame:
    out = df.merge(lexicon_daily_counts(aligned, df["date"]), on="date", how="left")
    cats = config.CATEGORIES
    for c in cats + ["total_articles"]:
        _log_and_shock(out, c, out[c])
    total = out["total_articles"].replace(0, np.nan)
    for c in cats:
        out[f"share_{c}"] = (out[c] / total).fillna(0)
    _log_and_shock(out, "gdelt_events", out["event_count"].fillna(0))
    return out


def lexicon_feature_cols():
    cats = config.CATEGORIES
    cols = [f"log_{c}" for c in cats + ["total_articles"]]
    cols += [f"share_{c}" for c in cats]
    cols += [f"shock_{c}" for c in cats + ["total_articles"]]
    return cols + ["log_gdelt_events", "shock_gdelt_events"]


# ----------------------------------------------------------------------------
# 3. Text features: VADER + TF-IDF / LSA
# ----------------------------------------------------------------------------
def vader_scores(texts):
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    sia = SentimentIntensityAnalyzer()
    return np.array([sia.polarity_scores(t)["compound"] for t in texts])


def tfidf_lsa(corpus: pd.DataFrame, train_end, n_topics=config.N_LSA_TOPICS):
    """Returns (per-headline LSA matrix, top terms per component). Fit on TRAIN rows only."""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    is_tr = corpus["date"] <= pd.Timestamp(train_end)
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=5, max_df=0.5,
                          sublinear_tf=True)
    Xtr = vec.fit_transform(corpus.loc[is_tr, "headline"])
    svd = TruncatedSVD(n_components=n_topics, random_state=config.RANDOM_STATE).fit(Xtr)
    Z = svd.transform(vec.transform(corpus["headline"]))
    terms = np.array(vec.get_feature_names_out())
    top = {f"lsa_{i}": list(terms[np.argsort(c)[::-1][:8]]) for i, c in enumerate(svd.components_)}
    return Z, top, float(svd.explained_variance_ratio_.sum())


def text_daily(corpus: pd.DataFrame, trading_dates, train_end):
    """VADER + LSA aggregated per trading day (daily mean). Returns (daily, top terms,
    per-headline VADER scores, explained variance of the LSA)."""
    c = corpus[["date", "headline"]].copy()
    c["vader"] = vader_scores(c["headline"].tolist())
    c["vader_neg"] = (c["vader"] <= -0.05).astype(float)
    c["vader_pos"] = (c["vader"] >= 0.05).astype(float)
    Z, top, evr = tfidf_lsa(corpus, train_end)
    lsa_cols = [f"lsa_{i}" for i in range(Z.shape[1])]
    c[lsa_cols] = Z
    daily = c.groupby("date").agg(vader_mean=("vader", "mean"),
                                  vader_neg_share=("vader_neg", "mean"),
                                  vader_pos_share=("vader_pos", "mean"),
                                  **{k: (k, "mean") for k in lsa_cols})
    daily = daily.reindex(pd.DatetimeIndex(trading_dates)).fillna(0.0)
    daily.index.name = "date"
    return daily.reset_index(), top, c["vader"].to_numpy(), evr


def text_feature_cols():
    return ["vader_mean", "vader_neg_share", "vader_pos_share"] + \
        [f"lsa_{i}" for i in range(config.N_LSA_TOPICS)]
