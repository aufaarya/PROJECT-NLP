"""Builds notebook/task2_eda_and_baselines.ipynb (then execute it with nbconvert)."""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s))


def code(s):
    C.append(nbf.v4.new_code_cell(s))


md("""# Task 2 — EDA and baseline experiments (revised)
**Team SPPG Condongcatur** · Rafaela Anabel Purba · Aufaa Azzahra Aryawan · Aurora Cindita Syachbudtari

Data = the two Task 1 outputs: GDELT events (headlines recovered from URLs) and Bank Indonesia JISDOR USD/IDR.
The pipeline itself lives in `src/`; this notebook explores the data and reads the results written by
`python -m src.run_pipeline`.""")
code("""import sys, json
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == 'notebook' else Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, acf
from scipy.stats import spearmanr
from src import config
from src.data_prep import build_base_table
from src.features import add_market_features, market_feature_cols, lexicon_feature_cols, text_feature_cols, headline_categories
pd.set_option('display.width', 160); pd.set_option('display.max_columns', 20)
df = pd.read_csv(config.DATA_PROCESSED / 'full_features.csv', parse_dates=['date'])
summ = json.load(open(config.RESULTS / 'run_summary.json'))
print(df.shape); df.groupby('split').agg(start=('date','min'), end=('date','max'), days=('date','size'), up_share=('target_up_next','mean'))""")

md("## 1. Exchange rate: JISDOR USD/IDR")
code("""fig, ax = plt.subplots(1, 2, figsize=(13, 3.4))
for s, c in zip(('train','val','test'), ('#2a78d6','#1baf7a','#eb6834')):
    d = df[df.split == s]; ax[0].plot(d.date, d.usd_idr, color=c, label=s)
ax[0].legend(); ax[0].set_title('JISDOR USD/IDR by split')
ax[1].hist(df.ret * 1e4, bins=80, color='#2a78d6'); ax[1].set_title('daily log return (bp)')
plt.show()
r = df.loc[df.split == 'train', 'ret'].dropna()
print('ADF p-value (train returns):', adfuller(r)[1])
print('return stats (bp):', (r * 1e4).describe().round(2).to_dict())
print('excess kurtosis:', round(r.kurt(), 2))""")
code("""a = acf(r, nlags=20)[1:]; band = 1.96 / np.sqrt(len(r))
plt.figure(figsize=(7, 2.6)); plt.bar(range(1, 21), a); plt.axhspan(-band, band, alpha=.15)
plt.title('ACF of train returns (shaded = 95% band)'); plt.show()
print('lags outside the band:', [i + 1 for i, v in enumerate(a) if abs(v) > band])""")
md("Returns are stationary (d = 0) and fat-tailed, with only weak short-lag autocorrelation: a random walk is hard to beat.")

md("## 2. News: headlines recovered from GDELT URLs")
code("""corpus = pd.read_parquet(config.CORPUS_FILE)
print(json.load(open(config.RESULTS / 'corpus_summary.json')))
print('headlines in top-60 corpus:', len(corpus), '| days:', corpus.date.nunique())
corpus[['date', 'source', 'headline', 'max_sources']].head(10)""")
code("""print(corpus.source.value_counts().head(15))
wl = corpus.headline.str.split().str.len()
print('words per headline:', wl.describe().round(1).to_dict())""")

md("## 3. Lexicon categories, volume and shock")
code("""aligned = pd.read_parquet(config.DATA_INTERIM / 'headlines_aligned.parquet', columns=['date', 'headline'])
H = headline_categories(aligned.headline)
print('share of headlines per category'); print(H.mean().round(4))
print('matched by at least one category:', round(H.any(axis=1).mean(), 4))
for c in config.CATEGORIES:
    ex = aligned.headline[H[c] == 1].sample(3, random_state=1).tolist()
    print(f'\\n{c}:', *ex, sep='\\n  ')""")
code("""fig, ax = plt.subplots(figsize=(13, 3))
ax.plot(df.date, df.shock_military_conflict, lw=.7, color='#eb6834'); ax.axhline(2, ls='--', c='grey')
ax.set_title('military-conflict news shock (z vs previous 20 trading days)'); plt.show()
df.nlargest(8, 'shock_military_conflict')[['date', 'shock_military_conflict', 'military_conflict', 'total_articles']]""")
code("""top_days = df.nlargest(3, 'shock_military_conflict').date
for d in top_days:
    print(d.date(), corpus[corpus.date == d].sort_values('rank_in_day').headline.head(4).tolist())""")

md("## 4. VADER and TF-IDF / LSA")
code("""ann = pd.read_parquet(config.DATA_INTERIM / 'headline_vader.parquet')
print('VADER share negative / neutral / positive:',
      round((ann.vader <= -.05).mean(), 3), round(ann.vader.between(-.05, .05, inclusive='neither').mean(), 3), round((ann.vader >= .05).mean(), 3))
print(ann.sort_values('vader').headline.head(3).tolist()); print(ann.sort_values('vader').headline.tail(3).tolist())
print('LSA explained variance (10 comps):', round(summ['lsa_explained_variance'], 4))
pd.DataFrame(summ['lsa_top_terms']).T""")

md("## 5. Do news features relate to the next-day move? (train only)")
code("""tr = df[df.split == 'train']
cols = lexicon_feature_cols() + text_feature_cols()
rows = [(c, *spearmanr(tr[c], tr.target_ret_next)) for c in cols]
cor = pd.DataFrame(rows, columns=['feature', 'spearman_rho', 'p']).sort_values('p')
cor.head(10).round(4)""")
md("Single features correlate weakly (|ρ| < 0.1) with the next-day return, so any signal must come from combinations, and a large edge is not expected.")

md("## 6. Leakage check: features of day t do not depend on data after t")
code("""full = add_market_features(build_base_table())
cut = pd.Timestamp('2025-06-02')
trunc = add_market_features(build_base_table().query('date <= @cut').reset_index(drop=True))
a = full.set_index('date').loc[cut, market_feature_cols()].astype(float)
b = trunc.set_index('date').loc[cut, market_feature_cols()].astype(float)
print('market features identical after truncating the future:', np.allclose(a, b))
sh = df.set_index('date').shock_military_conflict
manual = (np.log1p(df.military_conflict / df.n_calendar_days))
z = (manual - manual.shift(1).rolling(20).mean()) / (manual.shift(1).rolling(20).std() + 1e-9)
print('shock uses only the previous 20 days:', np.allclose(z.clip(-5, 5).dropna(), df.shock_military_conflict[z.notna()]))""")

md("## 7. Results")
code("""mv = pd.read_csv(config.RESULTS / 'metrics_val.csv'); mt = pd.read_csv(config.RESULTS / 'metrics_test.csv')
print('ARIMA order:', summ['arima_order'], '| ARIMAX exog set:', summ['arimax_exog_set'])
print(pd.read_csv(config.RESULTS / 'arimax_exog_selection.csv'))
print('\\nVALIDATION'); print(mv.round(3).to_string(index=False))""")
code("""print('TEST'); print(mt.round(3).to_string(index=False))""")
code("""c = mt[(mt.track == 'classification') & mt.model.isin(['LogReg', 'GBM'])]
p = c.pivot(index='features', columns='model', values=['Accuracy', 'MacroF1', 'MCC', 'AUC']).round(3)
p""")
md("""**Reading.** On test, 'always UP' (0.579) is the score to beat because the rupiah depreciated. Adding lexicon
features raises macro-F1 (fewer one-sided predictions) but not accuracy, and every gap lies inside the
±7-point noise band of 178 days. This is the honest baseline that Task 3 builds on.""")

nb["cells"] = C
out = Path(__file__).resolve().parent / "task2_eda_and_baselines.ipynb"
nbf.write(nb, out)
print("written", out)
