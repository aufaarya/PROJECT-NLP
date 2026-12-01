"""
data_prep.py
------------
Builds the trading-day table from the two Task 1 outputs and defines the targets and the
chronological split.

Row t (one Bank Indonesia trading day) holds
  * the JISDOR rate P_t and every price feature computed from P_<=t;
  * news aligned to day t by the Task 1 rule (published up to 16:00 WIB on t, or after the
    cut-off / on the weekend / holiday that ends on t)          -> all known at the end of day t
  * targets for the NEXT trading day:
        target_ret_next   r_{t+1} = ln(P_{t+1} / P_t)          (secondary: regression)
        target_up_next    1[r_{t+1} > 0]  (USD up = rupiah weaker)   (primary: classification)

Only BI trading days are rows. The Task 1 table already follows the BI calendar, so no price is
forward-filled and no weekend row gets a fake 0 % "move".
"""
import numpy as np
import pandas as pd

from . import config


def load_bi() -> pd.DataFrame:
    bi = pd.read_csv(config.BI_FILE, parse_dates=["date"])
    bi = bi.dropna(subset=["usd_idr"]).sort_values("date").reset_index(drop=True)
    return bi[["date", "usd_idr"]]


def build_base_table() -> pd.DataFrame:
    """JISDOR series -> log returns, next-day targets, bucket length, Task 1 event count."""
    df = load_bi()
    df["ret"] = np.log(df["usd_idr"]).diff()               # r_t, known at end of day t
    df["target_ret_next"] = df["ret"].shift(-1)            # r_{t+1}
    df["target_up_next"] = (df["target_ret_next"] > 0).astype(float)
    df.loc[df["target_ret_next"].isna(), "target_up_next"] = np.nan
    # calendar days covered by each trading-day news bucket (Monday = Sat + Sun + Mon = 3),
    # used to turn counts into per-calendar-day rates so Mondays are comparable to Tuesdays
    df["n_calendar_days"] = df["date"].diff().dt.days.fillna(1).clip(lower=1)
    # Task 1 daily GDELT event count (all sources, CAMEO 10-20) -> extra volume signal
    t1 = pd.read_csv(config.TASK1_DAILY_FILE, usecols=["date", "event_count"],
                     parse_dates=["date"])
    return df.merge(t1, on="date", how="left")


def chronological_split(df: pd.DataFrame, train_frac=config.TRAIN_FRAC,
                        val_frac=config.VAL_FRAC) -> pd.DataFrame:
    """Oldest 70 % = train, next 15 % = validation, newest 15 % = test. Never shuffled."""
    n = len(df)
    i_tr, i_va = int(n * train_frac), int(n * (train_frac + val_frac))
    out = df.copy()
    out["split"] = "test"
    out.iloc[:i_tr, out.columns.get_loc("split")] = "train"
    out.iloc[i_tr:i_va, out.columns.get_loc("split")] = "val"
    return out
