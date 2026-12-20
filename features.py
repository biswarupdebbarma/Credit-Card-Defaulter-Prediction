"""Data cleaning and feature engineering shared by training and the Streamlit app."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

TARGET = "default.payment.next.month"
PAY_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYAMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]
RAW_FEATURES = ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"] + PAY_COLS + BILL_COLS + PAYAMT_COLS

EDU_MAP = {1: "Graduate school", 2: "University", 3: "High school", 4: "Others"}
SEX_MAP = {1: "Male", 2: "Female"}
MARRIAGE_MAP = {1: "Married", 2: "Single", 3: "Others"}


class TaiwanCreditFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create behavioral and financial-ratio features for Taiwan credit data."""

    def __init__(self, eps: float = 1e-5):
        self.eps = eps

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        pay_col_1 = "PAY_0" if "PAY_0" in df.columns else "PAY_1"
        pay_cols = [pay_col_1, "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
        bill_cols = [f"BILL_AMT{i}" for i in range(1, 7)]
        pay_amt_cols = [f"PAY_AMT{i}" for i in range(1, 7)]

        for i in range(1, 7):
            df[f"UTIL_RATIO_{i}"] = df[f"BILL_AMT{i}"] / (df["LIMIT_BAL"] + self.eps)

        util_cols = [f"UTIL_RATIO_{i}" for i in range(1, 7)]
        df["AVG_UTIL_RATIO"] = df[util_cols].mean(axis=1)
        df["MAX_UTIL_RATIO"] = df[util_cols].max(axis=1)
        df["UTIL_TREND"] = df["UTIL_RATIO_1"] - df["AVG_UTIL_RATIO"]

        for i in range(1, 6):
            prev_bill = df[f"BILL_AMT{i+1}"].clip(lower=0)
            ratio = df[f"PAY_AMT{i}"] / (prev_bill + self.eps)
            df[f"PAY_TO_BILL_{i}"] = np.where(
                prev_bill <= 0, 1.0, ratio.clip(upper=5.0)
            )

        p2b_cols = [f"PAY_TO_BILL_{i}" for i in range(1, 6)]
        df["AVG_PAY_TO_BILL"] = df[p2b_cols].mean(axis=1)
        df["MIN_PAY_TO_BILL"] = df[p2b_cols].min(axis=1)

        for i in range(1, 7):
            df[f"PAY_TO_LIMIT_{i}"] = df[f"PAY_AMT{i}"] / (df["LIMIT_BAL"] + self.eps)

        df["AVG_PAY_TO_LIMIT"] = df[
            [f"PAY_TO_LIMIT_{i}" for i in range(1, 7)]
        ].mean(axis=1)

        delay_matrix = (df[pay_cols] > 0).astype(int)
        df["TOTAL_DELAY_MONTHS"] = delay_matrix.sum(axis=1)
        df["MAX_DELAY_SEVERITY"] = df[pay_cols].clip(lower=0).max(axis=1)
        df["AVG_DELAY_SEVERITY"] = df[pay_cols].clip(lower=0).mean(axis=1)
        df["RECENT_DELINQUENT"] = (df[pay_col_1] > 0).astype(int)

        df["NET_BILL_CHANGE_6M"] = df["BILL_AMT1"] - df["BILL_AMT6"]
        df["BILL_GROWTH_TO_LIMIT"] = df["NET_BILL_CHANGE_6M"] / (
            df["LIMIT_BAL"] + self.eps
        )
        df["TOTAL_PAID_6M"] = df[pay_amt_cols].sum(axis=1)
        df["AVG_BILL_6M"] = df[bill_cols].mean(axis=1)
        df["TOTAL_PAID_TO_AVG_BILL"] = df["TOTAL_PAID_6M"] / (
            df["AVG_BILL_6M"].clip(lower=0) + self.eps
        )

        return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix undocumented category codes found in the raw data."""
    df = df.copy()
    df = df.drop(columns=[c for c in ["ID"] if c in df.columns])
    # EDUCATION: 0, 5, 6 are undocumented/unknown -> merge into 'Others' (4)
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    # MARRIAGE: 0 is undocumented -> 'Others' (3)
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    return df


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Create behavioural features from 6 months of repayment history."""
    df = df.copy()
    lim = df["LIMIT_BAL"].replace(0, np.nan)
    pay = df[PAY_COLS]
    bill = df[BILL_COLS]
    pamt = df[PAYAMT_COLS]

    # Credit utilisation per month and on average
    for i, b in enumerate(BILL_COLS, 1):
        df[f"UTIL_{i}"] = df[b] / lim
    df["AVG_UTIL"] = bill.mean(axis=1) / lim
    df["MAX_UTIL"] = bill.max(axis=1) / lim

    # Repayment behaviour
    df["AVG_BILL"] = bill.mean(axis=1)
    df["AVG_PAYAMT"] = pamt.mean(axis=1)
    df["PAY_TO_BILL_RATIO"] = pamt.sum(axis=1) / (bill.clip(lower=0).sum(axis=1) + 1)
    df["PAY_TO_LIMIT_RATIO"] = pamt.mean(axis=1) / lim

    # Delinquency summaries
    df["MAX_DELAY"] = pay.max(axis=1)
    df["MEAN_DELAY"] = pay.mean(axis=1)
    df["N_MONTHS_DELAYED"] = (pay > 0).sum(axis=1)
    df["N_MONTHS_SEVERE"] = (pay >= 2).sum(axis=1)
    df["RECENT_DELAY_AVG"] = df[["PAY_0", "PAY_2", "PAY_3"]].mean(axis=1)
    df["DELAY_TREND"] = df["PAY_0"] - df["PAY_6"]          # worsening if > 0
    df["N_MONTHS_NOUSE"] = (pay == -2).sum(axis=1)

    # Bill dynamics
    df["BILL_TREND"] = (df["BILL_AMT1"] - df["BILL_AMT6"]) / lim
    df["N_MONTHS_NEG_BILL"] = (bill < 0).sum(axis=1)
    df["N_ZERO_PAYMENTS"] = (pamt == 0).sum(axis=1)

    df = df.replace([np.inf, -np.inf], np.nan).fillna(0)
    return df


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Raw input frame -> model-ready feature frame (no target)."""
    return engineer(clean(df[RAW_FEATURES]))
