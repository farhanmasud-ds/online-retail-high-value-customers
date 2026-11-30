#!/usr/bin/env python3
"""
Predicting High-Value Customer Behaviour in Online Retail
A Behavioral Data Science Framework: Integrating Machine Learning, Econometrics, and Consumer Psychology
=========================================================================================================
Consolidated, reproducible pipeline (Online Retail II, UCI). One file runs the whole analysis behind the
thesis and the presentation slides.

Stage  What it does                                                          Thesis section
-----  --------------------------------------------------------------------  -----------------------------
  1    10-step cleaning, leakage-safe windows, 15 features, high_value target  3.1, 3.2, 4.1.1
  2    Diagnostics, VIF, K-Means segments, Logit / Probit / LPM, RFM vs full   4.1.2, 4.2.1, 4.2.3
  3    Random Forest, Gradient Boosting, LightGBM, SHAP, gain and lift         4.2.2 to 4.2.5
  4    Robustness: alternative thresholds, uncapped features, random split     4.2.6
  5    Logit interpretation: odds ratios, scenarios, calibration by segment    4.2.7
  6    Purchase-rhythm test: is the pattern consistent with habit?             4.2.8
  7    Output manifest: which file feeds which thesis table or figure          Chapter 4 (all)

Design (same as the thesis)
  * Train : feature window 2009-12-01 to 2010-11-30, target window 2010-12-01 to 2011-05-31
  * Test  : feature window 2010-06-01 to 2011-05-31, target window 2011-06-01 to 2011-12-09
  * high_value = 1 if REAL (uncapped) target-window spend is at or above the 75th percentile of the cohort
    (customers who do not buy in the window have spend 0). Models are fitted on train and judged on the later test period.
  * Feature capping (IQR x 3) is fitted on pre-December-2010 data and applied to the features only, never to the target.

Requirements   pandas numpy scipy scikit-learn statsmodels lightgbm shap matplotlib openpyxl pyarrow (pyarrow optional)
Colab          !pip install -q lightgbm shap statsmodels openpyxl
               Upload online_retail_II.xlsx (or leave it out: the script downloads it from UCI), then run:
                   !python online_retail_high_value_pipeline.py
Command line   python online_retail_high_value_pipeline.py --data online_retail_II.xlsx --out outputs
               python online_retail_high_value_pipeline.py --stages 3 4          # re-run selected stages
               python online_retail_high_value_pipeline.py --quick               # smoke test: fewer tuning / bootstrap rounds
               (stages 2 to 7 read the files written by stage 1, so run stage 1 first on a new machine)
Notebook       from online_retail_high_value_pipeline import main;  main(["--stages", "1", "2"])

Outputs        OUT/cleaning_log.csv, dataset_summary.csv, train_dataset.csv, test_dataset.csv, clean_transactions.*
               OUT/results/*.csv and *.png, OUT/results/output_manifest.csv
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import urllib.request
import warnings
import zipfile
from functools import lru_cache

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2, kruskal, spearmanr
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, precision_score, recall_score,
                             roc_auc_score, silhouette_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)

# =============================================================================
# CONFIGURATION (every setting that affects a reported number lives here)
# =============================================================================
SEED = 42
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"

# Half-open windows [start, end). Both feature windows are 12 months long; the target window is strictly later.
WINDOWS = {
    "train": dict(feat=("2009-12-01", "2010-12-01"), target=("2010-12-01", "2011-06-01")),
    "test": dict(feat=("2010-06-01", "2011-06-01"), target=("2011-06-01", "2011-12-10")),
}
HIGH_VALUE_PCT = 0.75                                  # top 25% of target-window spend (whole cohort)
SENSITIVITY_PCTS = {"top20": 0.80, "top30": 0.70}      # alternative high-value thresholds (robustness)
CAP_FIT_END = "2010-12-01"                             # IQR cap fitted on the training feature window only
IQR_MULT = 3.0
USE_CAPPED_FOR_FEATURES = True                         # features use capped values; the target never does

FEATURES = ["recency", "frequency", "monetary",
            "avg_basket_value", "avg_basket_size", "unique_products", "total_items",
            "active_months", "weekend_ratio", "preferred_dow", "q4_ratio",
            "avg_unit_price", "price_std", "max_unit_price", "is_uk"]
RFM = ["recency", "frequency", "monetary"]
# preferred_dow is left out of the econometric models: Saturday has almost no trading, so its dummies are unstable,
# and weekend_ratio already captures weekday versus weekend behaviour.
ECON_FEATURES = [c for c in FEATURES if c != "preferred_dow"]
LOG_FEATURES = ["recency", "frequency", "monetary", "avg_basket_value", "avg_basket_size", "unique_products",
                "total_items", "avg_unit_price", "price_std", "max_unit_price"]
TARGET = "high_value"

K_CLUSTERS = 4          # chosen for interpretability; the silhouette diagnostics are printed for comparison
VIF_LIMIT = 10.0        # RFM variables are protected from VIF pruning
MIN_DAYS = 3            # purchase-rhythm test: customers need at least 3 purchase days
BOOT = dict(econ=1000, ml=500, robust=300, rhythm=1000)   # bootstrap rounds per stage
N_ITER = 20             # random-search iterations per tree model (stage 3)

# LightGBM parameters used in the robustness checks: the best set found in stage 3 on the real data.
# If stage 3 prints different best parameters for LightGBM on your machine, update them here.
LGB_PARAMS = dict(n_estimators=150, learning_rate=0.05, num_leaves=7, min_child_samples=20, subsample=0.7,
                  subsample_freq=1, colsample_bytree=0.6, reg_lambda=5.0, is_unbalance=True,
                  random_state=SEED, verbose=-1, n_jobs=1)

OUT_DIR = "outputs"      # set by main()
RES_DIR = os.path.join(OUT_DIR, "results")


def set_paths(out_dir: str) -> None:
    global OUT_DIR, RES_DIR
    OUT_DIR = out_dir
    RES_DIR = os.path.join(out_dir, "results")
    os.makedirs(RES_DIR, exist_ok=True)


# =============================================================================
# SHARED HELPERS
# =============================================================================
def banner(title: str, char: str = "=", width: int = 72) -> None:
    print("\n" + char * width + f"\n{title}\n" + char * width)


def fmt_p(x: float) -> str:
    return "<0.001" if x < 0.001 else f"{x:.3f}"


def save_fig(name: str, tight_bbox: bool = False) -> None:
    path = os.path.join(RES_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight" if tight_bbox else None)
    plt.close()
    print(f"  saved {path}")


def save_csv(df: pd.DataFrame, name: str, **kw) -> None:
    df.to_csv(os.path.join(RES_DIR, name), **kw)


def window(data: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    return data[(data["InvoiceDate"] >= pd.Timestamp(start)) & (data["InvoiceDate"] < pd.Timestamp(end))]


def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fresh copies of the stage-1 datasets (stages add columns to their own copy)."""
    train = pd.read_csv(os.path.join(OUT_DIR, "train_dataset.csv"))
    test = pd.read_csv(os.path.join(OUT_DIR, "test_dataset.csv"))
    return train, test


def load_clean() -> pd.DataFrame:
    pq = os.path.join(OUT_DIR, "clean_transactions.parquet")
    if os.path.exists(pq):
        return pd.read_parquet(pq)
    return pd.read_csv(os.path.join(OUT_DIR, "clean_transactions.csv.gz"), parse_dates=["InvoiceDate"])


def require(package: str):
    """Import a package, installing it with pip first if it is missing (handy in Colab)."""
    try:
        return __import__(package)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package])
        return __import__(package)


class LogisticOnLogScale:
    """Logistic regression on log1p-transformed, standardised features (the interpretable baseline)."""

    def __init__(self, cols):
        self.cols = cols
        self.sc = StandardScaler()
        self.m = LogisticRegression(max_iter=2000)

    def _t(self, X):
        d = X[self.cols].copy()
        for c in LOG_FEATURES:
            if c in d:
                d[c] = np.log1p(d[c])
        return d

    def fit(self, X, y):
        self.m.fit(self.sc.fit_transform(self._t(X)), y)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(self.sc.transform(self._t(X)))

    def get_params(self, deep=True):        # sklearn compatibility
        return {"cols": self.cols}

    def set_params(self, **p):
        for k, v in p.items():
            setattr(self, k, v)
        return self


def vif_table(X: pd.DataFrame) -> pd.Series:
    Xc = sm.add_constant(X, has_constant="add")
    return pd.Series([variance_inflation_factor(Xc.values, i) for i in range(1, Xc.shape[1])], index=X.columns)


def prune_vif(X: pd.DataFrame, limit: float = VIF_LIMIT, protected=RFM):
    """Drop the highest-VIF feature one at a time until all are <= limit. Protected columns are never dropped."""
    cols, dropped = list(X.columns), []
    while True:
        v = vif_table(X[cols])
        cand = v[[c for c in cols if c not in protected]]
        if cand.empty or cand.max() <= limit:
            return cols, dropped, v
        worst = cand.idxmax()
        dropped.append((worst, round(float(cand.max()), 1)))
        cols.remove(worst)


@lru_cache(maxsize=None)
def _econometric_design_cached(key: str):
    train, test = load_datasets()

    def prep(df):
        d = df[ECON_FEATURES].copy()
        for c in LOG_FEATURES:
            d[c] = np.log1p(d[c])
        return d

    T_tr = prep(train)
    scaler = StandardScaler().fit(T_tr)

    def standardise(T):
        return pd.DataFrame(scaler.transform(T), columns=ECON_FEATURES, index=T.index)

    X_tr, X_te = standardise(T_tr), standardise(prep(test))
    const_cols = [c for c in X_tr.columns if X_tr[c].std() == 0]
    if const_cols:
        X_tr, X_te = X_tr.drop(columns=const_cols), X_te.drop(columns=const_cols)
    vif_full = vif_table(X_tr)
    pruned_cols, dropped, vif_pruned = prune_vif(X_tr)
    return dict(train=train, test=test, T_tr=T_tr, scaler=scaler, standardise=standardise, prep=prep,
                X_tr=X_tr, X_te=X_te, const_cols=const_cols, vif_full=vif_full, pruned_cols=pruned_cols,
                dropped=dropped, vif_pruned=vif_pruned)


def econometric_design() -> dict:
    """log1p on skewed features, standardise on train, VIF-prune (RFM protected). Shared by stages 2 and 5."""
    return _econometric_design_cached(OUT_DIR)


def build_features(feat: pd.DataFrame, ref_date: pd.Timestamp, rev_col: str, qty_col: str, prc_col: str) -> pd.DataFrame:
    """15 customer-level features computed from the feature window only."""
    g = feat.groupby("CustomerID")
    inv = feat.groupby(["CustomerID", "InvoiceNo"]).agg(
        basket_value=(rev_col, "sum"), basket_size=(qty_col, "sum"), inv_date=("InvoiceDate", "min")).reset_index()
    inv["dow"] = inv["inv_date"].dt.dayofweek
    inv["is_weekend"] = (inv["dow"] >= 5).astype(int)
    inv["is_q4"] = inv["inv_date"].dt.month.isin([10, 11, 12]).astype(int)
    gi = inv.groupby("CustomerID")

    out = pd.DataFrame(index=g.size().index)
    out["recency"] = (ref_date - g["InvoiceDate"].max()).dt.days                 # RFM
    out["frequency"] = gi["InvoiceNo"].nunique()
    out["monetary"] = g[rev_col].sum()
    out["avg_basket_value"] = gi["basket_value"].mean()                          # basket behaviour
    out["avg_basket_size"] = gi["basket_size"].mean()
    out["unique_products"] = g["StockCode"].nunique()
    out["total_items"] = g[qty_col].sum()
    out["active_months"] = feat.assign(ym=feat["InvoiceDate"].dt.to_period("M")).groupby("CustomerID")["ym"].nunique()
    out["weekend_ratio"] = gi["is_weekend"].mean()                               # temporal patterns
    out["preferred_dow"] = gi["dow"].agg(lambda s: s.mode().iat[0])
    out["q4_ratio"] = gi["is_q4"].mean()
    out["avg_unit_price"] = g[prc_col].mean()                                    # price behaviour
    out["price_std"] = g[prc_col].std().fillna(0.0)
    out["max_unit_price"] = g[prc_col].max()
    out["is_uk"] = (g["Country"].agg(lambda s: s.mode().iat[0]) == "United Kingdom").astype(int)   # geographic
    return out


def high_value_label(spend: pd.Series, pct: float):
    thr = spend.quantile(pct)
    return ((spend >= thr) & (spend > 0)).astype(int), thr


def customer_dataset(df: pd.DataFrame, cfg: dict, capped: bool, cancels: pd.DataFrame | None = None):
    """Features (feature window) + real target-window spend for every feature-window customer."""
    fs, fe = cfg["feat"]
    ts, te = cfg["target"]
    feat, tgt = window(df, fs, fe), window(df, ts, te)
    assert feat["InvoiceDate"].max() < pd.Timestamp(ts) <= tgt["InvoiceDate"].min(), "feature and target windows overlap"
    cols = ("Revenue_c", "Quantity_c", "UnitPrice_c") if capped else ("Revenue", "Quantity", "UnitPrice")
    X = build_features(feat, pd.Timestamp(fe), *cols)          # recency measured to the end of the feature window
    if cancels is not None:                                    # extra (not one of the 15 features)
        cw = window(cancels, fs, fe)
        X["cancel_invoices"] = cw.groupby("CustomerID")["InvoiceNo"].nunique().reindex(X.index).fillna(0).astype(int)
    spend = tgt.groupby("CustomerID")["Revenue"].sum().reindex(X.index).fillna(0.0)    # target always uses real revenue
    X["target_spend"] = spend
    return X, spend


# =============================================================================
# STAGE 1  CLEANING, WINDOWS, FEATURES, TARGET
# =============================================================================
def stage1_clean_and_build(data_path: str) -> None:
    log_rows = []

    def log(step, operation, before, after, note=""):
        log_rows.append(dict(step=step, operation=operation, rows_before=before, rows_after=after,
                             rows_removed=(before - after) if before is not None else None, note=note))
        removed = "" if before is None else f"  (removed {before - after:,})"
        print(f"[{step:>2}] {operation:<42} {after:>10,}{removed}")

    banner("STAGE 1A  Cleaning pipeline (10 steps)")
    # Step 1: load and merge
    if not os.path.exists(data_path):
        print("Data file not found, downloading from UCI ...")
        urllib.request.urlretrieve(UCI_ZIP_URL, "online_retail_ii.zip")
        with zipfile.ZipFile("online_retail_ii.zip") as z:
            z.extractall(".")
        data_path = "online_retail_II.xlsx"
    sheets = pd.read_excel(data_path, sheet_name=None, dtype=object)
    df = pd.concat(sheets.values(), ignore_index=True)
    df = df.rename(columns={"Invoice": "InvoiceNo", "Customer ID": "CustomerID", "Price": "UnitPrice"})
    missing_cols = {"InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice",
                    "CustomerID", "Country"} - set(df.columns)
    assert not missing_cols, f"Missing columns: {missing_cols}"
    print(f"Sheets merged: {list(sheets.keys())}")
    log(1, "Load and merge sheets", None, len(df))

    # Step 2: parse and validate types
    n0 = len(df)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce")
    df["CustomerID"] = pd.to_numeric(df["CustomerID"], errors="coerce").astype("Int64")
    for col in ["InvoiceNo", "StockCode", "Country"]:
        df[col] = df[col].astype(str).str.strip()
    df["StockCode"] = df["StockCode"].str.upper()
    df["Description"] = df["Description"].fillna("").astype(str)
    df = df[df["InvoiceDate"].notna()]
    log(2, "Parse types; drop unparseable dates", n0, len(df))

    # Step 3: exact duplicates
    n0 = len(df)
    df = df.drop_duplicates()
    log(3, "Remove exact duplicate rows", n0, len(df))

    # Step 4: missing values (lines without CustomerID cannot be used for customer-level prediction)
    n0 = len(df)
    df = df.dropna(subset=["UnitPrice", "Quantity", "InvoiceDate"])
    n1 = len(df)
    no_cust = int(df["CustomerID"].isna().sum())
    df = df[df["CustomerID"].notna()].copy()
    df["CustomerID"] = df["CustomerID"].astype("int64")
    log(4, "Drop missing Price/Qty/Date and CustomerID", n0, len(df),
        note=f"{no_cust:,} lines ({no_cust / n1:.1%}) had no CustomerID")
    print(f"     lines without CustomerID: {no_cust:,} ({no_cust / n1:.1%}); excluded from customer modelling")

    # Step 5: separate cancellations
    n0 = len(df)
    is_cancel = df["InvoiceNo"].str.upper().str.startswith("C")
    cancels = df[is_cancel][["CustomerID", "InvoiceNo", "InvoiceDate", "Quantity", "UnitPrice"]].copy()
    df = df[~is_cancel].copy()
    log(5, "Separate cancellations (invoice 'C...')", n0, len(df), note=f"{len(cancels):,} cancellation lines kept aside")

    # Step 6: invalid quantity / price
    n0 = len(df)
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    log(6, "Remove Quantity <= 0 or Price <= 0", n0, len(df))

    # Step 7: non-product stock codes (postage, fees, samples ...)
    n0 = len(df)
    is_product = df["StockCode"].str.match(r"^\d{5}")
    dropped_codes = df.loc[~is_product, "StockCode"].value_counts().head(12)
    df = df[is_product].copy()
    log(7, "Remove non-product stock codes", n0, len(df))
    print("     most frequent removed codes:", {k: int(v) for k, v in dropped_codes.items()})

    # Step 8: standardise text
    df["Description"] = df["Description"].str.upper().str.replace(r"\s+", " ", regex=True).str.strip()
    df["Country"] = df["Country"].replace({"EIRE": "Ireland", "RSA": "South Africa"})
    df["is_uk_line"] = (df["Country"] == "United Kingdom").astype("int8")
    log(8, "Standardise Description and Country", len(df), len(df))

    # Step 9: real revenue first, then IQR x 3 winsorising (thresholds fitted before the test period only)
    df["Revenue"] = df["Quantity"] * df["UnitPrice"]
    fit_rows = df[df["InvoiceDate"] < pd.Timestamp(CAP_FIT_END)]
    caps = {}
    for col in ["Quantity", "UnitPrice"]:
        q1, q3 = fit_rows[col].quantile([0.25, 0.75])
        caps[col] = q3 + IQR_MULT * (q3 - q1)
    df["Quantity_c"] = df["Quantity"].clip(upper=caps["Quantity"])
    df["UnitPrice_c"] = df["UnitPrice"].clip(upper=caps["UnitPrice"])
    df["Revenue_c"] = df["Quantity_c"] * df["UnitPrice_c"]
    n_cap_q, n_cap_p = int((df["Quantity"] > caps["Quantity"]).sum()), int((df["UnitPrice"] > caps["UnitPrice"]).sum())
    log(9, "Revenue (uncapped) + IQRx3 winsorising", len(df), len(df),
        note=f"Qty cap {caps['Quantity']:.1f} ({n_cap_q:,} lines); Price cap {caps['UnitPrice']:.2f} ({n_cap_p:,} lines)")
    print(f"     caps fitted on data before {CAP_FIT_END}: Quantity <= {caps['Quantity']:.1f}, UnitPrice <= {caps['UnitPrice']:.2f}")

    # Step 10: final validation
    key_cols = ["CustomerID", "InvoiceNo", "StockCode", "InvoiceDate", "Quantity", "UnitPrice", "Revenue"]
    assert df[key_cols].notna().all().all(), "Nulls remain in key columns"
    assert (df["Quantity"] > 0).all() and (df["UnitPrice"] > 0).all()
    assert not df["InvoiceNo"].str.upper().str.startswith("C").any()
    assert not df.duplicated().any()
    df = df.sort_values(["CustomerID", "InvoiceDate"]).reset_index(drop=True)
    log(10, "Final validation", len(df), len(df))

    print("\nCleaned data summary")
    print(f"  lines {len(df):,} | customers {df['CustomerID'].nunique():,} | invoices {df['InvoiceNo'].nunique():,}")
    print(f"  period {df['InvoiceDate'].min():%Y-%m-%d} to {df['InvoiceDate'].max():%Y-%m-%d}")
    print(f"  revenue (modelling set) {df['Revenue'].sum():,.0f}")
    log_df = pd.DataFrame(log_rows)
    log_df.to_csv(os.path.join(OUT_DIR, "cleaning_log.csv"), index=False)

    banner("STAGE 1B  Windows, features, target")
    datasets, summaries = {}, []
    for name, cfg in WINDOWS.items():
        X, spend = customer_dataset(df, cfg, capped=USE_CAPPED_FOR_FEATURES, cancels=cancels)
        X["high_value"], thr = high_value_label(spend, HIGH_VALUE_PCT)
        for lab, pct in SENSITIVITY_PCTS.items():
            X[f"high_value_{lab}"], _ = high_value_label(spend, pct)
        lapsed = float((spend == 0).mean())
        (fs, fe), (ts, te) = cfg["feat"], cfg["target"]
        print(f"\n[{name}] feature window {fs} to {fe} | target window {ts} to {te}")
        print(f"  cohort customers : {len(X):,}")
        print(f"  threshold (P{int(HIGH_VALUE_PCT * 100)})   : {thr:,.2f}")
        print(f"  high_value = 1   : {int(X['high_value'].sum()):,} ({X['high_value'].mean():.1%})")
        print(f"  lapsed (0 spend) : {lapsed:.1%}")
        if thr == 0:
            print("  WARNING: threshold is 0; more than 75% of the cohort is lapsed. Review the target definition.")
        X.index.name = "CustomerID"
        X = X.reset_index()
        X.insert(1, "dataset", name)
        datasets[name] = X
        summaries.append(dict(dataset=name, feature_window=f"{fs} to {fe}", target_window=f"{ts} to {te}",
                              customers=len(X), threshold=round(float(thr), 2), positives=int(X["high_value"].sum()),
                              positive_rate=round(float(X["high_value"].mean()), 4), lapsed_share=round(lapsed, 4)))

    banner("STAGE 1C  Checks and outputs")
    for name, X in datasets.items():
        assert X[FEATURES].notna().all().all(), f"NaN in {name} features"
        assert X["CustomerID"].is_unique
        assert set(X["high_value"].unique()) <= {0, 1}
    print("Checks passed: no NaNs in features, unique customers, binary target, windows do not overlap.")
    overlap = set(datasets["train"]["CustomerID"]) & set(datasets["test"]["CustomerID"])
    print(f"Customers appearing in both train and test cohorts: {len(overlap):,} "
          "(expected: the same people are observed in two different periods)")
    for name, X in datasets.items():
        X.to_csv(os.path.join(OUT_DIR, f"{name}_dataset.csv"), index=False)
    pd.DataFrame(summaries).to_csv(os.path.join(OUT_DIR, "dataset_summary.csv"), index=False)
    try:
        df.to_parquet(os.path.join(OUT_DIR, "clean_transactions.parquet"), index=False)
        clean_name = "clean_transactions.parquet"
    except Exception:
        df.to_csv(os.path.join(OUT_DIR, "clean_transactions.csv.gz"), index=False, compression="gzip")
        clean_name = "clean_transactions.csv.gz"
    print("\nCleaning log")
    print(log_df[["step", "operation", "rows_before", "rows_after", "rows_removed"]].to_string(index=False))
    print("\nDataset summary")
    print(pd.DataFrame(summaries).to_string(index=False))
    print(f"\nSaved to '{OUT_DIR}/': cleaning_log.csv, {clean_name}, train_dataset.csv, test_dataset.csv, dataset_summary.csv")


# =============================================================================
# STAGE 2  DIAGNOSTICS, K-MEANS SEGMENTS, LOGIT / PROBIT / LPM
# =============================================================================
def stage2_segmentation_and_econometrics() -> None:
    d = econometric_design()
    train, test = d["train"], d["test"]
    print(f"train {train.shape}, test {test.shape}")

    # ---- A. diagnostics ------------------------------------------------------
    banner("STAGE 2A  Diagnostics")
    desc = train[FEATURES + ["target_spend"]].describe().T
    desc["skew"] = train[FEATURES + ["target_spend"]].skew()
    save_csv(desc, "feature_summary_train.csv")
    print(desc[["mean", "50%", "max", "skew"]].round(2).to_string())

    trl = train.copy()
    for c in LOG_FEATURES:
        trl[c] = np.log1p(trl[c])
    corr = trl[ECON_FEATURES].corr()
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(corr)), corr.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(corr)), corr.columns, fontsize=8)
    fig.colorbar(im, shrink=0.8)
    ax.set_title("Feature correlations (train, skewed features log-transformed)")
    save_fig("correlation_heatmap.png")
    hi = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack()
    print("\nStrongest correlations:")
    print(hi.reindex(hi.abs().sort_values(ascending=False).index).head(8).round(2).to_string())

    print("\npreferred_dow counts (train):", {int(k): int(v) for k, v in train["preferred_dow"].value_counts().sort_index().items()})
    print("preferred_dow is excluded from the econometric models (weekend_ratio already captures weekday/weekend behaviour).")
    if d["const_cols"]:
        print(f"Dropping zero-variance columns in train: {d['const_cols']}")
    X_tr, X_te, pruned_cols = d["X_tr"], d["X_te"], d["pruned_cols"]
    y_tr, y_te = train[TARGET].values, test[TARGET].values

    save_csv(d["vif_full"].sort_values(ascending=False).round(2), "vif_full.csv", header=["VIF"])
    print("\nVIF (all features):")
    print(d["vif_full"].sort_values(ascending=False).round(1).head(8).to_string())
    print(f"\nVIF pruning (limit {VIF_LIMIT}, RFM protected). Dropped, in order: {d['dropped']}")
    print(f"Features kept for the econometric models ({len(pruned_cols)}): {pruned_cols}")
    save_csv(d["vif_pruned"].round(2), "vif_pruned.csv", header=["VIF"])
    print("VIF after pruning (top 5):", {k: round(float(v), 1) for k, v in d["vif_pruned"].sort_values(ascending=False).head(5).items()})

    # ---- B. K-Means segmentation ------------------------------------------------
    banner("STAGE 2B  K-Means segmentation (RFM)")
    seg_scaler = StandardScaler().fit(np.log1p(train[RFM]))
    S_tr, S_te = seg_scaler.transform(np.log1p(train[RFM])), seg_scaler.transform(np.log1p(test[RFM]))
    ks = list(range(2, 9))
    inertia, sil = [], []
    rng = np.random.RandomState(SEED)
    idx = rng.choice(len(S_tr), size=min(3000, len(S_tr)), replace=False)
    for k in ks:
        km_k = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(S_tr)
        inertia.append(km_k.inertia_)
        sil.append(silhouette_score(S_tr[idx], km_k.labels_[idx]))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(ks, inertia, marker="o"); ax[0].set_title("Elbow (inertia)"); ax[0].set_xlabel("k")
    ax[1].plot(ks, sil, marker="o"); ax[1].set_title("Silhouette"); ax[1].set_xlabel("k")
    save_fig("kmeans_elbow_silhouette.png")
    print("silhouette by k:", {k: round(float(s), 3) for k, s in zip(ks, sil)})
    best_ge3 = [k for k in ks if k >= 3][int(np.argmax([s for k, s in zip(ks, sil) if k >= 3]))]
    print(f"best silhouette among k>=3 is k={best_ge3}")
    print(f"best silhouette at k={ks[int(np.argmax(sil))]}; using k={K_CLUSTERS} (change K_CLUSTERS to override)")

    km = KMeans(n_clusters=K_CLUSTERS, n_init=20, random_state=SEED).fit(S_tr)
    train["cluster"], test["cluster"] = km.labels_, km.predict(S_te)

    cent = pd.DataFrame(km.cluster_centers_, columns=RFM)           # rank clusters by an RFM score (low recency is good)
    cent["score"] = -cent["recency"] + cent["frequency"] + cent["monetary"]
    order = cent["score"].sort_values(ascending=False).index.tolist()

    def name_segments():
        """Name clusters from their actual profile, not just their rank. Review the names before using them."""
        med = train.groupby("cluster")[RFM].median()
        if K_CLUSTERS != 4:
            return {c: f"Segment {r + 1}" for r, c in enumerate(order)}
        c1, c2, c3, c4 = order
        names = {c1: "Champions", c2: "Regular Customers", c4: "Lost / Churned"}
        # rank-3 cluster: recent but low-spend buyers are NOT 'at risk'; they are new or occasional buyers
        names[c3] = "New / Occasional Buyers" if med.loc[c3, "recency"] < med.loc[c2, "recency"] else "At-Risk Customers"
        return names

    label = name_segments()
    print("Segment names assigned from profile:", {int(k): v for k, v in label.items()})
    train["segment"], test["segment"] = train["cluster"].map(label), test["cluster"].map(label)

    def profile(df):
        g = df.groupby("segment")
        p = pd.DataFrame({
            "customers": g.size(), "share": (g.size() / len(df)).round(3),
            "median_recency_days": g["recency"].median(), "median_frequency": g["frequency"].median(),
            "median_monetary": g["monetary"].median().round(0), "high_value_rate": g[TARGET].mean().round(3),
            "lapsed_rate": g["target_spend"].apply(lambda s: (s == 0).mean()).round(3),
            "mean_target_spend": g["target_spend"].mean().round(0)})
        return p.loc[[label[c] for c in order]]

    prof_tr, prof_te = profile(train), profile(test)
    save_csv(prof_tr, "segment_profile_train.csv")
    save_csv(prof_te, "segment_profile_test.csv")
    print("\nSegment profile, TRAIN (features and next-period outcome):")
    print(prof_tr.to_string())
    print("\nSegment profile, TEST (same clusters applied to the later period; stability check):")
    print(prof_te.to_string())
    H, p = kruskal(*[g["target_spend"].values for _, g in test.groupby("segment")])
    print(f"\nKruskal-Wallis on TEST target_spend across segments: H={H:.1f}, p {'< 0.001' if p < 0.001 else '= ' + format(p, '.3f')}")

    fig, ax = plt.subplots(figsize=(6, 3.6))
    prof_te["high_value_rate"].plot.bar(ax=ax, color="#1F3A8C")
    ax.set_ylabel("Share high-value next period"); ax.set_xlabel(""); ax.set_title("Next-period high-value rate by segment (test)")
    plt.xticks(rotation=20, ha="right")
    save_fig("segment_high_value_rate.png")
    save_csv(train[["CustomerID", "segment"]], "segments_train.csv", index=False)
    save_csv(test[["CustomerID", "segment"]], "segments_test.csv", index=False)

    # ---- C. econometric models ----------------------------------------------------
    banner("STAGE 2C  Logit, Probit, LPM (fit on train; evaluated on the later test period)")
    Xa = sm.add_constant(X_tr[pruned_cols], has_constant="add")
    Xt = sm.add_constant(X_te[pruned_cols], has_constant="add")
    logit = sm.Logit(y_tr, Xa).fit(disp=0, maxiter=200)
    probit = sm.Probit(y_tr, Xa).fit(disp=0, maxiter=200)
    lpm = sm.OLS(y_tr, Xa).fit(cov_type="HC3")

    def ame_frame(model):
        m = model.get_margeff(at="overall", method="dydx").summary_frame()
        return m[["dy/dx", "Pr(>|z|)"]].rename(columns={"dy/dx": "AME", "Pr(>|z|)": "p"})

    ame = ame_frame(logit).join(ame_frame(probit), lsuffix="_logit", rsuffix="_probit")
    ame["LPM_coef"], ame["LPM_p_HC3"] = lpm.params.drop("const"), lpm.pvalues.drop("const")
    ame = ame.sort_values("AME_logit", key=lambda s: s.abs(), ascending=False)
    save_csv(ame.round(4), "ame_table.csv")
    print("\nAverage marginal effects per +1 standard deviation (log scale for skewed features):")
    ame_print = ame.round(4).copy()
    for c in ["p_logit", "p_probit", "LPM_p_HC3"]:
        ame_print[c] = ame[c].apply(fmt_p)
    print(ame_print.to_string())
    print("\nInterpretation: AME is the average change in P(high_value) for a +1 SD change in the feature.")

    rows = []
    for name, mdl in [("Logit", logit), ("Probit", probit), ("LPM", lpm)]:
        pt = mdl.predict(Xt)
        rows.append(dict(model=name, pseudo_r2_mcfadden=(round(mdl.prsquared, 4) if name != "LPM" else np.nan),
                         train_auc=round(roc_auc_score(y_tr, mdl.predict(Xa)), 4),
                         test_auc=round(roc_auc_score(y_te, pt), 4),
                         test_pr_auc=round(average_precision_score(y_te, pt), 4)))
    metrics = pd.DataFrame(rows)
    save_csv(metrics, "econometric_metrics.csv", index=False)
    print("\n" + metrics.to_string(index=False))

    # ---- D. RFM-only versus full features -------------------------------------------
    banner("STAGE 2D  Do behavioural features add value beyond RFM? (Logit)")
    m_rfm = sm.Logit(y_tr, sm.add_constant(X_tr[RFM], has_constant="add")).fit(disp=0)
    p_rfm = m_rfm.predict(sm.add_constant(X_te[RFM], has_constant="add"))
    p_full = logit.predict(Xt)
    auc_rfm, auc_full = roc_auc_score(y_te, p_rfm), roc_auc_score(y_te, p_full)
    rng = np.random.RandomState(SEED)
    n, diffs = len(y_te), []
    for _ in range(BOOT["econ"]):
        b = rng.randint(0, n, n)
        if y_te[b].min() == y_te[b].max():
            continue
        diffs.append(roc_auc_score(y_te[b], p_full.values[b]) - roc_auc_score(y_te[b], p_rfm.values[b]))
    lo, hi_ = np.percentile(diffs, [2.5, 97.5])
    cmp_df = pd.DataFrame([dict(rfm_only_auc=round(auc_rfm, 4), full_auc=round(auc_full, 4),
                                auc_gain=round(auc_full - auc_rfm, 4), ci_low=round(lo, 4), ci_high=round(hi_, 4),
                                n_features_full=len(pruned_cols))])
    save_csv(cmp_df, "rfm_vs_full_logit.csv", index=False)
    print(cmp_df.to_string(index=False))
    print("CI excludes 0: behavioural features add measurable value." if lo > 0 else
          "CI includes 0: no clear gain over RFM alone (report this honestly; it is still a valid finding).")
    print(f"\nAll tables and figures saved in '{RES_DIR}/'.")


# =============================================================================
# STAGE 3  MACHINE LEARNING, SHAP, GAIN AND LIFT
# =============================================================================
def stage3_ml_shap_and_lift(n_iter: int) -> None:
    lgb, shap = require("lightgbm"), require("shap")
    train, test = load_datasets()
    X_tr, y_tr = train[FEATURES], train[TARGET].values
    X_te, y_te = test[FEATURES], test[TARGET].values
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    print(f"train {X_tr.shape} (positives {y_tr.mean():.1%}), test {X_te.shape} (positives {y_te.mean():.1%})")

    # ---- A. train and tune (training period only) --------------------------------------
    banner("STAGE 3A  Training and tuning (5-fold stratified CV on the training period)")
    search_space = {
        "Random Forest": (RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=-1),
                          {"n_estimators": [200, 400, 600], "max_depth": [4, 6, 8, 12, None],
                           "min_samples_leaf": [3, 5, 10, 20], "max_features": ["sqrt", 0.5, 0.8]}),
        "Gradient Boosting": (GradientBoostingClassifier(random_state=SEED),
                              {"n_estimators": [100, 200, 300], "learning_rate": [0.02, 0.05, 0.1], "max_depth": [2, 3, 4],
                               "min_samples_leaf": [5, 10, 20], "subsample": [0.7, 0.85, 1.0]}),
        "LightGBM": (lgb.LGBMClassifier(is_unbalance=True, subsample_freq=1, random_state=SEED, verbose=-1, n_jobs=1),
                     {"n_estimators": [150, 300, 500], "learning_rate": [0.02, 0.05, 0.1], "num_leaves": [7, 15, 31],
                      "min_child_samples": [10, 20, 40], "subsample": [0.7, 0.85, 1.0],
                      "colsample_bytree": [0.6, 0.8, 1.0], "reg_lambda": [0.0, 1.0, 5.0]}),
    }
    best, cv_scores = {}, {}
    for name, (est, grid) in search_space.items():
        rs = RandomizedSearchCV(est, grid, n_iter=n_iter, scoring="roc_auc", cv=skf, random_state=SEED,
                                n_jobs=-1 if name != "LightGBM" else 1, refit=True)
        rs.fit(X_tr, y_tr)
        best[name], cv_scores[name] = rs.best_estimator_, rs.best_score_
        print(f"{name:<18} CV ROC-AUC {rs.best_score_:.4f}  best params {rs.best_params_}")

    logit_base = LogisticOnLogScale(ECON_FEATURES)
    oof_logit = np.zeros(len(y_tr))
    for tr_i, va_i in skf.split(X_tr, y_tr):
        m = LogisticOnLogScale(logit_base.cols).fit(X_tr.iloc[tr_i], y_tr[tr_i])
        oof_logit[va_i] = m.predict_proba(X_tr.iloc[va_i])[:, 1]
    cv_scores["Logistic (baseline)"] = roc_auc_score(y_tr, oof_logit)
    best["Logistic (baseline)"] = logit_base.fit(X_tr, y_tr)
    print(f"{'Logistic (baseline)':<18} CV ROC-AUC {cv_scores['Logistic (baseline)']:.4f}")
    winner = max([m for m in best if m != "Logistic (baseline)"], key=lambda m: cv_scores[m])
    print(f"\nBest ML model by CROSS-VALIDATION on train: {winner}")

    # ---- B. evaluate on the later test period ------------------------------------------
    banner("STAGE 3B  Test-period evaluation")

    def best_f1_threshold(model, name):
        """Classification threshold chosen from out-of-fold TRAIN predictions (never from the test set)."""
        oof = oof_logit if name == "Logistic (baseline)" else cross_val_predict(model, X_tr, y_tr, cv=skf, method="predict_proba")[:, 1]
        grid = np.linspace(0.05, 0.95, 91)
        return float(grid[int(np.argmax([f1_score(y_tr, oof >= t) for t in grid]))])

    rng = np.random.RandomState(SEED)
    boot_idx = [rng.randint(0, len(y_te), len(y_te)) for _ in range(BOOT["ml"])]
    boot_idx = [b for b in boot_idx if y_te[b].min() != y_te[b].max()]
    rows, test_prob = [], {}
    for name, model in best.items():
        p = model.predict_proba(X_te)[:, 1]
        test_prob[name] = p
        thr = best_f1_threshold(model, name)
        pred = p >= thr
        aucs = [roc_auc_score(y_te[b], p[b]) for b in boot_idx]
        rows.append(dict(model=name, cv_auc_train=round(cv_scores[name], 4), test_auc=round(roc_auc_score(y_te, p), 4),
                         auc_ci_low=round(np.percentile(aucs, 2.5), 4), auc_ci_high=round(np.percentile(aucs, 97.5), 4),
                         test_pr_auc=round(average_precision_score(y_te, p), 4), threshold=round(thr, 2),
                         f1=round(f1_score(y_te, pred), 4), precision=round(precision_score(y_te, pred), 4),
                         recall=round(recall_score(y_te, pred), 4), brier=round(brier_score_loss(y_te, p), 4)))
    comp = pd.DataFrame(rows).sort_values("test_auc", ascending=False)
    save_csv(comp, "model_comparison.csv", index=False)
    print(comp.to_string(index=False))
    print("\nThresholds are chosen on out-of-fold training predictions to maximise F1. Models trained with class weights")
    print("(Random Forest, LightGBM) output shifted probabilities, so read the Brier score and calibration plot with care.")

    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, p in test_prob.items():
        fr, mp = calibration_curve(y_te, p, n_bins=10, strategy="quantile")
        ax.plot(mp, fr, marker="o", label=name)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("Predicted probability"); ax.set_ylabel("Observed share high-value"); ax.set_title("Calibration (test period)")
    ax.legend(fontsize=8)
    save_fig("calibration_curves.png", tight_bbox=True)

    # ---- C. RFM-only versus full (LightGBM) ----------------------------------------------
    banner("STAGE 3C  Do behavioural features add value beyond RFM? (LightGBM)")
    p_rfm = clone(best["LightGBM"]).fit(X_tr[RFM], y_tr).predict_proba(X_te[RFM])[:, 1]
    p_full = test_prob["LightGBM"]
    diffs = [roc_auc_score(y_te[b], p_full[b]) - roc_auc_score(y_te[b], p_rfm[b]) for b in boot_idx]
    c_df = pd.DataFrame([dict(rfm_only_auc=round(roc_auc_score(y_te, p_rfm), 4), full_auc=round(roc_auc_score(y_te, p_full), 4),
                              auc_gain=round(roc_auc_score(y_te, p_full) - roc_auc_score(y_te, p_rfm), 4),
                              ci_low=round(np.percentile(diffs, 2.5), 4), ci_high=round(np.percentile(diffs, 97.5), 4))])
    save_csv(c_df, "rfm_vs_full_lightgbm.csv", index=False)
    print(c_df.to_string(index=False))
    print("CI excludes 0: behavioural features add measurable value." if c_df.loc[0, "ci_low"] > 0
          else "CI includes 0: no clear gain over RFM alone (a valid finding).")

    # ---- D. SHAP on the best model (chosen by CV score on train) ---------------------------
    banner(f"STAGE 3D  SHAP ({winner}, computed on the test period)")
    sv = shap.TreeExplainer(best[winner]).shap_values(X_te)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    shap.summary_plot(sv, X_te, show=False, max_display=15)
    plt.title(f"SHAP summary ({winner}, test period)")
    save_fig("shap_beeswarm.png", tight_bbox=True)
    shap.summary_plot(sv, X_te, plot_type="bar", show=False, max_display=15)
    save_fig("shap_bar.png", tight_bbox=True)
    shap_imp = pd.Series(np.abs(sv).mean(axis=0), index=FEATURES).sort_values(ascending=False)
    save_csv(shap_imp.round(4), "shap_importance.csv", header=["mean_abs_shap"])
    print("Mean |SHAP| ranking:")
    print(shap_imp.round(4).to_string())

    ame_path = os.path.join(RES_DIR, "ame_table.csv")
    if os.path.exists(ame_path):
        ame = pd.read_csv(ame_path, index_col=0)
        common = [f for f in ame.index if f in shap_imp.index]
        cmp_rank = pd.DataFrame({"abs_AME_logit": ame.loc[common, "AME_logit"].abs(), "mean_abs_SHAP": shap_imp[common]})
        cmp_rank["rank_AME"] = cmp_rank["abs_AME_logit"].rank(ascending=False).astype(int)
        cmp_rank["rank_SHAP"] = cmp_rank["mean_abs_SHAP"].rank(ascending=False).astype(int)
        cmp_rank = cmp_rank.sort_values("rank_SHAP")
        rho, pval = spearmanr(cmp_rank["rank_AME"], cmp_rank["rank_SHAP"])
        save_csv(cmp_rank.round(4), "shap_vs_ame_ranking.csv")
        print("\nSHAP rank vs Logit AME rank (features present in both):")
        print(cmp_rank.round(4).to_string())
        print(f"Spearman rank correlation = {rho:.2f} (p = {pval:.3f}, n = {len(common)})")
        top3_shap, top3_ame = set(cmp_rank.nsmallest(3, "rank_SHAP").index), set(cmp_rank.nsmallest(3, "rank_AME").index)
        print(f"Top 3 by SHAP: {sorted(top3_shap)} | Top 3 by AME: {sorted(top3_ame)} | overlap {len(top3_shap & top3_ame)}/3")
    else:
        print("results/ame_table.csv not found; run stage 2 first to compare SHAP with marginal effects.")

    # ---- E. business evaluation: cumulative gain and lift -------------------------------------
    banner("STAGE 3E  Gain and lift (revenue captured by targeting top-ranked customers)")
    spend = test["target_spend"].values
    rfm_logit = LogisticOnLogScale(RFM).fit(X_tr, y_tr)
    scores = {f"{winner} (all features)": test_prob[winner], "RFM-only logistic": rfm_logit.predict_proba(X_te)[:, 1]}

    def gain_curve(score):
        o = np.argsort(-score, kind="mergesort")
        return (np.arange(1, len(score) + 1) / len(score), np.cumsum(spend[o]) / spend.sum(), np.cumsum(y_te[o]) / y_te.sum())

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    tab = []
    for name, sc in scores.items():
        x, cr, ch = gain_curve(sc)
        ax[0].plot(x, cr, label=name)
        ax[1].plot(x, ch, label=name)
        for frac in (0.10, 0.20, 0.30):
            k = int(round(frac * len(sc)))
            tab.append(dict(model=name, top_share=f"{int(frac * 100)}%", revenue_captured=round(float(cr[k - 1]), 3),
                            revenue_lift=round(float(cr[k - 1] / frac), 2), high_value_captured=round(float(ch[k - 1]), 3)))
    for a, t in zip(ax, ["Share of next-period revenue captured", "Share of high-value customers captured"]):
        a.plot([0, 1], [0, 1], "k--", lw=1, label="Random targeting")
        a.set_xlabel("Share of customers contacted (ranked by model)"); a.set_title(t, fontsize=10); a.legend(fontsize=8)
    save_fig("gain_curves.png", tight_bbox=True)
    for frac in (0.10, 0.20, 0.30):
        tab.append(dict(model="Random targeting", top_share=f"{int(frac * 100)}%", revenue_captured=frac,
                        revenue_lift=1.0, high_value_captured=frac))
    gain_tab = pd.DataFrame(tab)
    save_csv(gain_tab, "gain_lift_table.csv", index=False)
    print(gain_tab.to_string(index=False))
    print("\nRead as: contacting the top 20% of customers ranked by the model captures X% of next-period revenue (random = 20%).")
    print(f"\nAll tables and figures saved in '{RES_DIR}/'.")


# =============================================================================
# STAGE 4  ROBUSTNESS CHECKS
# =============================================================================
def stage4_robustness() -> None:
    lgb = require("lightgbm")
    train0, test0 = load_datasets()
    rng = np.random.RandomState(SEED)

    def auc_ci(y, p):
        idx = [rng.randint(0, len(y), len(y)) for _ in range(BOOT["robust"])]
        a = [roc_auc_score(y[b], p[b]) for b in idx if y[b].min() != y[b].max()]
        return roc_auc_score(y, p), np.percentile(a, 2.5), np.percentile(a, 97.5)

    def run_time_based(tr, te, target, label):
        """Fit on the earlier period, evaluate on the later period."""
        ytr, yte = tr[target].values, te[target].values
        p_log = LogisticOnLogScale(ECON_FEATURES).fit(tr[FEATURES], ytr).predict_proba(te[FEATURES])[:, 1]
        p_lgb = lgb.LGBMClassifier(**LGB_PARAMS).fit(tr[FEATURES], ytr).predict_proba(te[FEATURES])[:, 1]
        p_rfm = LogisticOnLogScale(RFM).fit(tr[FEATURES], ytr).predict_proba(te[FEATURES])[:, 1]
        a_log, lo, hi = auc_ci(yte, p_log)
        a_lgb, a_rfm = roc_auc_score(yte, p_lgb), roc_auc_score(yte, p_rfm)
        return dict(scenario=label, validation="train earlier period -> test later period", n_train=len(tr), n_test=len(te),
                    positive_rate_test=round(float(yte.mean()), 3), logistic_auc=round(a_log, 4),
                    logistic_ci=f"[{lo:.4f}, {hi:.4f}]", lightgbm_auc=round(a_lgb, 4), rfm_only_auc=round(a_rfm, 4),
                    gain_full_vs_rfm=round(a_log - a_rfm, 4))

    df = load_clean()
    print(f"clean transactions: {len(df):,} lines, {df['CustomerID'].nunique():,} customers")

    def rebuilt(cfg, capped):
        X, spend = customer_dataset(df, cfg, capped)
        X["high_value"], _ = high_value_label(spend, HIGH_VALUE_PCT)
        return X.reset_index()

    print("\nRebuilding features (capped) to verify they match stage 1 ...")
    chk = rebuilt(WINDOWS["train"], True).merge(train0, on="CustomerID", suffixes=("_new", "_s1"))
    diffs = {f: float(np.abs(chk[f + "_new"] - chk[f + "_s1"]).max()) for f in FEATURES}
    save_csv(pd.Series(diffs), "robustness_feature_check.csv", header=["max_abs_diff_vs_script1"])
    print(f"  customers matched: {len(chk):,} of {len(train0):,}; largest absolute difference across features: {max(diffs.values()):.2e}")
    assert len(chk) == len(train0) and max(diffs.values()) < 1e-6, "Rebuilt features differ from stage 1: stop and investigate"
    print("  OK: the rebuild matches stage 1 exactly.")

    banner("STAGE 4, CHECK 1  Alternative target thresholds")
    rows = []
    for target, lab in [("high_value_top20", "Target: top 20% of spend"), ("high_value", "Baseline: top 25% of spend"),
                        ("high_value_top30", "Target: top 30% of spend")]:
        rows.append(run_time_based(train0, test0, target, lab))

    banner("STAGE 4, CHECK 2  Uncapped features (no IQR x 3 winsorising)")
    tr_u, te_u = rebuilt(WINDOWS["train"], False), rebuilt(WINDOWS["test"], False)
    rows.append(run_time_based(tr_u, te_u, "high_value", "Features uncapped (top 25% target)"))

    banner("STAGE 4, CHECK 3  Random stratified split vs time-based split")
    y = test0["high_value"].values
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    p_log, p_rfm = np.zeros(len(y)), np.zeros(len(y))
    for tr_i, va_i in skf.split(test0[FEATURES], y):
        p_log[va_i] = LogisticOnLogScale(ECON_FEATURES).fit(test0[FEATURES].iloc[tr_i], y[tr_i]).predict_proba(test0[FEATURES].iloc[va_i])[:, 1]
    p_lgb = cross_val_predict(lgb.LGBMClassifier(**LGB_PARAMS), test0[FEATURES], y, cv=skf, method="predict_proba")[:, 1]
    for tr_i, va_i in skf.split(test0[FEATURES], y):
        p_rfm[va_i] = LogisticOnLogScale(RFM).fit(test0[FEATURES].iloc[tr_i], y[tr_i]).predict_proba(test0[FEATURES].iloc[va_i])[:, 1]
    a_log, lo, hi = auc_ci(y, p_log)
    rows.append(dict(scenario="Random 5-fold split within the later period", validation="random stratified CV, same period",
                     n_train=int(len(y) * 0.8), n_test=len(y), positive_rate_test=round(float(y.mean()), 3),
                     logistic_auc=round(a_log, 4), logistic_ci=f"[{lo:.4f}, {hi:.4f}]",
                     lightgbm_auc=round(roc_auc_score(y, p_lgb), 4), rfm_only_auc=round(roc_auc_score(y, p_rfm), 4),
                     gain_full_vs_rfm=round(a_log - roc_auc_score(y, p_rfm), 4)))

    summary = pd.DataFrame(rows)
    save_csv(summary, "robustness_summary.csv", index=False)
    banner("STAGE 4  SUMMARY")
    print(summary[["scenario", "positive_rate_test", "logistic_auc", "logistic_ci", "lightgbm_auc", "rfm_only_auc",
                   "gain_full_vs_rfm"]].to_string(index=False))
    base = summary.loc[summary["scenario"].str.startswith("Baseline"), "logistic_auc"].iloc[0]
    spread = summary.iloc[:4]["logistic_auc"].max() - summary.iloc[:4]["logistic_auc"].min()
    print(f"\nSpread of logistic test AUC across the four time-based scenarios: {spread:.4f} (baseline {base:.4f}).")
    print("The spread mostly reflects the changing label definition itself (a different threshold changes the task); the")
    print("capping rule alone moves the AUC very little. Compare the 'Features uncapped' row with the baseline row.")
    rnd = summary.iloc[-1]["logistic_auc"]
    print(f"Random split AUC {rnd:.4f} vs time-based {base:.4f}: a random split " +
          ("looks more optimistic than the time-based test." if rnd > base + 0.005 else "gives a similar answer to the time-based test."))
    print(f"\nSaved to '{RES_DIR}/': robustness_summary.csv, robustness_feature_check.csv")


# =============================================================================
# STAGE 5  INTERPRETING THE LOGIT MODEL
# =============================================================================
def stage5_logit_interpretation() -> None:
    d = econometric_design()
    train, test = d["train"], d["test"]
    X_tr, X_te, cols, T_tr = d["X_tr"], d["X_te"], d["pruned_cols"], d["T_tr"]
    y_tr, y_te = train[TARGET].values, test[TARGET].values
    print(f"Features kept ({len(cols)}): {cols}")

    Xa = sm.add_constant(X_tr[cols], has_constant="add")
    Xt = sm.add_constant(X_te[cols], has_constant="add")
    logit = sm.Logit(y_tr, Xa).fit(disp=0, maxiter=200)
    ame = logit.get_margeff(at="overall", method="dydx").summary_frame()["dy/dx"]
    ci = logit.conf_int()
    sd_log = T_tr[cols].std()                           # SD of each (log-)feature on the training data
    out = pd.DataFrame({
        "coef_per_SD": logit.params.drop("const"), "std_err": logit.bse.drop("const"),
        "odds_ratio_per_SD": np.exp(logit.params.drop("const")),
        "OR_ci_low": np.exp(ci.drop("const")[0]), "OR_ci_high": np.exp(ci.drop("const")[1]),
        "p_value": logit.pvalues.drop("const"), "AME_per_SD": ame})
    # for log-transformed features a DOUBLING of the raw value moves the log by ln(2):
    # odds multiplier = exp(beta_per_SD * ln2 / SD_of_log_feature)
    is_log = [c in LOG_FEATURES for c in out.index]
    out["odds_ratio_per_doubling"] = np.where(is_log, np.exp(out["coef_per_SD"] * np.log(2) / sd_log.reindex(out.index)), np.nan)
    out = out.sort_values("odds_ratio_per_SD", key=lambda s: np.abs(np.log(s)), ascending=False)
    save_csv(out.round(4), "logit_odds_ratios.csv")

    banner("STAGE 5  Logit: coefficients, odds ratios, marginal effects (fitted on the training period)", width=78)
    show = out.copy()
    show["p_value"] = show["p_value"].apply(fmt_p)
    print(show[["coef_per_SD", "odds_ratio_per_SD", "OR_ci_low", "OR_ci_high", "p_value", "AME_per_SD",
                "odds_ratio_per_doubling"]].round(3).to_string())
    print(f"\nMcFadden pseudo-R2 = {logit.prsquared:.3f} | train AUC = {roc_auc_score(y_tr, logit.predict(Xa)):.4f} "
          f"| test AUC = {roc_auc_score(y_te, logit.predict(Xt)):.4f}")
    if "monetary" in out.index:
        r = out.loc["monetary"]
        print("\nHow to read a row (example, monetary):")
        print(f"  +1 SD of log-spend multiplies the odds of being high-value by {r['odds_ratio_per_SD']:.2f} "
              f"(95% CI {r['OR_ci_low']:.2f}-{r['OR_ci_high']:.2f}).")
        print(f"  Doubling spend multiplies the odds by about {r['odds_ratio_per_doubling']:.2f}.")
        print(f"  The average change in probability is {r['AME_per_SD'] * 100:+.1f} percentage points per +1 SD (AME).")

    banner("Scenarios: predicted probability of high-value status for a typical customer", width=78)
    med = train[ECON_FEATURES].median()

    def predict_row(row):
        T = row.to_frame().T.astype(float).copy()
        for c in LOG_FEATURES:
            T[c] = np.log1p(T[c])
        Xr = sm.add_constant(d["standardise"](T)[cols], has_constant="add")
        return float(logit.predict(Xr)[0])

    ladders = {"monetary": [250, 500, 1000, 2000, 4000, 8000], "recency": [7, 30, 90, 180, 300],
               "active_months": [1, 2, 4, 6, 9, 12]}
    rows = []
    for feat, values in ladders.items():
        for val in values:
            r = med.copy()
            r[feat] = val
            rows.append(dict(feature_changed=feat, value=val, predicted_probability=round(predict_row(r), 3)))
    scen = pd.DataFrame(rows)
    save_csv(scen, "logit_scenarios.csv", index=False)
    print("All other features held at their training-period median:", {k: round(float(v), 2) for k, v in med.items() if k in RFM + ["active_months"]})
    for feat in ladders:
        s = scen[scen["feature_changed"] == feat]
        print(f"  {feat:<14}" + "  ".join(f"{int(v)}: {p:.0%}" for v, p in zip(s["value"], s["predicted_probability"])))
    print("Note: a 'typical' customer built from medians is only an illustration; real customers have correlated features.")

    seg_path = os.path.join(RES_DIR, "segments_test.csv")
    if os.path.exists(seg_path):
        chk = test[["CustomerID", TARGET]].copy()
        chk["pred"] = logit.predict(Xt).values
        chk = chk.merge(pd.read_csv(seg_path), on="CustomerID")
        by = chk.groupby("segment").agg(customers=("pred", "size"), mean_predicted=("pred", "mean"),
                                        observed_rate=(TARGET, "mean")).round(3)
        by["gap"] = (by["mean_predicted"] - by["observed_rate"]).round(3)
        save_csv(by, "logit_by_segment.csv")
        banner("Mean predicted vs observed high-value rate by segment (test period)", width=78)
        print(by.sort_values("observed_rate", ascending=False).to_string())
        print("A small gap means the model's probabilities are honest at the segment level, not only its ranking.")
    else:
        print("\n(results/segments_test.csv not found; run stage 2 first for the by-segment check.)")
    print(f"\nSaved to '{RES_DIR}/': logit_odds_ratios.csv, logit_scenarios.csv, logit_by_segment.csv")


# =============================================================================
# STAGE 6  PURCHASE RHYTHM: EVIDENCE CONSISTENT WITH HABIT?
# =============================================================================
def stage6_purchase_rhythm() -> None:
    """cv_gap = std of days between purchase days / mean gap (lower = more regular);
    overdue_ratio = recency / mean gap (above 1 = later than the customer's own rhythm).
    Evidence CONSISTENT with habit, never proof: wholesale customers also restock on regular cycles."""
    train0, test0 = load_datasets()
    df = load_clean()

    def regularity(feat_start, feat_end):
        w = window(df, feat_start, feat_end)
        days = w.assign(day=w["InvoiceDate"].dt.normalize()).drop_duplicates(["CustomerID", "day"])
        days = days.sort_values(["CustomerID", "day"])
        days["gap"] = days.groupby("CustomerID")["day"].diff().dt.days
        g = days.groupby("CustomerID").agg(n_days=("day", "size"), mean_gap=("gap", "mean"), std_gap=("gap", "std"))
        g["cv_gap"] = g["std_gap"] / g["mean_gap"]
        return g.reset_index()

    def build(base, feat_window):
        dd = base.merge(regularity(*feat_window), on="CustomerID", how="left")
        dd["eligible"] = (dd["n_days"] >= MIN_DAYS) & dd["mean_gap"].notna() & (dd["mean_gap"] > 0)
        dd["overdue_ratio"] = dd["recency"] / dd["mean_gap"]
        return dd

    tr, te = build(train0, WINDOWS["train"]["feat"]), build(test0, WINDOWS["test"]["feat"])
    print(f"Eligible customers (>= {MIN_DAYS} purchase days): train {tr['eligible'].sum():,} of {len(tr):,} "
          f"({tr['eligible'].mean():.0%}), test {te['eligible'].sum():,} of {len(te):,} ({te['eligible'].mean():.0%})")
    tr_e, te_e = tr[tr["eligible"]].copy(), te[te["eligible"]].copy()
    print(f"High-value rate among eligible: train {tr_e[TARGET].mean():.1%}, test {te_e[TARGET].mean():.1%}")

    banner("STAGE 6A  Regularity by segment (eligible customers, feature window)", width=76)
    rows = []
    for name, dd in [("train", tr_e), ("test", te_e)]:
        sp = os.path.join(RES_DIR, f"segments_{name}.csv")
        if not os.path.exists(sp):
            print(f"({sp} not found; run stage 2 first for the by-segment view)")
            continue
        dd = dd.merge(pd.read_csv(sp), on="CustomerID")
        grp = dd.groupby("segment")
        t = pd.DataFrame({"eligible_customers": grp.size(), "median_purchase_days": grp["n_days"].median(),
                          "median_mean_gap_days": grp["mean_gap"].median().round(1),
                          "median_cv_gap": grp["cv_gap"].median().round(2),
                          "median_overdue_ratio": grp["overdue_ratio"].median().round(2),
                          "high_value_rate": grp[TARGET].mean().round(3)})
        t.insert(0, "period", name)
        rows.append(t.reset_index())
        H, p = kruskal(*[g["cv_gap"].values for _, g in dd.groupby("segment")])
        print(f"\n{name.upper()}  (Kruskal-Wallis on cv_gap across segments: H = {H:.1f}, p {'< 0.001' if p < 0.001 else '= ' + format(p, '.3f')})")
        print(t.drop(columns="period").sort_values("high_value_rate", ascending=False).to_string())
    if rows:
        save_csv(pd.concat(rows), "habit_by_segment.csv", index=False)
        print("\nRead as: habit would show up as LOWER cv_gap (more regular) and shorter gaps in the high-value segments.")

    banner("STAGE 6B  Do regularity features improve prediction? (eligible customers, later test period)", width=76)
    logs = ["recency", "frequency", "monetary", "overdue_ratio"]
    sets = {"M0: RFM": ["recency", "frequency", "monetary"],
            "M1: RFM + active months": ["recency", "frequency", "monetary", "active_months"],
            "M2: M1 + cv_gap": ["recency", "frequency", "monetary", "active_months", "cv_gap"],
            "M3: M2 + overdue_ratio": ["recency", "frequency", "monetary", "active_months", "cv_gap", "overdue_ratio"]}

    def prep(dd, cols):
        X = dd[cols].copy()
        for c in logs:
            if c in X:
                X[c] = np.log1p(X[c])
        return X

    def fit(cols):
        sc = StandardScaler().fit(prep(tr_e, cols))
        Xa = sm.add_constant(pd.DataFrame(sc.transform(prep(tr_e, cols)), columns=cols), has_constant="add")
        Xt = sm.add_constant(pd.DataFrame(sc.transform(prep(te_e, cols)), columns=cols), has_constant="add")
        m = sm.Logit(tr_e[TARGET].values, Xa).fit(disp=0, maxiter=200)
        return m, m.predict(Xt).values

    y = te_e[TARGET].values
    rng = np.random.RandomState(SEED)
    bidx = [b for b in (rng.randint(0, len(y), len(y)) for _ in range(BOOT["rhythm"])) if y[b].min() != y[b].max()]
    models, preds = {}, {}
    for name, cols in sets.items():
        models[name], preds[name] = fit(cols)

    ref, res, prev = "M1: RFM + active months", [], None
    for name in sets:
        p = preds[name]
        auc = roc_auc_score(y, p)
        row = dict(model=name, n_features=len(sets[name]), pseudo_r2=round(models[name].prsquared, 4), test_auc=round(auc, 4))
        dd_ = [roc_auc_score(y[b], p[b]) - roc_auc_score(y[b], preds[ref][b]) for b in bidx]
        row["auc_vs_M1"] = round(auc - roc_auc_score(y, preds[ref]), 4)
        row["ci_low"], row["ci_high"] = round(np.percentile(dd_, 2.5), 4), round(np.percentile(dd_, 97.5), 4)
        if prev is not None:       # likelihood-ratio test against the previous nested model (training data)
            lr = 2 * (models[name].llf - models[prev].llf)
            row["LR_test_p_vs_previous"] = round(float(chi2.sf(lr, len(sets[name]) - len(sets[prev]))), 4)
        res.append(row)
        prev = name
    inc = pd.DataFrame(res)
    save_csv(inc, "habit_incremental_value.csv", index=False)
    print(inc.to_string(index=False))
    print("\nauc_vs_M1 and its interval are measured against M1 (RFM + active months). LR_test_p compares each model with the one above it.")

    ame = models["M3: M2 + overdue_ratio"].get_margeff(at="overall", method="dydx").summary_frame()[["dy/dx", "Pr(>|z|)"]]
    ame.columns = ["AME_per_SD", "p_value"]
    ame["sign_expected_if_habit"] = ["", "", "", "", "negative (more regular = more likely high-value)",
                                     "negative (more overdue = less likely high-value)"][:len(ame)] if len(ame) == 6 else ""
    save_csv(ame.round(4), "habit_ame.csv")
    print("\nM3 average marginal effects (per +1 SD):")
    ap = ame.copy()
    ap["p_value"] = ap["p_value"].apply(fmt_p)
    print(ap.round(4).to_string())

    gain = float(inc.loc[inc["model"].str.startswith("M3"), "auc_vs_M1"].iloc[0])
    print("\nHow to read this:")
    print(f"  Adding rhythm features changes test AUC by {gain:+.4f} versus RFM + active months.")
    print("  Habit-consistent pattern needs BOTH: negative cv_gap AME and negative overdue_ratio AME, and a segment pattern in Part A.")
    print("  If the AUC gain interval includes 0, report it as: rhythm features add no measurable predictive value beyond RFM.")
    print("  Whatever the result, describe it as evidence consistent (or not) with habit, never as proof, and note that")
    print("  regular restocking by wholesale customers produces the same pattern as consumer habit.")
    print(f"\nSaved to '{RES_DIR}/': habit_by_segment.csv, habit_incremental_value.csv, habit_ame.csv")


# =============================================================================
# STAGE 7  OUTPUT MANIFEST (report and slide coordination)
# =============================================================================
MANIFEST = [
    # (file relative to OUT_DIR, thesis item, thesis section, suggested slide use)
    ("cleaning_log.csv", "Table 4.1 Cleaning log", "4.1.1", "Data: 10-step cleaning funnel"),
    ("dataset_summary.csv", "Table 4.2 Observation windows and cohorts", "4.1.1", "Design: train / test windows"),
    ("results/segment_profile_train.csv", "Table 4.3 Segment profiles (train)", "4.1.2", "Segments: profile table"),
    ("results/segment_profile_test.csv", "Table 4.3 Segment profiles (test columns)", "4.1.2", "Segments: stability on later period"),
    ("results/kmeans_elbow_silhouette.png", "Figure 4.1 Elbow and silhouette", "4.1.2", "Method: choice of k"),
    ("results/segment_high_value_rate.png", "Figure 4.2 High-value rate by segment", "4.1.2", "Segments: headline chart"),
    ("results/ame_table.csv", "Table 4.4 Average marginal effects", "4.2.1", "Econometrics: key drivers"),
    ("results/econometric_metrics.csv", "Table 4.5 Econometric model fit", "4.2.1", "Econometrics: Logit / Probit / LPM fit"),
    ("results/model_comparison.csv", "Table 4.6 Model comparison", "4.2.2", "ML: four models, similar AUC"),
    ("results/calibration_curves.png", "Figure 4.3 Calibration curves", "4.2.2", "ML: calibration (appendix slide)"),
    ("results/rfm_vs_full_logit.csv", "Table 4.7 RFM-only vs full features (Logit)", "4.2.3", "Added value of behavioural features"),
    ("results/rfm_vs_full_lightgbm.csv", "Table 4.7 RFM-only vs full features (LightGBM)", "4.2.3", "Added value of behavioural features"),
    ("results/shap_importance.csv", "Table 4.8 SHAP importance", "4.2.4", "Explainability: SHAP ranking"),
    ("results/shap_vs_ame_ranking.csv", "Table 4.8 SHAP and Logit marginal-effect ranks", "4.2.4", "Explainability: agreement of methods"),
    ("results/shap_beeswarm.png", "Figure 4.4 SHAP summary", "4.2.4", "Explainability: SHAP chart"),
    ("results/gain_lift_table.csv", "Table 4.9 Gain and lift", "4.2.5", "Business value: top 20% captures about 71% of revenue"),
    ("results/gain_curves.png", "Figure 4.5 Cumulative gain", "4.2.5", "Business value: gain chart"),
    ("results/robustness_summary.csv", "Table 4.10 Alternative definitions and validation designs", "4.2.6", "Robustness"),
    ("results/logit_odds_ratios.csv", "Table 4.11 Logit coefficients, odds ratios, marginal effects", "4.2.7", "Interpretation: odds ratios"),
    ("results/logit_scenarios.csv", "Table 4.12 Predicted probability scenarios", "4.2.7", "Interpretation: worked examples"),
    ("results/logit_by_segment.csv", "Table 4.13 Predicted vs observed by segment", "4.2.7", "Interpretation: calibration by segment"),
    ("results/habit_by_segment.csv", "Table 4.14 Purchase rhythm by segment", "4.2.8", "Psychology: habit test"),
    ("results/habit_incremental_value.csv", "Table 4.15 Do rhythm features improve prediction?", "4.2.8", "Psychology: habit test result"),
    ("results/habit_ame.csv", "Table 4.15 (marginal effects, text)", "4.2.8", "Psychology: signs of cv_gap and overdue_ratio"),
    ("results/vif_full.csv", "Table A1 Variance inflation factors (before)", "Appendix A", "Appendix"),
    ("results/vif_pruned.csv", "Table A1 Variance inflation factors (after)", "Appendix A", "Appendix"),
    ("results/correlation_heatmap.png", "Figure A1 Feature correlations", "Appendix A", "Appendix"),
]


def stage7_manifest() -> None:
    banner("STAGE 7  Output manifest")
    rows = []
    for rel, item, section, slide in MANIFEST:
        rows.append(dict(file=rel, thesis_item=item, thesis_section=section, suggested_slide_use=slide,
                         exists=os.path.exists(os.path.join(OUT_DIR, rel))))
    man = pd.DataFrame(rows)
    save_csv(man, "output_manifest.csv", index=False)
    print(man[["file", "thesis_item", "exists"]].to_string(index=False))
    missing = man.loc[~man["exists"], "file"].tolist()
    print(f"\n{len(man) - len(missing)} of {len(man)} outputs present." + (f" Missing: {missing}" if missing else ""))
    print("Tables 4.16 and 4.17 (hypothesis outcomes, psychological constructs) are interpretive summaries of the tables above.")


# =============================================================================
# MAIN
# =============================================================================
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.environ.get("ORII_PATH", "online_retail_II.xlsx"), help="path to online_retail_II.xlsx")
    ap.add_argument("--out", default=os.environ.get("ORII_OUT", "outputs"), help="output directory")
    ap.add_argument("--stages", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6, 7], choices=range(1, 8), help="stages to run")
    ap.add_argument("--n-iter", type=int, default=int(os.environ.get("ORII_NITER", N_ITER)), help="random-search iterations per model (stage 3)")
    ap.add_argument("--quick", action="store_true", help="smoke test: fewer tuning and bootstrap rounds (numbers will differ from the thesis)")
    args, _ = ap.parse_known_args(argv)          # tolerant of the extra arguments Colab / Jupyter pass in

    set_paths(args.out)
    _econometric_design_cached.cache_clear()
    n_iter = args.n_iter
    if args.quick:
        n_iter = 3
        for k in BOOT:
            BOOT[k] = 50
    stages = sorted(set(args.stages))
    print(f"Stages: {stages} | data: {args.data} | output: {args.out}" + (" | QUICK MODE" if args.quick else ""))

    if 1 in stages:
        stage1_clean_and_build(args.data)
    elif any(s in stages for s in (2, 3, 4, 5, 6)) and not os.path.exists(os.path.join(OUT_DIR, "train_dataset.csv")):
        sys.exit(f"{OUT_DIR}/train_dataset.csv not found: run stage 1 first.")
    if 2 in stages:
        stage2_segmentation_and_econometrics()
    if 3 in stages:
        stage3_ml_shap_and_lift(n_iter)
    if 4 in stages:
        stage4_robustness()
    if 5 in stages:
        stage5_logit_interpretation()
    if 6 in stages:
        stage6_purchase_rhythm()
    if 7 in stages:
        stage7_manifest()
    print("\nDone.")


if __name__ == "__main__":
    main()
