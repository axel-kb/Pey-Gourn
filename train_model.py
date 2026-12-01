"""Reproducible training, 5-fold GroupKFold tuning, hold-out evaluation, and export.

Matches the exact data pipeline, sampling (RANDOM_STATE=42, 2,500 users),
and GroupShuffleSplit in ICT336_130_Notebook.ipynb, then completes the
Week 3 GridSearchCV tuning, single hold-out test evaluation, fairness audit,
and exports model.joblib + model_info.json.
"""

from datetime import datetime, timezone
import glob
import json
import os
import warnings

import joblib
import kagglehub
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from custom_transformers import ProductStatsEncoder

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

FEATURE_COLS = [
    "order_number",
    "order_dow",
    "order_hour_of_day",
    "days_since_prior_order",
    "add_to_cart_order",
    "product_id",
    "department",
]
NUMERIC_COLS = [
    "order_number",
    "order_dow",
    "order_hour_of_day",
    "days_since_prior_order",
    "add_to_cart_order",
    "prod_smoothed_reorder_rate",
    "prod_log_popularity",
]
CATEGORICAL_COLS = ["department"]


def load_dataset():
    csv_files = glob.glob("*.csv")
    if csv_files:
        data_path = csv_files[0]
    else:
        dataset_dir = kagglehub.dataset_download(
            "hunter0007/ecommerce-dataset-for-predictive-marketing-2023"
        )
        downloaded_csvs = glob.glob(
            os.path.join(dataset_dir, "**", "*.csv"), recursive=True
        )
        if not downloaded_csvs:
            raise FileNotFoundError(f"No CSV found inside {dataset_dir}")
        data_path = downloaded_csvs[0]

    print(f"Loaded dataset from: {data_path}")
    df_raw = pd.read_csv(data_path)
    df_returning = df_raw[df_raw["order_number"] > 1].copy()

    unique_users = df_returning["user_id"].drop_duplicates().sort_values()
    sampled_users = unique_users.sample(
        n=min(2500, len(unique_users)), random_state=RANDOM_STATE
    )
    df = (
        df_returning[df_returning["user_id"].isin(sampled_users)]
        .copy()
        .reset_index(drop=True)
    )
    return df_raw, df_returning, df


def build_pipeline(estimator, smoothing=20.0):
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERIC_COLS,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_COLS,
            ),
        ]
    )
    return Pipeline(
        [
            ("product_encoder", ProductStatsEncoder(smoothing=smoothing)),
            ("preprocessor", preprocessor),
            ("model", estimator),
        ]
    )


def main():
    df_raw, df_returning, df = load_dataset()
    print(f"Raw shape: {df_raw.shape} | Returning: {len(df_returning):,} | Sample: {df.shape}")

    X = df[FEATURE_COLS].copy()
    y = df["reordered"].astype(int).values
    groups = df["user_id"].values

    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))

    X_train, y_train, groups_train = (
        X.iloc[train_idx].copy(),
        y[train_idx],
        groups[train_idx],
    )
    X_test, y_test, groups_test = (
        X.iloc[test_idx].copy(),
        y[test_idx],
        groups[test_idx],
    )
    assert len(set(groups_train).intersection(set(groups_test))) == 0

    gkf = GroupKFold(n_splits=5)

    # 1. Baseline & 3 Candidate Models (5-fold GroupKFold CV)
    candidate_models = {
        "Dummy Baseline (Most Frequent)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression (L2)": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE
        ),
        "Random Forest (Default)": RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "HistGradientBoosting (Default)": HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=6,
            learning_rate=0.08,
            random_state=RANDOM_STATE,
        ),
    }

    cv_results = []
    for name, est in candidate_models.items():
        pipe = build_pipeline(est)
        out = cross_validate(
            pipe,
            X_train,
            y_train,
            groups=groups_train,
            cv=gkf,
            scoring={"roc_auc": "roc_auc", "f1": "f1"},
            n_jobs=-1,
        )
        mean_auc = float(out["test_roc_auc"].mean())
        std_auc = float(out["test_roc_auc"].std())
        mean_f1 = float(out["test_f1"].mean())
        cv_results.append(
            {
                "model": name,
                "cv_roc_auc": round(mean_auc, 4),
                "cv_roc_auc_std": round(std_auc, 4),
                "gain_vs_dummy": round(mean_auc - 0.5, 4),
                "cv_f1": round(mean_f1, 4),
            }
        )
        print(f"CV | {name}: ROC-AUC={mean_auc:.4f} (+/- {std_auc:.4f}), F1={mean_f1:.4f}")

    # 2. Hyperparameter Tuning via 5-fold GroupKFold GridSearchCV
    print("\nRunning GridSearchCV on Random Forest...")
    rf_grid = GridSearchCV(
        estimator=build_pipeline(RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)),
        param_grid={
            "model__n_estimators": [200, 300],
            "model__max_depth": [10, 12, 16],
            "model__min_samples_leaf": [5, 10],
        },
        cv=gkf,
        scoring="roc_auc",
        n_jobs=-1,
        refit=True,
    )
    rf_grid.fit(X_train, y_train, groups=groups_train)
    print(f"Tuned RF CV ROC-AUC: {rf_grid.best_score_:.4f} | Params: {rf_grid.best_params_}")

    print("Running GridSearchCV on HistGradientBoosting...")
    hgb_grid = GridSearchCV(
        estimator=build_pipeline(HistGradientBoostingClassifier(random_state=RANDOM_STATE)),
        param_grid={
            "model__max_iter": [150, 250],
            "model__max_depth": [4, 6, 8],
            "model__learning_rate": [0.05, 0.08],
            "model__min_samples_leaf": [20, 40],
        },
        cv=gkf,
        scoring="roc_auc",
        n_jobs=-1,
        refit=True,
    )
    hgb_grid.fit(X_train, y_train, groups=groups_train)
    print(f"Tuned HGB CV ROC-AUC: {hgb_grid.best_score_:.4f} | Params: {hgb_grid.best_params_}")

    cv_results.append(
        {
            "model": "Random Forest (Tuned)",
            "cv_roc_auc": round(float(rf_grid.best_score_), 4),
            "cv_roc_auc_std": round(
                float(rf_grid.cv_results_["std_test_score"][rf_grid.best_index_]), 4
            ),
            "gain_vs_dummy": round(float(rf_grid.best_score_) - 0.5, 4),
            "cv_f1": None,
        }
    )
    cv_results.append(
        {
            "model": "HistGradientBoosting (Tuned)",
            "cv_roc_auc": round(float(hgb_grid.best_score_), 4),
            "cv_roc_auc_std": round(
                float(hgb_grid.cv_results_["std_test_score"][hgb_grid.best_index_]), 4
            ),
            "gain_vs_dummy": round(float(hgb_grid.best_score_) - 0.5, 4),
            "cv_f1": None,
        }
    )

    if hgb_grid.best_score_ >= rf_grid.best_score_:
        best_name = "HistGradientBoosting (Tuned)"
        best_grid = hgb_grid
    else:
        best_name = "Random Forest (Tuned)"
        best_grid = rf_grid

    final_pipeline = best_grid.best_estimator_

    # Compute CV F1 for the winning tuned model as well
    win_cv = cross_validate(
        final_pipeline,
        X_train,
        y_train,
        groups=groups_train,
        cv=gkf,
        scoring={"roc_auc": "roc_auc", "f1": "f1"},
        n_jobs=-1,
    )
    for row in cv_results:
        if row["model"] == best_name:
            row["cv_f1"] = round(float(win_cv["test_f1"].mean()), 4)

    # 3. Single Evaluation on Untouched Hold-Out Test Set
    dummy_pipe = build_pipeline(DummyClassifier(strategy="most_frequent"))
    dummy_pipe.fit(X_train, y_train)
    dummy_probs = dummy_pipe.predict_proba(X_test)[:, 1]
    dummy_preds = dummy_pipe.predict(X_test)

    test_probs = final_pipeline.predict_proba(X_test)[:, 1]
    test_preds = final_pipeline.predict(X_test)

    test_metrics = {
        "winning_model": best_name,
        "best_params": {k.replace("model__", ""): v for k, v in best_grid.best_params_.items()},
        "test_roc_auc": round(float(roc_auc_score(y_test, test_probs)), 4),
        "test_f1": round(float(f1_score(y_test, test_preds)), 4),
        "test_accuracy": round(float(accuracy_score(y_test, test_preds)), 4),
        "test_precision": round(float(precision_score(y_test, test_preds)), 4),
        "test_recall": round(float(recall_score(y_test, test_preds)), 4),
        "dummy_test_roc_auc": round(float(roc_auc_score(y_test, dummy_probs)), 4),
        "dummy_test_f1": round(float(f1_score(y_test, dummy_preds)), 4),
        "dummy_test_accuracy": round(float(accuracy_score(y_test, dummy_preds)), 4),
    }
    test_metrics["gain_vs_dummy_roc_auc"] = round(
        test_metrics["test_roc_auc"] - test_metrics["dummy_test_roc_auc"], 4
    )
    test_metrics["meets_0_72_criterion"] = test_metrics["test_roc_auc"] >= 0.72
    test_metrics["meets_plus_0_18_criterion"] = test_metrics["gain_vs_dummy_roc_auc"] >= 0.18

    print("\n=== SINGLE HOLD-OUT TEST EVALUATION ===")
    print(json.dumps(test_metrics, indent=2))

    # 4. Permutation Feature Importance on Hold-out Test Set (raw input features)
    perm = permutation_importance(
        final_pipeline,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    feature_importance = []
    for col, mean_imp, std_imp in sorted(
        zip(FEATURE_COLS, perm.importances_mean, perm.importances_std),
        key=lambda t: t[1],
        reverse=True,
    ):
        feature_importance.append(
            {
                "feature": col,
                "roc_auc_drop": round(float(mean_imp), 4),
                "std": round(float(std_imp), 4),
            }
        )

    # 5. Fairness Audit (Equal Opportunity / TPR across Top 5 Departments on Hold-out Test Set)
    audit_df = pd.DataFrame(
        {
            "department": X_test["department"].values,
            "y_true": y_test,
            "y_pred": test_preds,
            "y_prob": test_probs,
        }
    )
    top5_depts = audit_df["department"].value_counts().head(5).index
    fairness_audit = []
    for dept in top5_depts:
        sub = audit_df[audit_df["department"] == dept]
        tpr = float(recall_score(sub["y_true"], sub["y_pred"], zero_division=0))
        fairness_audit.append(
            {
                "department": dept,
                "test_sample_size": int(len(sub)),
                "actual_reorder_rate": round(float(sub["y_true"].mean()), 4),
                "equal_opportunity_tpr": round(tpr, 4),
            }
        )
    tpr_vals = [r["equal_opportunity_tpr"] for r in fairness_audit]
    tpr_gap = round(max(tpr_vals) - min(tpr_vals), 4)

    # 6. Catalog & Department Reference Stats (strictly from training + sample lookup)
    df_train_full = df.iloc[train_idx].copy()
    dept_stats_df = (
        df_train_full.groupby("department")["reordered"]
        .agg(["count", "mean"])
        .reset_index()
        .sort_values("count", ascending=False)
    )
    department_stats = [
        {
            "department": row["department"],
            "train_count": int(row["count"]),
            "reorder_rate": round(float(row["mean"]), 4),
        }
        for _, row in dept_stats_df.iterrows()
    ]

    # Full product lookup table (all 134 categories from the dataset catalog)
    catalog_df = (
        df.groupby(["product_id", "product_name", "department"])
        .size()
        .reset_index(name="sample_count")
    )
    train_prod_stats = (
        df_train_full.groupby("product_id")["reordered"]
        .agg(["count", "mean"])
        .rename(columns={"count": "train_count", "mean": "train_reorder_rate"})
    )
    catalog_df = catalog_df.merge(train_prod_stats, on="product_id", how="left")
    catalog_df["train_count"] = catalog_df["train_count"].fillna(0).astype(int)
    catalog_df["train_reorder_rate"] = (
        catalog_df["train_reorder_rate"]
        .fillna(float(df_train_full["reordered"].mean()))
        .round(4)
    )
    catalog_df = catalog_df.sort_values(
        ["department", "sample_count", "product_name"], ascending=[True, False, True]
    )

    products = [
        {
            "product_id": int(row["product_id"]),
            "product_name": str(row["product_name"]),
            "department": str(row["department"]),
            "sample_count": int(row["sample_count"]),
            "train_reorder_rate": float(row["train_reorder_rate"]),
        }
        for _, row in catalog_df.iterrows()
    ]

    # Save model.joblib
    joblib.dump(final_pipeline, "model.joblib", compress=3)
    print("\nSaved model.joblib")

    # Save model_info.json
    model_info = {
        "project": {
            "course": "ICT336 Machine Learning (Section 130)",
            "group": "Pey Gourn",
            "team": [
                "Myat Htoo Kaung (6708426) — Data Lead",
                "Aung Kabar (6708217) — Modeling Lead",
                "Kaung Myat Min (6709843) — Web Lead",
                "Saw Kaung Thant Kyaw (6702948) — Report & Presentation Lead",
            ],
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"),
            "sklearn_version": sklearn.__version__,
            "random_state": RANDOM_STATE,
        },
        "dataset": {
            "title": "E-Commerce Consumer Behaviour Dataset (derived from 2017 Instacart release)",
            "source_url": "https://www.kaggle.com/datasets/hunter0007/ecommerce-dataset-for-predictive-marketing-2023",
            "raw_rows": int(len(df_raw)),
            "first_order_rows_removed": int((df_raw["order_number"] == 1).sum()),
            "returning_rows": int(len(df_returning)),
            "sampled_users": int(df["user_id"].nunique()),
            "working_rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "train_users": int(len(np.unique(groups_train))),
            "test_rows": int(len(X_test)),
            "test_users": int(len(np.unique(groups_test))),
            "overall_reorder_rate": round(float(df["reordered"].mean()), 4),
            "train_reorder_rate": round(float(y_train.mean()), 4),
            "test_reorder_rate": round(float(y_test.mean()), 4),
        },
        "cv_comparison": sorted(cv_results, key=lambda r: r["cv_roc_auc"], reverse=True),
        "test_evaluation": test_metrics,
        "feature_importance": feature_importance,
        "fairness_audit_test": {
            "metric": "Equal Opportunity (True Positive Rate / Recall)",
            "top_5_departments": fairness_audit,
            "max_tpr_gap": tpr_gap,
        },
        "department_stats": department_stats,
        "products": products,
    }

    with open("model_info.json", "w", encoding="utf-8") as f:
        json.dump(model_info, f, indent=2)
    print("Saved model_info.json")


if __name__ == "__main__":
    main()
