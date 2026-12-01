"""Shared custom scikit-learn transformers for ICT336 Group 130 (Pey Gourn)."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class ProductStatsEncoder(BaseEstimator, TransformerMixin):
    """Fold-safe smoothed target and frequency encoder for product_id."""

    def __init__(self, smoothing=20.0):
        self.smoothing = smoothing

    def fit(self, X, y):
        df_tmp = pd.DataFrame(
            {"product_id": X["product_id"].values, "y": np.asarray(y)}
        )
        self.global_mean_ = float(df_tmp["y"].mean())
        stats = df_tmp.groupby("product_id")["y"].agg(["count", "mean"])
        smoothed = (
            stats["count"] * stats["mean"] + self.smoothing * self.global_mean_
        ) / (stats["count"] + self.smoothing)
        self.rate_map_ = smoothed.to_dict()
        self.freq_map_ = np.log1p(stats["count"]).to_dict()
        return self

    def transform(self, X):
        X_out = X.copy()
        X_out["prod_smoothed_reorder_rate"] = (
            X_out["product_id"].map(self.rate_map_).fillna(self.global_mean_)
        )
        X_out["prod_log_popularity"] = (
            X_out["product_id"].map(self.freq_map_).fillna(0.0)
        )
        return X_out.drop(columns=["product_id"])
