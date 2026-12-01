"""Export the trained scikit-learn Pipeline (model.joblib) + model_info.json
into a compact JSON bundle (assets/model_web.json) for 100% client-side
inference on GitHub Pages, and verify exact numerical parity with model.joblib.
"""

import json
import math
import os

import joblib
import numpy as np
import pandas as pd

from custom_transformers import ProductStatsEncoder  # noqa: F401

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.joblib")
INFO_PATH = os.path.join(BASE_DIR, "model_info.json")
OUT_DIR = os.path.join(BASE_DIR, "assets")
os.makedirs(OUT_DIR, exist_ok=True)


def export():
    pipe = joblib.load(MODEL_PATH)
    with open(INFO_PATH, "r", encoding="utf-8") as f:
        info = json.load(f)

    enc = pipe.named_steps["product_encoder"]
    pre = pipe.named_steps["preprocessor"]
    scaler = pre.named_transformers_["num"].named_steps["scaler"]
    ohe = pre.named_transformers_["cat"]
    hgb = pipe.named_steps["model"]

    trees = []
    for pred_list in hgb._predictors:
        tp = pred_list[0]
        nodes = []
        for n in tp.nodes:
            nodes.append(
                [
                    1 if bool(n["is_leaf"]) else 0,
                    int(n["feature_idx"]),
                    round(float(n["num_threshold"]), 8),
                    int(n["left"]),
                    int(n["right"]),
                    round(float(n["value"]), 8),
                ]
            )
        trees.append(nodes)

    web_bundle = {
        "model_info": info,
        "encoder": {
            "global_mean": round(float(enc.global_mean_), 8),
            "rate_map": {str(k): round(float(v), 8) for k, v in enc.rate_map_.items()},
            "freq_map": {str(k): round(float(v), 8) for k, v in enc.freq_map_.items()},
        },
        "scaler": {
            "mean": [round(float(x), 8) for x in scaler.mean_],
            "scale": [round(float(x), 8) for x in scaler.scale_],
        },
        "departments": [str(c) for c in ohe.categories_[0]],
        "hgb": {
            "baseline": round(float(hgb._baseline_prediction[0][0]), 8),
            "trees": trees,
        },
    }

    out_path = os.path.join(OUT_DIR, "model_web.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(web_bundle, f, separators=(",", ":"))

    print(f"Exported {out_path} ({os.path.getsize(out_path):,} bytes)")

    # Verify numerical parity against model.joblib
    test_cases = [
        {"order_number": 18, "order_dow": 1, "order_hour_of_day": 9, "days_since_prior_order": 7.0, "add_to_cart_order": 2, "product_id": 84, "department": "dairy eggs"},
        {"order_number": 4, "order_dow": 6, "order_hour_of_day": 20, "days_since_prior_order": 21.0, "add_to_cart_order": 12, "product_id": 37, "department": "frozen"},
        {"order_number": 2, "order_dow": 3, "order_hour_of_day": 15, "days_since_prior_order": 14.0, "add_to_cart_order": 15, "product_id": 17, "department": "pantry"},
        {"order_number": 10, "order_dow": 2, "order_hour_of_day": 12, "days_since_prior_order": 10.0, "add_to_cart_order": 3, "product_id": 9999, "department": "electronics"},
    ]

    def js_sim_predict(row):
        pid = str(row["product_id"])
        rate = web_bundle["encoder"]["rate_map"].get(pid, web_bundle["encoder"]["global_mean"])
        freq = web_bundle["encoder"]["freq_map"].get(pid, 0.0)
        raw_num = [
            float(row["order_number"]),
            float(row["order_dow"]),
            float(row["order_hour_of_day"]),
            float(row["days_since_prior_order"]),
            float(row["add_to_cart_order"]),
            rate,
            freq,
        ]
        scaled = [
            (v - m) / s
            for v, m, s in zip(raw_num, web_bundle["scaler"]["mean"], web_bundle["scaler"]["scale"])
        ]
        ohe_vec = [1.0 if d == row["department"] else 0.0 for d in web_bundle["departments"]]
        feats = scaled + ohe_vec

        score = web_bundle["hgb"]["baseline"]
        for tree in web_bundle["hgb"]["trees"]:
            idx = 0
            while True:
                is_leaf, f_idx, thresh, left, right, val = tree[idx]
                if is_leaf:
                    score += val
                    break
                idx = left if feats[f_idx] <= thresh else right
        return 1.0 / (1.0 + math.exp(-score))

    df_test = pd.DataFrame(test_cases)
    sk_probs = pipe.predict_proba(df_test)[:, 1]
    max_diff = 0.0
    for row, sk_p in zip(test_cases, sk_probs):
        js_p = js_sim_predict(row)
        diff = abs(float(sk_p) - js_p)
        max_diff = max(max_diff, diff)
        print(f"pid={row['product_id']} | sklearn={sk_p:.6f} | web_json={js_p:.6f} | diff={diff:.2e}")
    assert max_diff < 1e-5, f"Parity check failed: max_diff={max_diff}"
    print(f"Parity verified! Max diff = {max_diff:.2e}")


if __name__ == "__main__":
    export()
