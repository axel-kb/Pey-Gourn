"""Stateless E-Commerce Item Reorder Prediction Web App (ICT336 Group 130 - Pey Gourn).

Compatible with local execution (`python app.py`), Render (`gunicorn app:app`),
and Hugging Face Spaces (`sdk: docker`). Processes inputs strictly in memory
without storing, logging, or persisting user data.
"""

import json
import math
import os

from flask import Flask, jsonify, render_template, request
import joblib
import pandas as pd

# Ensure custom transformer class is importable when unpickling model.joblib
from custom_transformers import ProductStatsEncoder  # noqa: F401

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.joblib")
INFO_PATH = os.path.join(BASE_DIR, "model_info.json")

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False

model = joblib.load(MODEL_PATH)
with open(INFO_PATH, "r", encoding="utf-8") as f:
    MODEL_INFO = json.load(f)

PRODUCTS_BY_ID = {p["product_id"]: p for p in MODEL_INFO["products"]}
DEPT_STATS_MAP = {
    d["department"]: d["reorder_rate"] for d in MODEL_INFO["department_stats"]
}
VALID_DEPARTMENTS = sorted(DEPT_STATS_MAP.keys())
OVERALL_REORDER_RATE = MODEL_INFO["dataset"]["overall_reorder_rate"]

FEATURE_COLS = [
    "order_number",
    "order_dow",
    "order_hour_of_day",
    "days_since_prior_order",
    "add_to_cart_order",
    "product_id",
    "department",
]


def _parse_int(value, name, min_val, max_val):
    if value is None or (isinstance(value, str) and value.strip() == ""):
        raise ValueError(f"{name} is required.")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a valid number.") from exc
    if not math.isfinite(num):
        raise ValueError(f"{name} must be a finite number.")
    if num != int(num):
        raise ValueError(f"{name} must be a whole number.")
    ival = int(num)
    if ival < min_val or ival > max_val:
        raise ValueError(f"{name} must be between {min_val} and {max_val}.")
    return ival


def _parse_float(value, name, min_val, max_val):
    if value is None or (isinstance(value, str) and value.strip() == ""):
        raise ValueError(f"{name} is required.")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a valid number.") from exc
    if not math.isfinite(num):
        raise ValueError(f"{name} must be a finite number.")
    if num < min_val or num > max_val:
        raise ValueError(f"{name} must be between {min_val} and {max_val}.")
    return round(num, 1)


def _validate_and_build_row(payload):
    if not isinstance(payload, dict):
        raise ValueError("Invalid JSON request payload.")

    order_number = _parse_int(
        payload.get("order_number"),
        "Customer Order Number (order_number)",
        2,
        100,
    )
    order_dow = _parse_int(
        payload.get("order_dow"), "Order Day of Week (order_dow)", 0, 6
    )
    order_hour_of_day = _parse_int(
        payload.get("order_hour_of_day"),
        "Order Hour of Day (order_hour_of_day)",
        0,
        23,
    )
    days_since_prior_order = _parse_float(
        payload.get("days_since_prior_order"),
        "Days Since Prior Order",
        0.0,
        30.0,
    )
    add_to_cart_order = _parse_int(
        payload.get("add_to_cart_order"),
        "Position Added to Cart (add_to_cart_order)",
        1,
        100,
    )
    product_id = _parse_int(
        payload.get("product_id"), "Product Category ID (product_id)", 1, 999999
    )

    department_raw = str(payload.get("department") or "").strip().lower()
    if not department_raw:
        if product_id in PRODUCTS_BY_ID:
            department_raw = PRODUCTS_BY_ID[product_id]["department"]
        else:
            raise ValueError("Department is required.")

    warnings = []
    if product_id not in PRODUCTS_BY_ID:
        warnings.append(
            f"Product ID {product_id} was not in the 134-category training catalog; "
            "ProductStatsEncoder safely fell back to the global smoothed prior."
        )
    elif PRODUCTS_BY_ID[product_id]["department"] != department_raw:
        warnings.append(
            f"Note: '{PRODUCTS_BY_ID[product_id]['product_name']}' belongs to "
            f"'{PRODUCTS_BY_ID[product_id]['department']}', while '{department_raw}' was evaluated."
        )

    if department_raw not in DEPT_STATS_MAP:
        warnings.append(
            f"Department '{department_raw}' is unseen in training data; "
            "OneHotEncoder handled it as an unknown category."
        )

    row = {
        "order_number": order_number,
        "order_dow": order_dow,
        "order_hour_of_day": order_hour_of_day,
        "days_since_prior_order": days_since_prior_order,
        "add_to_cart_order": add_to_cart_order,
        "product_id": product_id,
        "department": department_raw,
    }
    return row, warnings


def _decision_recommendation(prob):
    if prob >= 0.65:
        return {
            "tier": "high",
            "label": "High Reorder Likelihood",
            "action": "Show 1-Click Express Reorder Banner & Auto-Replenishment Reminder",
            "detail": (
                "Strong repeat-purchase signal. Feature this item at the top of the "
                "customer's 'Buy It Again' carousel or send a pre-checkout replenishment reminder."
            ),
        }
    if prob >= 0.50:
        return {
            "tier": "moderate",
            "label": "Likely Reorder (Moderate Confidence)",
            "action": "Include in Personalized Weekly Basket Nudge",
            "detail": (
                "Above the 50% decision threshold. Pair with a complementary staple or "
                "subtle cart reminder rather than a steep discount."
            ),
        }
    return {
        "tier": "low",
        "label": "Low Reorder Likelihood",
        "action": "Skip Reorder Reminder — Avoid Notification Fatigue",
        "detail": (
            "Below the 50% threshold. Treat as a one-off or exploratory item and "
            "allocate CRM impressions to higher-propensity staples."
        ),
    }


@app.route("/")
def index():
    return render_template(
        "index.html",
        model_info=MODEL_INFO,
        departments=VALID_DEPARTMENTS,
    )


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model": MODEL_INFO["test_evaluation"]["winning_model"]})


@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        payload = request.get_json(silent=True)
        row, warnings = _validate_and_build_row(payload)
    except ValueError as err:
        resp = jsonify({"ok": False, "error": str(err)})
        resp.headers["Cache-Control"] = "no-store"
        return resp, 400

    # 1. Primary prediction from the real trained scikit-learn Pipeline
    df_input = pd.DataFrame([row], columns=FEATURE_COLS)
    prob = float(model.predict_proba(df_input)[0, 1])
    pred = int(prob >= 0.50)

    # 2. What-if sensitivity curves using the real model (never persisted)
    days_points = [0, 3, 7, 10, 14, 21, 28, 30]
    days_df = pd.DataFrame(
        [{**row, "days_since_prior_order": float(d)} for d in days_points],
        columns=FEATURE_COLS,
    )
    days_probs = model.predict_proba(days_df)[:, 1]
    days_curve = [
        {"days": d, "probability": round(float(p), 4)}
        for d, p in zip(days_points, days_probs)
    ]

    order_points = [2, 5, 10, 15, 25, 40, 60]
    order_df = pd.DataFrame(
        [{**row, "order_number": int(o)} for o in order_points],
        columns=FEATURE_COLS,
    )
    order_probs = model.predict_proba(order_df)[:, 1]
    order_curve = [
        {"order_number": o, "probability": round(float(p), 4)}
        for o, p in zip(order_points, order_probs)
    ]

    product_meta = PRODUCTS_BY_ID.get(row["product_id"])
    dept_rate = DEPT_STATS_MAP.get(row["department"], OVERALL_REORDER_RATE)
    prod_rate = (
        product_meta["train_reorder_rate"]
        if product_meta
        else MODEL_INFO["dataset"]["train_reorder_rate"]
    )

    resp = jsonify(
        {
            "ok": True,
            "probability": round(prob, 4),
            "prediction": pred,
            "recommendation": _decision_recommendation(prob),
            "context": {
                "product_name": (
                    product_meta["product_name"]
                    if product_meta
                    else f"Unseen Product #{row['product_id']}"
                ),
                "department": row["department"],
                "department_reorder_rate": dept_rate,
                "product_train_reorder_rate": prod_rate,
                "overall_reorder_rate": OVERALL_REORDER_RATE,
            },
            "days_curve": days_curve,
            "order_curve": order_curve,
            "warnings": warnings,
        }
    )
    resp.headers["Cache-Control"] = "no-store"
    return resp


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    app.run(host="0.0.0.0", port=port, debug=False)
