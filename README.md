---
title: E-Grocery Reorder Propensity Predictor
emoji: 🛒
colorFrom: green
colorTo: teal
sdk: docker
app_port: 7860
pinned: false
---

# ICT336 (Section 130) — E-Grocery Item Reorder Propensity Predictor

**Group:** Pey Gourn  
**Team Members:**
1. Myat Htoo Kaung (6708426) — Data Lead
2. Aung Kabar (6708217) — Modeling Lead
3. Kaung Myat Min (6709843) — Web Lead
4. Saw Kaung Thant Kyaw (6702948) — Report & Presentation Lead

## Business Problem
Online grocery CRM and merchandising teams must decide **which items in a returning shopper's history merit a personalized reorder prompt** before checkout, balancing higher repeat conversion against notification fatigue.

## Dataset & Privacy
- **Source:** [E-Commerce Consumer Behaviour Dataset](https://www.kaggle.com/datasets/hunter0007/ecommerce-dataset-for-predictive-marketing-2023) (Kaggle, derived from 2017 Instacart release; open academic/student use).
- **Sample & Leakage Hygiene:** `124,342` first-order rows (`order_number == 1`) were removed to prevent structural target leakage. From the remaining `1,895,159` returning-customer rows, `2,500` whole users (`47,200` rows, `61.67%` positive reorder rate) were sampled (`random_state=42`) and split 80/20 by `user_id` via `GroupShuffleSplit` into `37,970` training rows (`2,000` users) and `9,230` untouched hold-out test rows (`500` users).
- **Stateless Web App:** No direct personal identifiers exist in the dataset, and `app.py` processes inputs strictly in memory without storing, logging, or sharing user inputs.

## Model & Hold-Out Test Performance
All preprocessing (`ProductStatsEncoder`, median imputation, `StandardScaler`, `OneHotEncoder`) is encapsulated in a single `scikit-learn` `Pipeline` (`model.joblib`).

- **Winning Tuned Model:** `HistGradientBoostingClassifier` (`learning_rate=0.05`, `max_depth=4`, `max_iter=150`, `min_samples_leaf=20`)
- **5-Fold GroupKFold CV ROC-AUC:** `0.7478` (vs. Dummy Baseline `0.5000`)
- **Untouched Hold-Out Test ROC-AUC:** `0.7587` (**+0.2587** over Dummy Baseline `0.5000`; surpasses `>= 0.72` and `+0.18` criteria)
- **Hold-Out Test F1 / Accuracy:** `0.7705` F1 (`70.51%` Accuracy) vs. Dummy `0.7458` F1 (`59.47%` Accuracy)

## Files in This Repository
- `app.py` & `templates/index.html` — Stateless Flask web application with interactive predictions, live sensitivity charts, model scorecard, and data/limitations notes.
- `custom_transformers.py` — Shared `ProductStatsEncoder` transformer used during both training and serving.
- `train_model.py` — Reproducible training, 5-fold `GroupKFold` `GridSearchCV` tuning, single hold-out test evaluation, and artifact export.
- `model.joblib` & `model_info.json` — Trained pipeline and verified metrics/catalog generated from the same run.
- `requirements.txt` — Exact pinned Python dependencies from the model run.
- `Procfile` & `Dockerfile` — Ready-to-deploy configs for Render and Hugging Face Spaces.

## Run Locally
```bash
pip install -r requirements.txt
python app.py
# Open http://127.0.0.1:7860
```

## Deploy to Render or Hugging Face Spaces
- **Render (Web Service):** Connect this GitHub repository, set Build Command `pip install -r requirements.txt` and Start Command `gunicorn app:app --bind 0.0.0.0:$PORT`.
- **Hugging Face Spaces:** Create a new Space with **Docker** SDK and push these files (uses `Dockerfile` + `app_port: 7860` from this `README.md`).
