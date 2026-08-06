"""
ml_engine.py
------------
The "brain" of the platform.

1. Trains a RandomForestRegressor that learns how campaign characteristics
   (CTR, CPC, conversion rate, spend, impressions ...) relate to ROAS.
2. Uses that model inside a constrained numerical optimizer (SciPy SLSQP)
   to reallocate a total budget across campaigns so that predicted total
   revenue (and therefore ROAS) is maximized, subject to:
      - total spend == the budget the SME wants to invest
      - no single campaign can be cut below a floor or raised above a
        ceiling relative to its current spend (keeps recommendations
        realistic instead of an all-or-nothing allocation)
   Diminishing returns are modelled: as spend increases on a campaign,
   clicks/conversions grow sub-linearly (an elasticity < 1), which is
   what real auction-based ad platforms look like.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from scipy.optimize import minimize

FEATURES = ["spend", "impressions", "clicks", "ctr", "cpc", "conversion_rate"]

# how far (as a fraction of current spend) any single campaign may move
MIN_SPEND_FACTOR = 0.3   # can be cut to 30% of current spend
MAX_SPEND_FACTOR = 3.0   # can be scaled up to 300% of current spend
ELASTICITY = 0.82         # diminishing-returns exponent for clicks/conversions vs spend


def train_roas_model(df: pd.DataFrame):
    """Train a RandomForest to predict ROAS from campaign features.

    Returns (model, r2_score). If the dataset is very small, falls back
    to a smaller forest and reports an approximate r2 on a train/test
    split when possible, else on the training data itself.
    """
    X = df[FEATURES].values
    y = df["roas"].values

    n = len(df)
    n_estimators = 300 if n >= 20 else 150
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=6 if n < 30 else None,
        min_samples_leaf=1,
        random_state=42,
    )

    if n >= 6:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42
        )
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        r2 = r2_score(y_test, preds) if len(y_test) > 1 else float("nan")
        # refit on full data for best final predictions
        model.fit(X, y)
    else:
        model.fit(X, y)
        r2 = float("nan")

    return model, r2


def _simulate_row_at_spend(row, new_spend):
    """Given a campaign's current metrics, simulate what CTR/CPC/conv-rate
    would look like at a different spend level, applying diminishing
    returns (elasticity < 1) to clicks and conversions.
    """
    scale = new_spend / row["spend"] if row["spend"] > 0 else 1.0
    scale = max(scale, 1e-6)

    new_clicks = row["clicks"] * (scale ** ELASTICITY)
    new_impressions = max(row["impressions"] * (scale ** (ELASTICITY + 0.05)), new_clicks)
    new_conversions = row["conversions"] * (scale ** ELASTICITY)

    new_ctr = new_clicks / new_impressions if new_impressions > 0 else 0
    new_cpc = new_spend / new_clicks if new_clicks > 0 else 0
    new_conv_rate = new_conversions / new_clicks if new_clicks > 0 else 0

    return {
        "spend": new_spend,
        "impressions": new_impressions,
        "clicks": new_clicks,
        "ctr": new_ctr,
        "cpc": new_cpc,
        "conversion_rate": new_conv_rate,
    }


def predict_revenue_for_spend(model, row, new_spend):
    """Predict revenue generated if `row` campaign were given `new_spend`."""
    sim = _simulate_row_at_spend(row, new_spend)
    feat_vector = np.array([[sim[f] for f in FEATURES]])
    predicted_roas = max(model.predict(feat_vector)[0], 0)
    predicted_revenue = predicted_roas * new_spend
    return predicted_revenue, predicted_roas


def optimize_budget(df: pd.DataFrame, model, total_budget: float) -> pd.DataFrame:
    """Reallocate total_budget across campaigns in df to maximize predicted revenue.

    Returns a dataframe with original_spend, recommended_spend, predicted_roas,
    predicted_revenue, spend_change_pct, and a human-readable `action`.
    """
    rows = df.to_dict("records")
    n = len(rows)
    current_spend = np.array([r["spend"] for r in rows])

    lower_bounds = current_spend * MIN_SPEND_FACTOR
    upper_bounds = current_spend * MAX_SPEND_FACTOR

    # If the requested total budget can't fit inside bounds, relax them proportionally
    if total_budget < lower_bounds.sum():
        lower_bounds = lower_bounds * (total_budget / lower_bounds.sum())
    if total_budget > upper_bounds.sum():
        upper_bounds = upper_bounds * (total_budget / upper_bounds.sum())

    def negative_total_revenue(spends):
        total = 0.0
        for row, s in zip(rows, spends):
            rev, _ = predict_revenue_for_spend(model, row, max(s, 1e-6))
            total += rev
        return -total

    x0 = current_spend.copy()
    # normalize starting point into feasible region
    x0 = np.clip(x0, lower_bounds, upper_bounds)
    if x0.sum() > 0:
        x0 = x0 * (total_budget / x0.sum())

    constraints = [{"type": "eq", "fun": lambda s: np.sum(s) - total_budget}]
    bounds = list(zip(lower_bounds, upper_bounds))

    result = minimize(
        negative_total_revenue,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 200, "ftol": 1e-6},
    )

    recommended = result.x if result.success else x0

    # small numerical cleanup so it sums exactly to the budget
    recommended = np.clip(recommended, lower_bounds, upper_bounds)
    diff = total_budget - recommended.sum()
    if abs(diff) > 1e-6:
        recommended = recommended + diff / n  # spread rounding error evenly

    out_rows = []
    for row, orig, rec in zip(rows, current_spend, recommended):
        rev, roas = predict_revenue_for_spend(model, row, rec)
        pct_change = ((rec - orig) / orig * 100) if orig > 0 else 0
        if pct_change > 5:
            action = "Increase Budget"
        elif pct_change < -5:
            action = "Decrease Budget"
        else:
            action = "Maintain Budget"
        out_rows.append({
            "campaign_name": row["campaign_name"],
            "original_spend": round(float(orig), 2),
            "recommended_spend": round(float(rec), 2),
            "spend_change_pct": round(float(pct_change), 1),
            "predicted_roas": round(float(roas), 3),
            "predicted_revenue": round(float(rev), 2),
            "action": action,
        })

    return pd.DataFrame(out_rows)


def run_full_optimization(df: pd.DataFrame, total_budget: float):
    """Convenience wrapper: train model, run optimizer, compute before/after summary."""
    model, r2 = train_roas_model(df)

    # "before" scenario = current spend distribution, but re-scaled to total_budget
    # to keep the comparison apples-to-apples (same total investment)
    current_total = df["spend"].sum()
    scale = total_budget / current_total if current_total > 0 else 1
    before_rows = df.to_dict("records")
    revenue_before = 0.0
    for row in before_rows:
        rev, _ = predict_revenue_for_spend(model, row, row["spend"] * scale)
        revenue_before += rev

    result_df = optimize_budget(df, model, total_budget)
    revenue_after = result_df["predicted_revenue"].sum()

    roas_before = revenue_before / total_budget if total_budget > 0 else 0
    roas_after = revenue_after / total_budget if total_budget > 0 else 0

    summary = {
        "model_r2": r2,
        "total_budget": total_budget,
        "revenue_before": revenue_before,
        "revenue_after": revenue_after,
        "roas_before": roas_before,
        "roas_after": roas_after,
        "revenue_uplift_pct": ((revenue_after - revenue_before) / revenue_before * 100)
        if revenue_before > 0 else 0,
    }
    return result_df, summary, model
