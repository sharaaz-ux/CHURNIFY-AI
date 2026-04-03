"""
prediction.py
-------------
Handles bulk dataset predictions and individual customer scoring.
Also generates AI-powered, attribute-aware churn-reduction recommendations.
"""

import numpy as np
import pandas as pd
from data_preprocessing import preprocess_single_customer


# ── Risk labelling ─────────────────────────────────────────────────────────────

def risk_label(prob: float) -> str:
    """Map churn probability to a human-readable risk tier."""
    if prob >= 0.70:
        return "🔴 High"
    elif prob >= 0.40:
        return "🟡 Medium"
    else:
        return "🟢 Low"


def risk_color(prob: float) -> str:
    """Return a hex colour for the risk level."""
    if prob >= 0.70:
        return "#FF4B4B"
    elif prob >= 0.40:
        return "#FFA500"
    else:
        return "#00C853"


# ── Bulk prediction ────────────────────────────────────────────────────────────

def predict_bulk(
    model,
    scaler,
    X_encoded: pd.DataFrame,
    original_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Generate churn predictions for every row in the dataset.

    Parameters
    ----------
    model       : fitted sklearn/xgb estimator
    scaler      : fitted StandardScaler
    X_encoded   : encoded (but unscaled) feature matrix
    original_df : raw (human-readable) dataframe for display

    Returns
    -------
    DataFrame with original columns + Churn_Probability + Churn_Prediction + Churn_Risk
    """
    X_scaled = scaler.transform(X_encoded)
    probas    = model.predict_proba(X_scaled)[:, 1]
    preds     = (probas >= 0.5).astype(int)

    result = original_df.copy().reset_index(drop=True)
    result["Churn_Probability"] = (probas * 100).round(2)
    result["Churn_Prediction"]  = preds
    result["Churn_Risk"]        = [risk_label(p) for p in probas]
    return result


# ── Individual prediction ──────────────────────────────────────────────────────

def predict_single(
    model,
    scaler,
    encoders: dict,
    feature_cols: list[str],
    customer_dict: dict,
) -> dict:
    """
    Predict churn for a single customer.

    Returns
    -------
    {
        "churn"       : int  (0 or 1),
        "probability" : float (0-100),
        "risk_level"  : str,
        "risk_color"  : str,
    }
    """
    X = preprocess_single_customer(customer_dict, feature_cols, encoders, scaler)
    prob = float(model.predict_proba(X)[0, 1])
    pred = int(prob >= 0.5)

    return {
        "churn":       pred,
        "probability": round(prob * 100, 2),
        "risk_level":  risk_label(prob),
        "risk_color":  risk_color(prob),
    }


# ── Segment / location analysis ────────────────────────────────────────────────

def segment_analysis(result_df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """
    Compute churn statistics grouped by a categorical column.

    Returns a DataFrame with columns:
    Segment | Total Customers | Churned | Churn Rate (%) | Avg Monthly Charges | Risk Level
    """
    if group_col not in result_df.columns:
        return pd.DataFrame()

    prob_col = "Churn_Probability"
    grp = result_df.groupby(group_col)

    rows = []
    for name, g in grp:
        total   = len(g)
        churned = int(g["Churn_Prediction"].sum()) if "Churn_Prediction" in g.columns else 0
        rate    = churned / total * 100 if total else 0
        avg_mc  = g["monthly_charges"].mean() if "monthly_charges" in g.columns else 0
        avg_p   = g[prob_col].mean() / 100 if prob_col in g.columns else rate / 100

        rows.append({
            "Segment":                name,
            "Total Customers":        total,
            "Churned":                churned,
            "Churn Rate (%)":         round(rate, 1),
            "Avg Monthly Charges":    round(avg_mc, 2),
            "Risk Level":             risk_label(avg_p),
        })

    return (
        pd.DataFrame(rows)
        .sort_values("Churn Rate (%)", ascending=False)
        .reset_index(drop=True)
    )


# ── AI-powered recommendations ─────────────────────────────────────────────────

_BASE_TIPS = {
    "contract": {
        "trigger": lambda v: str(v).lower() in ["0", "month-to-month"],
        "recommendations": [
            "📋 **Offer a discounted annual or bi-annual contract** — month-to-month customers are 3× more likely to churn; a 10–15% discount on longer plans has shown strong conversion.",
            "🎁 **Bundle a free add-on** (e.g., device protection or tech support) to sweeten the contract upgrade offer.",
        ],
    },
    "tenure": {
        "trigger": lambda v: float(v) < 12,
        "recommendations": [
            "🤝 **Activate a 90-day onboarding journey**: proactive check-in calls, guided setup, and milestone rewards (e.g., discount after 3 months) dramatically cut early-life churn.",
            "📧 **Send a personalised welcome series** highlighting features most used by similar customers.",
        ],
    },
    "monthly_charges": {
        "trigger": lambda v: float(v) > 70,
        "recommendations": [
            "💰 **Review the customer's plan fit**: high-spend customers who feel they aren't getting value leave quickly — offer a usage audit and right-size their plan.",
            "🏷️ **Introduce a loyalty discount** (5–10%) for customers spending above the median threshold for 6+ months.",
        ],
    },
    "internet_service": {
        "trigger": lambda v: str(v).lower() in ["1", "fiber optic"],
        "recommendations": [
            "📶 **Proactively address service quality**: Fiber-optic customers have high expectations — schedule a service quality check-in and offer SLA guarantees.",
            "🔒 **Upsell security & backup bundles** — Fiber customers are prime candidates; bundle pricing reduces churn probability by ~15%.",
        ],
    },
    "online_security": {
        "trigger": lambda v: str(v).lower() in ["0", "no"],
        "recommendations": [
            "🛡️ **Offer a free 1-month trial of Online Security** — customers who adopt security add-ons show 18% lower churn rates.",
        ],
    },
    "tech_support": {
        "trigger": lambda v: str(v).lower() in ["0", "no"],
        "recommendations": [
            "🛠️ **Introduce a complimentary Tech Support session**: resolving unaddressed technical pain points is one of the fastest ways to restore satisfaction.",
        ],
    },
    "payment_method": {
        "trigger": lambda v: str(v).lower() in ["0", "electronic check"],
        "recommendations": [
            "💳 **Incentivise auto-pay enrollment** (credit card / bank transfer): electronic-check customers churn ~25% more; a $5/month discount for auto-pay dramatically improves retention.",
        ],
    },
    "senior_citizen": {
        "trigger": lambda v: int(float(v)) == 1,
        "recommendations": [
            "👴 **Assign a dedicated Senior Customer Success representative** — personalised, patient support strongly correlates with senior retention.",
            "📞 **Offer a simplified plan with phone-based billing support** to reduce friction.",
        ],
    },
    "partner": {
        "trigger": lambda v: str(v).lower() in ["0", "no"],
        "recommendations": [
            "👥 **Launch a 'Refer a Friend' or Family Plan campaign** — solo customers who bring a partner/family member cut their own churn risk by ~20%.",
        ],
    },
}

_ALWAYS_SHOW = [
    "📊 **Personalised Usage Report** (monthly): customers who understand their value received are 30% less likely to churn.",
    "🌟 **VIP Loyalty Programme**: reward tenure milestones (6m, 1yr, 2yr) with visible perks (priority support, free add-ons, exclusive pricing).",
    "📣 **NPS Survey + Fast-Follow**: proactively survey detractors and close the loop within 48 hours.",
]


def generate_recommendations(
    customer_dict: dict,
    churn_probability: float,
    feature_importance: pd.DataFrame | None = None,
) -> list[str]:
    """
    Generate data-driven, customer-attribute-aware retention recommendations.

    Parameters
    ----------
    customer_dict      : raw attribute dict for the customer
    churn_probability  : 0-100 float
    feature_importance : DataFrame with 'feature' and 'importance' columns

    Returns
    -------
    List of markdown-formatted recommendation strings
    """
    if churn_probability < 40:
        return [
            "✅ This customer has a **low churn risk**. Continue current engagement.",
            "🌟 Consider enrolling them in a loyalty programme to maintain satisfaction.",
        ]

    tips: list[str] = []

    # If feature importance is available, prioritise tips for the most important features
    if feature_importance is not None and not feature_importance.empty:
        top_features = feature_importance["feature"].head(6).tolist()
    else:
        top_features = list(_BASE_TIPS.keys())

    for feature in top_features:
        if feature not in _BASE_TIPS:
            continue
        rule = _BASE_TIPS[feature]
        val  = customer_dict.get(feature, customer_dict.get(feature.replace("_", " "), None))
        if val is None:
            continue
        try:
            if rule["trigger"](val):
                tips.extend(rule["recommendations"])
        except (ValueError, TypeError):
            continue

    # Always append universal best-practices
    tips.extend(_ALWAYS_SHOW)

    # Deduplicate while preserving order
    seen = set()
    unique_tips = []
    for t in tips:
        if t not in seen:
            seen.add(t)
            unique_tips.append(t)

    return unique_tips if unique_tips else _ALWAYS_SHOW


# ── Auto-insight text ──────────────────────────────────────────────────────────

def auto_insights(df: pd.DataFrame, result_df: pd.DataFrame | None = None) -> list[str]:
    """
    Generate plain-English business insights from EDA and/or prediction results.

    Returns a list of insight strings.
    """
    insights = []

    # Normalise churn to numeric regardless of whether raw or encoded df is passed
    df = df.copy()
    if "churn" in df.columns:
        churn_series = df["churn"].astype(str).str.strip().str.lower()
        mapping = {"yes": 1, "no": 0, "1": 1, "0": 0, "true": 1, "false": 0}
        df["churn"] = churn_series.map(mapping).fillna(df["churn"]).infer_objects()
        try:
            df["churn"] = df["churn"].astype(float)
        except (ValueError, TypeError):
            df["churn"] = 0.0

    if "churn" in df.columns:
        churn_rate = df["churn"].mean() * 100
        insights.append(
            f"📉 **Overall churn rate is {churn_rate:.1f}%** — "
            + ("above the industry average of ~20%; immediate intervention is advised." if churn_rate > 20
               else "within the industry benchmark of ~20%; maintain current retention efforts.")
        )

    if "tenure" in df.columns and "churn" in df.columns:
        avg_churned_tenure    = df[df["churn"] == 1]["tenure"].mean()
        avg_retained_tenure   = df[df["churn"] == 0]["tenure"].mean()
        insights.append(
            f"⏱️ **Churned customers** averaged **{avg_churned_tenure:.0f} months** of tenure, "
            f"vs **{avg_retained_tenure:.0f} months** for retained customers — "
            "early-lifecycle intervention is critical."
        )

    if "monthly_charges" in df.columns and "churn" in df.columns:
        avg_charge_churned    = df[df["churn"] == 1]["monthly_charges"].mean()
        avg_charge_retained   = df[df["churn"] == 0]["monthly_charges"].mean()
        insights.append(
            f"💵 **Churned customers paid ${avg_charge_churned:.2f}/month on average** "
            f"vs ${avg_charge_retained:.2f} for retained — "
            + ("high-spend customers feel undervalued; consider tiered loyalty rewards." if avg_charge_churned > avg_charge_retained
               else "lower-spend customers churn more; review entry-level plan value.")
        )

    if "contract" in df.columns and "churn" in df.columns:
        mtm_churn = df[df["contract"].astype(str).str.lower().str.contains("month", na=False)]["churn"].mean() * 100
        insights.append(
            f"📋 **Month-to-month contract customers churn at {mtm_churn:.1f}%** — "
            "strongly consider incentivising annual/bi-annual contract upgrades."
        )

    if "internet_service" in df.columns and "churn" in df.columns:
        fiber_churn = df[df["internet_service"].astype(str).str.lower().str.contains("fiber", na=False)]["churn"].mean() * 100
        insights.append(
            f"📶 **Fiber optic customers churn at {fiber_churn:.1f}%** — "
            "despite premium pricing, service quality expectations are not always met."
        )

    if result_df is not None and "Churn_Risk" in result_df.columns:
        high_risk_count = (result_df["Churn_Risk"] == "🔴 High").sum()
        insights.append(
            f"🚨 **{high_risk_count} customers are at HIGH churn risk** right now — "
            "prioritise outreach to this segment immediately."
        )

    return insights
