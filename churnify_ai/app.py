"""
app.py
------
Churnify AI – Customer Churn Prediction System
Main Streamlit application entry-point.

Run with:  streamlit run app.py
"""

import os
import io
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns

# ── local modules ──────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from data_preprocessing import (
    validate_schema, preprocess_pipeline,
    COLUMN_DESCRIPTIONS, CATEGORICAL_COLUMNS,
)
from model_training import train_and_evaluate, build_comparison_table, load_model
from prediction import (
    predict_bulk, predict_single, segment_analysis,
    generate_recommendations, auto_insights, risk_label, risk_color,
)

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Churnify AI",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS theme ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

  html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }

  /* ── Sidebar ── */
  section[data-testid="stSidebar"] {
    background: linear-gradient(160deg, #0f0c29, #302b63, #24243e);
    border-right: 1px solid rgba(255,255,255,0.08);
  }
  section[data-testid="stSidebar"] * { color: #e8e8f0 !important; }
  section[data-testid="stSidebar"] .stRadio > label { font-weight: 600; font-size: 0.85rem; letter-spacing: 0.05em; text-transform: uppercase; }

  /* ── Main area ── */
  .main .block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1200px; }

  /* ── Cards ── */
  .metric-card {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    border: 1px solid rgba(99,102,241,0.3);
    border-radius: 16px;
    padding: 1.2rem 1.5rem;
    text-align: center;
    box-shadow: 0 4px 20px rgba(0,0,0,0.3);
  }
  .metric-card .label { font-size: 0.78rem; color: #9ca3af; letter-spacing: 0.08em; text-transform: uppercase; margin-bottom: 0.3rem; }
  .metric-card .value { font-size: 1.8rem; font-weight: 700; color: #a78bfa; }
  .metric-card .delta { font-size: 0.82rem; color: #6ee7b7; margin-top: 0.2rem; }

  /* ── Risk badges ── */
  .risk-high   { background: #7f1d1d; color: #fca5a5; padding: 3px 10px; border-radius: 20px; font-weight: 600; font-size: 0.82rem; }
  .risk-medium { background: #78350f; color: #fcd34d; padding: 3px 10px; border-radius: 20px; font-weight: 600; font-size: 0.82rem; }
  .risk-low    { background: #064e3b; color: #6ee7b7; padding: 3px 10px; border-radius: 20px; font-weight: 600; font-size: 0.82rem; }

  /* ── Section headers ── */
  .section-header {
    font-size: 1.5rem; font-weight: 700; color: #c4b5fd;
    border-left: 4px solid #7c3aed; padding-left: 0.8rem;
    margin-bottom: 1rem;
  }

  /* ── Info boxes ── */
  .insight-box {
    background: rgba(99,102,241,0.08);
    border: 1px solid rgba(99,102,241,0.25);
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.6rem;
    font-size: 0.92rem;
    line-height: 1.6;
  }

  /* ── Logo / Title ── */
  .logo-text {
    font-size: 2.2rem; font-weight: 800;
    background: linear-gradient(90deg, #a78bfa, #60a5fa, #34d399);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    line-height: 1.1;
  }
  .logo-sub { font-size: 0.9rem; color: #9ca3af; margin-top: 0.25rem; }

  /* ── Streamlit overrides ── */
  .stTabs [data-baseweb="tab"] { font-weight: 600; }
  .stButton > button {
    background: linear-gradient(135deg, #7c3aed, #4f46e5);
    color: white; border: none; border-radius: 10px;
    font-weight: 600; padding: 0.5rem 1.2rem;
    transition: transform 0.1s;
  }
  .stButton > button:hover { transform: translateY(-1px); }
  div[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }
  .stAlert { border-radius: 10px; }
</style>
""", unsafe_allow_html=True)


# ── Session state ──────────────────────────────────────────────────────────────
for key in ["df_raw", "df_encoded", "X", "y", "feature_cols", "encoders",
            "train_results", "result_df", "best_model", "scaler"]:
    if key not in st.session_state:
        st.session_state[key] = None


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="logo-text">🔮 Churnify AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="logo-sub">Customer Churn Prediction System</div>', unsafe_allow_html=True)
    st.markdown("---")

    page = st.radio(
        "Navigation",
        ["📁 Upload Data", "📊 EDA & Insights", "🤖 Model Performance",
         "🔮 Predictions", "💡 Insights & Solutions"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption("Built with ❤️ using scikit-learn, XGBoost & Streamlit")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 – Upload Data
# ═══════════════════════════════════════════════════════════════════════════════
if page == "📁 Upload Data":
    st.markdown('<div class="section-header">Upload Your Customer Data</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([3, 1])
    with col1:
        uploaded = st.file_uploader(
            "Drop a CSV file here (or use the sample dataset below)",
            type=["csv"],
            help="Required columns: tenure, monthly_charges, total_charges, churn",
        )
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🗂️ Use Sample Data", use_container_width=True):
            sample_path = os.path.join(os.path.dirname(__file__), "sample_data.csv")
            df = pd.read_csv(sample_path)
            st.session_state.df_raw = df
            st.success("✅ Sample dataset loaded!")

    if uploaded is not None:
        df = pd.read_csv(uploaded)
        valid, missing = validate_schema(df)
        if not valid:
            st.error(f"❌ Missing required columns: {missing}. Please check your file.")
        else:
            st.session_state.df_raw = df
            st.success(f"✅ File uploaded successfully — {len(df):,} rows × {len(df.columns)} columns")

    if st.session_state.df_raw is not None:
        df = st.session_state.df_raw

        # ── Data preview ──
        st.markdown("### 👀 Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)

        col_a, col_b, col_c, col_d = st.columns(4)
        col_a.metric("Total Customers", f"{len(df):,}")
        col_b.metric("Features", len(df.columns) - 1)
        churn_col = [c for c in df.columns if c.lower() == "churn"]
        if churn_col:
            churn_rate = df[churn_col[0]].astype(str).str.lower().map({"yes": 1, "no": 0, "1": 1, "0": 0}).mean()
            col_c.metric("Churn Rate", f"{churn_rate*100:.1f}%")
        col_d.metric("Missing Values", int(df.isnull().sum().sum()))

        # ── Column descriptions ──
        with st.expander("📖 Column Descriptions"):
            rows = [(col, COLUMN_DESCRIPTIONS.get(col.lower(), "—")) for col in df.columns]
            st.table(pd.DataFrame(rows, columns=["Column", "Description"]))

        # ── Missing-value summary ──
        with st.expander("🔍 Missing Value Summary"):
            mv = df.isnull().sum()
            mv = mv[mv > 0]
            if mv.empty:
                st.success("No missing values found!")
            else:
                st.dataframe(mv.rename("Missing Count").reset_index().rename(columns={"index": "Column"}))

        # ── Preprocess ──
        st.markdown("---")
        if st.button("⚙️  Run Preprocessing & Train Models", use_container_width=True):
            with st.spinner("Preprocessing data and training models — this may take 30–60 seconds…"):
                X, y, feature_cols, encoders, df_encoded = preprocess_pipeline(df)
                st.session_state.X            = X
                st.session_state.y            = y
                st.session_state.feature_cols = feature_cols
                st.session_state.encoders     = encoders
                st.session_state.df_encoded   = df_encoded

                train_results = train_and_evaluate(X, y)
                st.session_state.train_results = train_results
                st.session_state.best_model    = train_results["best_model"]
                st.session_state.scaler        = train_results["scaler"]

                result_df = predict_bulk(
                    train_results["best_model"],
                    train_results["scaler"],
                    X,
                    df,
                )
                st.session_state.result_df = result_df

            st.success(f"✅ Models trained! Best model: **{train_results['best_model_name']}** "
                       f"(ROC-AUC: {train_results['results'][train_results['best_model_name']]['roc_auc']:.3f})")
            st.balloons()
    else:
        st.info("👆 Upload a CSV file or click **Use Sample Data** to get started.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 – EDA & Insights
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📊 EDA & Insights":
    if st.session_state.df_raw is None:
        st.warning("⚠️ Please upload data first.")
        st.stop()

    df  = st.session_state.df_raw.copy()
    # normalise churn for analysis
    if "churn" in df.columns:
        df["churn"] = df["churn"].astype(str).str.lower().map({"yes": 1, "no": 0, "1": 1, "0": 0})

    st.markdown('<div class="section-header">Exploratory Data Analysis</div>', unsafe_allow_html=True)

    # ── Churn distribution ──
    tab1, tab2, tab3, tab4 = st.tabs(["Churn Distribution", "Feature Distributions", "Correlation Heatmap", "Auto Insights"])

    with tab1:
        col1, col2 = st.columns(2)

        with col1:
            if "churn" in df.columns:
                counts = df["churn"].value_counts().rename({0: "Retained", 1: "Churned"})
                fig = px.pie(
                    values=counts.values, names=counts.index,
                    color=counts.index,
                    color_discrete_map={"Retained": "#34d399", "Churned": "#f87171"},
                    hole=0.5,
                    title="Overall Churn Distribution",
                )
                fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                  font_color="#e8e8f0", legend_font_color="#e8e8f0")
                st.plotly_chart(fig, use_container_width=True)

        with col2:
            # Churn by contract type if available
            contract_col = next((c for c in df.columns if "contract" in c.lower()), None)
            if contract_col:
                ct = df.groupby(contract_col)["churn"].mean().reset_index()
                ct.columns = ["Contract", "Churn Rate"]
                ct["Churn Rate"] = (ct["Churn Rate"] * 100).round(1)
                fig2 = px.bar(ct, x="Contract", y="Churn Rate",
                              color="Churn Rate",
                              color_continuous_scale="RdYlGn_r",
                              title="Churn Rate by Contract Type",
                              text="Churn Rate")
                fig2.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                   font_color="#e8e8f0", coloraxis_showscale=False)
                st.plotly_chart(fig2, use_container_width=True)

        # Churn by tenure buckets
        if "tenure" in df.columns and "churn" in df.columns:
            df["Tenure Bucket"] = pd.cut(df["tenure"], bins=[0,6,12,24,48,100],
                                          labels=["0-6m","6-12m","12-24m","24-48m","48m+"])
            tb = df.groupby("Tenure Bucket")["churn"].mean().reset_index()
            tb["Churn Rate"] = (tb["churn"] * 100).round(1)
            fig3 = px.bar(tb, x="Tenure Bucket", y="Churn Rate",
                          color="Churn Rate", color_continuous_scale="RdYlGn_r",
                          title="Churn Rate by Tenure Bucket", text="Churn Rate")
            fig3.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig3.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                               font_color="#e8e8f0", coloraxis_showscale=False)
            st.plotly_chart(fig3, use_container_width=True)

    with tab2:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        col_pick = st.selectbox("Select a numeric feature to explore", numeric_cols)
        if col_pick and "churn" in df.columns:
            fig4 = px.histogram(df, x=col_pick, color=df["churn"].map({0:"Retained", 1:"Churned"}),
                                barmode="overlay", nbins=40,
                                color_discrete_map={"Retained":"#34d399","Churned":"#f87171"},
                                title=f"Distribution of {col_pick} by Churn Status",
                                opacity=0.75)
            fig4.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                               font_color="#e8e8f0", legend_title="Status")
            st.plotly_chart(fig4, use_container_width=True)

        # Boxplot
        if col_pick and "churn" in df.columns:
            fig5 = px.box(df, x=df["churn"].map({0:"Retained", 1:"Churned"}), y=col_pick,
                          color=df["churn"].map({0:"Retained", 1:"Churned"}),
                          color_discrete_map={"Retained":"#34d399","Churned":"#f87171"},
                          title=f"{col_pick} — Retained vs Churned")
            fig5.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                               font_color="#e8e8f0", showlegend=False, xaxis_title="")
            st.plotly_chart(fig5, use_container_width=True)

    with tab3:
        if st.session_state.df_encoded is not None:
            enc = st.session_state.df_encoded.drop(columns=["customer_id"], errors="ignore")
            numeric_enc = enc.select_dtypes(include=[np.number])
            corr = numeric_enc.corr()
            fig_c, ax_c = plt.subplots(figsize=(14, 10))
            fig_c.patch.set_facecolor("#0f0c29")
            ax_c.set_facecolor("#0f0c29")
            mask = np.triu(np.ones_like(corr, dtype=bool))
            sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                        linewidths=0.5, ax=ax_c, annot_kws={"size": 7},
                        cbar_kws={"shrink": 0.7})
            ax_c.tick_params(colors="#e8e8f0", labelsize=8)
            plt.title("Feature Correlation Heatmap", color="#c4b5fd", fontsize=14, pad=15)
            st.pyplot(fig_c)
        else:
            st.info("Run preprocessing first to see the correlation heatmap.")

    with tab4:
        result_df = st.session_state.result_df
        insights  = auto_insights(df, result_df)
        for ins in insights:
            st.markdown(f'<div class="insight-box">{ins}</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 – Model Performance
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Model Performance":
    if st.session_state.train_results is None:
        st.warning("⚠️ Please upload data and run training first.")
        st.stop()

    tr   = st.session_state.train_results
    best = tr["best_model_name"]
    results = tr["results"]

    st.markdown('<div class="section-header">Model Performance</div>', unsafe_allow_html=True)
    st.success(f"🏆 Best Model: **{best}**")

    # ── Metrics table ──
    comp_df = build_comparison_table(results)
    st.markdown("### 📊 Model Comparison")
    st.dataframe(
        comp_df.style.highlight_max(axis=0, color="#3b1f6e")
                     .format("{:.4f}"),
        use_container_width=True,
    )

    # ── ROC curves ──
    st.markdown("### 📈 ROC Curves")
    fig_roc = go.Figure()
    colors = {"Logistic Regression": "#60a5fa", "Random Forest": "#34d399", "XGBoost": "#f472b6"}
    for name, r in results.items():
        fig_roc.add_trace(go.Scatter(
            x=r["fpr"], y=r["tpr"],
            name=f"{name} (AUC={r['roc_auc']:.3f})",
            mode="lines", line=dict(color=colors.get(name, "#fff"), width=2.5),
        ))
    fig_roc.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines",
                                  line=dict(dash="dash", color="gray"), name="Random Classifier"))
    fig_roc.update_layout(
        xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,12,41,0.9)",
        font_color="#e8e8f0", legend_font_color="#e8e8f0",
        xaxis=dict(gridcolor="#2d2d4e"), yaxis=dict(gridcolor="#2d2d4e"),
    )
    st.plotly_chart(fig_roc, use_container_width=True)

    # ── Confusion matrix for best model ──
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"### 🔲 Confusion Matrix — {best}")
        cm = results[best]["confusion_matrix"]
        fig_cm = px.imshow(cm, text_auto=True, aspect="auto",
                           labels=dict(x="Predicted", y="Actual"),
                           x=["Retained", "Churned"], y=["Retained", "Churned"],
                           color_continuous_scale="Purples")
        fig_cm.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e8e8f0",
                             coloraxis_showscale=False)
        st.plotly_chart(fig_cm, use_container_width=True)

    with col2:
        st.markdown("### 🎯 Feature Importance")
        fi = tr["feature_importance"]
        if not fi.empty:
            fig_fi = px.bar(fi.head(12), x="importance", y="feature", orientation="h",
                            color="importance", color_continuous_scale="Purples",
                            title=f"Top Features — {best}")
            fig_fi.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,12,41,0.9)",
                                 font_color="#e8e8f0", coloraxis_showscale=False,
                                 yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig_fi, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4 – Predictions
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Predictions":
    if st.session_state.train_results is None:
        st.warning("⚠️ Please upload data and run training first.")
        st.stop()

    st.markdown('<div class="section-header">Churn Predictions</div>', unsafe_allow_html=True)

    pred_tab1, pred_tab2, pred_tab3 = st.tabs(
        ["📋 Bulk Predictions", "👤 Individual Analysis", "🗺️ Segment Analysis"]
    )

    # ── Bulk ──
    with pred_tab1:
        result_df = st.session_state.result_df
        if result_df is None:
            st.warning("Run preprocessing first.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            total     = len(result_df)
            high_risk = (result_df["Churn_Risk"] == "🔴 High").sum()
            med_risk  = (result_df["Churn_Risk"] == "🟡 Medium").sum()
            low_risk  = (result_df["Churn_Risk"] == "🟢 Low").sum()

            c1.markdown(f'<div class="metric-card"><div class="label">Total Customers</div><div class="value">{total:,}</div></div>', unsafe_allow_html=True)
            c2.markdown(f'<div class="metric-card"><div class="label">High Risk 🔴</div><div class="value" style="color:#f87171">{high_risk:,}</div></div>', unsafe_allow_html=True)
            c3.markdown(f'<div class="metric-card"><div class="label">Medium Risk 🟡</div><div class="value" style="color:#fcd34d">{med_risk:,}</div></div>', unsafe_allow_html=True)
            c4.markdown(f'<div class="metric-card"><div class="label">Low Risk 🟢</div><div class="value" style="color:#34d399">{low_risk:,}</div></div>', unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # Filter
            risk_filter = st.multiselect("Filter by Risk Level", ["🔴 High", "🟡 Medium", "🟢 Low"],
                                          default=["🔴 High", "🟡 Medium", "🟢 Low"])
            display_df = result_df[result_df["Churn_Risk"].isin(risk_filter)]
            st.dataframe(display_df.sort_values("Churn_Probability", ascending=False),
                         use_container_width=True, height=400)

            # Download
            csv_buf = io.StringIO()
            result_df.to_csv(csv_buf, index=False)
            st.download_button(
                "⬇️ Download Prediction Results (CSV)",
                data=csv_buf.getvalue().encode(),
                file_name="churnify_predictions.csv",
                mime="text/csv",
            )

    # ── Individual ──
    with pred_tab2:
        st.markdown("#### Enter Customer Details")
        df_raw = st.session_state.df_raw

        # Option A: select from dataset
        if df_raw is not None and "customer_id" in df_raw.columns:
            cid = st.selectbox("Select existing customer ID (or fill manually below)",
                               ["— fill manually —"] + list(df_raw["customer_id"].astype(str)))
        else:
            cid = "— fill manually —"

        pre = {}
        if cid != "— fill manually —" and df_raw is not None:
            row = df_raw[df_raw["customer_id"].astype(str) == cid].iloc[0].to_dict()
        else:
            row = {}

        col1, col2, col3 = st.columns(3)
        with col1:
            tenure           = st.slider("Tenure (months)", 0, 72, int(row.get("tenure", 12)))
            monthly_charges  = st.number_input("Monthly Charges ($)", 0.0, 200.0, float(row.get("monthly_charges", 65.0)), 0.5)
            total_charges    = st.number_input("Total Charges ($)", 0.0, 10000.0, float(row.get("total_charges", monthly_charges * tenure or 780.0)), 1.0)
            senior_citizen   = st.selectbox("Senior Citizen", [0, 1], index=int(row.get("senior_citizen", 0)))
        with col2:
            gender           = st.selectbox("Gender", ["Male", "Female"], index=0 if row.get("gender","Male")=="Male" else 1)
            partner          = st.selectbox("Partner", ["Yes", "No"], index=0 if row.get("partner","No")=="Yes" else 1)
            dependents       = st.selectbox("Dependents", ["Yes", "No"], index=0 if row.get("dependents","No")=="Yes" else 1)
            contract         = st.selectbox("Contract", ["Month-to-month","One year","Two year"],
                                             index=["Month-to-month","One year","Two year"].index(row.get("contract","Month-to-month")) if row.get("contract","Month-to-month") in ["Month-to-month","One year","Two year"] else 0)
        with col3:
            internet_service  = st.selectbox("Internet Service", ["DSL","Fiber optic","No"],
                                              index=["DSL","Fiber optic","No"].index(row.get("internet_service","Fiber optic")) if row.get("internet_service","Fiber optic") in ["DSL","Fiber optic","No"] else 1)
            payment_method    = st.selectbox("Payment Method",
                                              ["Electronic check","Mailed check","Bank transfer (automatic)","Credit card (automatic)"],
                                              index=0)
            online_security   = st.selectbox("Online Security", ["Yes","No","No internet service"], index=1)
            tech_support      = st.selectbox("Tech Support", ["Yes","No","No internet service"], index=1)

        customer_dict = {
            "tenure": tenure, "monthly_charges": monthly_charges, "total_charges": total_charges,
            "senior_citizen": senior_citizen, "gender": gender, "partner": partner,
            "dependents": dependents, "contract": contract, "internet_service": internet_service,
            "payment_method": payment_method, "online_security": online_security,
            "tech_support": tech_support,
            "phone_service": row.get("phone_service", "Yes"),
            "multiple_lines": row.get("multiple_lines", "No"),
            "online_backup": row.get("online_backup", "No"),
            "device_protection": row.get("device_protection", "No"),
            "streaming_tv": row.get("streaming_tv", "No"),
            "streaming_movies": row.get("streaming_movies", "No"),
            "paperless_billing": row.get("paperless_billing", "Yes"),
            "location": row.get("location", "New York"),
            "customer_segment": row.get("customer_segment", "Consumer"),
        }

        if st.button("🔮 Predict Churn", use_container_width=True):
            pred = predict_single(
                st.session_state.best_model,
                st.session_state.scaler,
                st.session_state.encoders,
                st.session_state.feature_cols,
                customer_dict,
            )
            prob = pred["probability"]
            col_r1, col_r2, col_r3 = st.columns(3)
            col_r1.metric("Churn Prediction", "⚠️ YES" if pred["churn"] else "✅ NO")
            col_r2.metric("Probability", f"{prob:.1f}%")
            col_r3.metric("Risk Level", pred["risk_level"])

            # Probability gauge
            fig_g = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=prob,
                number={"suffix": "%", "font": {"color": pred["risk_color"]}},
                delta={"reference": 50, "increasing": {"color": "#f87171"}, "decreasing": {"color": "#34d399"}},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": pred["risk_color"]},
                    "steps": [
                        {"range": [0, 40],  "color": "rgba(52,211,153,0.15)"},
                        {"range": [40, 70], "color": "rgba(251,191,36,0.15)"},
                        {"range": [70, 100],"color": "rgba(248,113,113,0.15)"},
                    ],
                    "threshold": {"line": {"color": "white", "width": 2}, "thickness": 0.75, "value": 50},
                },
                title={"text": "Churn Probability", "font": {"color": "#c4b5fd"}},
            ))
            fig_g.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e8e8f0", height=300)
            st.plotly_chart(fig_g, use_container_width=True)

            st.markdown("#### 💡 Retention Recommendations")
            recs = generate_recommendations(
                customer_dict, prob, st.session_state.train_results["feature_importance"]
            )
            for r in recs:
                st.markdown(f'<div class="insight-box">{r}</div>', unsafe_allow_html=True)

    # ── Segment ──
    with pred_tab3:
        result_df = st.session_state.result_df
        if result_df is None:
            st.warning("Run preprocessing first.")
        else:
            seg_col = st.selectbox("Group by", ["customer_segment", "location", "contract", "internet_service"])
            if seg_col in result_df.columns:
                seg_df = segment_analysis(result_df, seg_col)
                st.dataframe(seg_df, use_container_width=True)

                fig_seg = px.bar(seg_df, x="Segment", y="Churn Rate (%)",
                                 color="Churn Rate (%)", color_continuous_scale="RdYlGn_r",
                                 text="Churn Rate (%)", title=f"Churn Rate by {seg_col.replace('_',' ').title()}")
                fig_seg.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                fig_seg.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,12,41,0.9)",
                                      font_color="#e8e8f0", coloraxis_showscale=False)
                st.plotly_chart(fig_seg, use_container_width=True)
            else:
                st.info(f"Column '{seg_col}' not found in the dataset.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 5 – Insights & Solutions
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "💡 Insights & Solutions":
    if st.session_state.df_raw is None:
        st.warning("⚠️ Please upload data first.")
        st.stop()

    df  = st.session_state.df_raw.copy()
    if "churn" in df.columns:
        df["churn"] = df["churn"].astype(str).str.lower().map({"yes":1,"no":0,"1":1,"0":0})

    st.markdown('<div class="section-header">Business Insights & Retention Playbook</div>', unsafe_allow_html=True)

    result_df = st.session_state.result_df
    insights  = auto_insights(df, result_df)

    st.markdown("### 🔍 Auto-Generated Business Insights")
    for ins in insights:
        st.markdown(f'<div class="insight-box">{ins}</div>', unsafe_allow_html=True)

    # ── Universal playbook ──
    st.markdown("---")
    st.markdown("### 📘 Retention Playbook")
    playbook = [
        ("📋 Contract Upgrade Campaign",
         "Month-to-month customers represent your highest churn risk. "
         "Offer a 10–15% discount for customers who switch to annual contracts. "
         "Target the first 90 days of tenure when switching intent is highest."),
        ("🚀 Early Lifecycle Onboarding",
         "Customers with <12 months tenure are 3× more likely to churn. "
         "Build a structured 90-day onboarding journey: personalised setup calls at Day 7, 30, and 90, "
         "with milestone rewards (e.g., free month after 6 months)."),
        ("💳 Auto-Pay Incentive",
         "Electronic-check users churn ~25% more frequently. "
         "Offer a $5/month credit for customers who switch to automatic payment methods. "
         "This reduces friction and increases commitment signals."),
        ("🌟 Loyalty & VIP Programme",
         "Introduce visible tenure milestones: 6-month, 1-year, 2-year badges with tangible rewards "
         "(priority support, free add-ons, exclusive pricing). Customers who feel valued stay longer."),
        ("📶 Service Quality Proactive Outreach",
         "Fiber-optic customers have the highest churn rates despite premium pricing. "
         "Schedule quarterly service quality reviews. Proactively reach out before complaints arise."),
        ("🛡️ Add-On Trial Campaigns",
         "Customers without Online Security or Tech Support have significantly higher churn. "
         "Offer a 1–3 month free trial of these add-ons — adoption rates convert to 18% lower churn."),
        ("📊 Monthly Value Reports",
         "Send personalised usage and savings reports every month. "
         "Customers who understand the value they receive are 30% less likely to churn."),
        ("🎯 Proactive NPS & Rescue Programme",
         "Survey all customers at 3, 6, and 12 months. For detractors (NPS < 6), "
         "trigger an immediate account manager call within 48 hours. Fast response prevents escalation."),
    ]

    for i, (title, body) in enumerate(playbook):
        with st.expander(f"{title}"):
            st.markdown(body)

    # ── Download processed data ──
    st.markdown("---")
    if result_df is not None:
        csv_buf = io.StringIO()
        result_df.to_csv(csv_buf, index=False)
        st.download_button(
            "⬇️ Download Full Prediction Dataset (CSV)",
            data=csv_buf.getvalue().encode(),
            file_name="churnify_full_results.csv",
            mime="text/csv",
            use_container_width=True,
        )
    else:
        processed_buf = io.StringIO()
        df.to_csv(processed_buf, index=False)
        st.download_button(
            "⬇️ Download Processed Dataset (CSV)",
            data=processed_buf.getvalue().encode(),
            file_name="churnify_processed.csv",
            mime="text/csv",
            use_container_width=True,
        )
