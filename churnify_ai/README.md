# 🔮 Churnify AI – Customer Churn Prediction System

A production-ready, end-to-end ML web application that predicts customer churn,
surfaces actionable business insights, and generates personalised retention recommendations.

---

## 📁 Folder Structure

```
churnify_ai/
├── app.py                  # Main Streamlit application
├── data_preprocessing.py   # Data cleaning, encoding, scaling pipeline
├── model_training.py       # Model training, evaluation, persistence
├── prediction.py           # Bulk & individual predictions + recommendations
├── sample_data.csv         # 100-row demo dataset
├── requirements.txt        # Python dependencies
├── saved_models/           # Auto-created; stores best_model.pkl etc.
└── README.md               # This file
```

---

## ⚡ Quick Start

### 1. Clone / download the project

```bash
git clone <your-repo-url>
cd churnify_ai
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
streamlit run app.py
```

The app opens automatically at **http://localhost:8501**.

---

## 🚀 Usage Guide

### Step 1 – Upload Data
- Click **📁 Upload Data** in the sidebar.
- Either upload your own CSV or click **"Use Sample Data"** for a demo.
- Required columns: `tenure`, `monthly_charges`, `total_charges`, `churn`
- Click **"Run Preprocessing & Train Models"** — models train in ~30 seconds.

### Step 2 – Explore EDA
- Navigate to **📊 EDA & Insights**.
- View churn distribution, tenure buckets, feature histograms, and correlation heatmap.
- Read auto-generated business insights on the **Auto Insights** tab.

### Step 3 – Review Model Performance
- Navigate to **🤖 Model Performance**.
- Compare Logistic Regression, Random Forest, and XGBoost across 5 metrics.
- Inspect ROC curves, confusion matrix, and feature importance.

### Step 4 – Predict Churn
- Navigate to **🔮 Predictions**.
  - **Bulk**: View risk levels for all customers, filter, and download results.
  - **Individual**: Enter customer attributes manually or select from the dataset to get a probability gauge + tailored recommendations.
  - **Segment**: Compare churn rates across contract types, locations, or customer segments.

### Step 5 – Retention Playbook
- Navigate to **💡 Insights & Solutions**.
- Read the auto-generated retention strategies and the full 8-point playbook.
- Download the complete prediction dataset.

---

## 📊 Dataset Schema

| Column              | Type        | Description |
|---------------------|-------------|-------------|
| customer_id         | string      | Unique customer identifier |
| gender              | categorical | Male / Female |
| senior_citizen      | binary      | 1 = senior, 0 = not |
| partner             | categorical | Yes / No |
| dependents          | categorical | Yes / No |
| tenure              | numeric     | Months with company |
| phone_service       | categorical | Yes / No |
| multiple_lines      | categorical | Yes / No / No phone service |
| internet_service    | categorical | DSL / Fiber optic / No |
| online_security     | categorical | Yes / No / No internet service |
| online_backup       | categorical | Yes / No / No internet service |
| device_protection   | categorical | Yes / No / No internet service |
| tech_support        | categorical | Yes / No / No internet service |
| streaming_tv        | categorical | Yes / No / No internet service |
| streaming_movies    | categorical | Yes / No / No internet service |
| contract            | categorical | Month-to-month / One year / Two year |
| paperless_billing   | categorical | Yes / No |
| payment_method      | categorical | Electronic check / Mailed check / etc. |
| monthly_charges     | numeric     | Monthly bill (USD) |
| total_charges       | numeric     | Lifetime bill (USD) |
| location            | categorical | Customer region |
| customer_segment    | categorical | Consumer / SMB / Enterprise |
| **churn**           | **target**  | **Yes / No (or 1 / 0)** |

---

## 🤖 ML Models

| Model                | Notes |
|----------------------|-------|
| Logistic Regression  | Baseline; fast, interpretable |
| Random Forest        | 200 trees; handles non-linearity well |
| XGBoost              | Gradient-boosted; typically best performance |

The system automatically selects the highest ROC-AUC model and persists it to `saved_models/`.

---

## 🏗️ Architecture

```
User (browser)
     │
     ▼
Streamlit UI  (app.py)
     │
     ├── data_preprocessing.py   ← clean · encode · scale
     ├── model_training.py       ← train · evaluate · persist
     └── prediction.py           ← predict · recommend · segment
                                           │
                                  saved_models/ (joblib)
```

---

## 🔧 Customisation

- **Add more models**: Edit `get_models()` in `model_training.py`.
- **Change risk thresholds**: Edit `risk_label()` in `prediction.py`.
- **Add recommendation rules**: Add entries to `_BASE_TIPS` in `prediction.py`.
- **Extend EDA charts**: Add new Plotly figures in the EDA page of `app.py`.

---

## 📦 Dependencies

```
streamlit      ≥ 1.32
pandas         ≥ 2.0
numpy          ≥ 1.24
scikit-learn   ≥ 1.4
xgboost        ≥ 2.0
plotly         ≥ 5.18
matplotlib     ≥ 3.8
seaborn        ≥ 0.13
joblib         ≥ 1.3
```

---

## 📄 License

MIT — free to use, modify, and distribute.
