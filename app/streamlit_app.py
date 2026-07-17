"""
Tunisia Real Estate Price Prediction — Streamlit App
Author: Asser | Ecole Polytechnique de Sousse
Supervisor: Dr. F. SBIAA
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Tunisia Real Estate Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1a1a2e;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        font-size: 1rem;
        color: #555;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: #f0f4ff;
        border-radius: 10px;
        padding: 1rem 1.5rem;
        margin: 0.3rem 0;
        border-left: 4px solid #4361ee;
    }
    .section-title {
        font-size: 1.3rem;
        font-weight: 600;
        color: #1a1a2e;
        margin-top: 1.5rem;
        margin-bottom: 0.5rem;
    }
    .stAlert { border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SIDEBAR — NAVIGATION
# ─────────────────────────────────────────────
st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/thumb/c/ce/Flag_of_Tunisia.svg/320px-Flag_of_Tunisia.svg.png", width=80)
st.sidebar.markdown("## 🏠 Tunisia RE Predictor")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigate",
    ["📊 Data Analysis", "🤖 Model Training", "🔮 Interactive Prediction"],
    index=0
)
st.sidebar.markdown("---")
st.sidebar.markdown("**Project:** Tunisian Real Estate Price Prediction")
st.sidebar.markdown("**Author:** Asser Rhouma")
st.sidebar.markdown("**Supervisor:** Dr. F. SBIAA")
st.sidebar.markdown("**Institution:** Ecole Polytechnique de Sousse")


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def remove_outliers_iqr(df, col, multiplier=1.5):
    Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    IQR = Q3 - Q1
    return df[(df[col] >= Q1 - multiplier * IQR) & (df[col] <= Q3 + multiplier * IQR)]


@st.cache_data(show_spinner=False)
def load_and_clean(uploaded_file):
    df = pd.read_csv(uploaded_file)

    # Drop date column
    df = df.drop(columns=["Inserted On"], errors="ignore")

    # Drop rows with nulls in key columns
    df = df.dropna(subset=["Price", "Surface"])

    # Remove outliers
    df = remove_outliers_iqr(df, "Price")
    df = remove_outliers_iqr(df, "Surface")

    # Log transformation on target
    df["log_price"] = np.log1p(df["Price"])

    return df


@st.cache_data(show_spinner=False)
def train_models(df):
    cat_features = ["Governorate", "Delegation", "Locality", "Nature", "Type of Real Estate"]
    drop_cols    = ["Price", "log_price"]

    df_enc = pd.get_dummies(df.drop(columns=drop_cols), columns=cat_features)

    X = df_enc
    y = df["log_price"]
    y_orig = df["Price"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    y_test_orig = y_orig.loc[y_test.index]

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    models = {
        "Linear Regression":  LinearRegression(),
        "Random Forest":      RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "Gradient Boosting":  GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, random_state=42),
    }

    results = []
    trained = {}
    for name, model in models.items():
        model.fit(X_train_sc, y_train)
        y_pred_log = model.predict(X_test_sc)
        y_pred = np.expm1(y_pred_log)
        y_actual = np.array(y_test_orig)

        mae  = mean_absolute_error(y_actual, y_pred)
        rmse = np.sqrt(mean_squared_error(y_actual, y_pred))
        r2   = r2_score(y_actual, y_pred)

        results.append({"Model": name, "MAE (TND)": round(mae, 0),
                         "RMSE (TND)": round(rmse, 0), "R² Score": round(r2, 4)})
        trained[name] = (model, y_pred, y_actual)

    return trained, pd.DataFrame(results), scaler, X.columns.tolist(), df_enc


# ─────────────────────────────────────────────
# STATE
# ─────────────────────────────────────────────
if "df" not in st.session_state:
    st.session_state["df"] = None

# ─────────────────────────────────────────────
# UPLOAD SECTION (always visible in sidebar)
# ─────────────────────────────────────────────
st.sidebar.markdown("---")
st.sidebar.markdown("### 📂 Upload Dataset")
uploaded = st.sidebar.file_uploader("Upload Tunisia Real Estate CSV", type=["csv"])

if uploaded:
    with st.spinner("Loading and cleaning data..."):
        st.session_state["df"] = load_and_clean(uploaded)
    st.sidebar.success(f"✅ {len(st.session_state['df']):,} rows loaded")


# ═══════════════════════════════════════════════════════════
# PAGE 1 — DATA ANALYSIS
# ═══════════════════════════════════════════════════════════
if page == "📊 Data Analysis":
    st.markdown('<div class="main-title">📊 Exploratory Data Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Tunisia Real Estate Dataset — Understanding the Data</div>', unsafe_allow_html=True)

    if st.session_state["df"] is None:
        st.info("👈 Upload the Tunisia Real Estate CSV file from the sidebar to get started.")
        st.stop()

    df = st.session_state["df"]

    # KPI Row
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("📦 Total Listings", f"{len(df):,}")
    col2.metric("💰 Median Price", f"{df['Price'].median():,.0f} TND")
    col3.metric("📐 Median Surface", f"{df['Surface'].median():.0f} m²")
    col4.metric("🏙️ Governorates", df["Governorate"].nunique())

    st.markdown("---")

    # Price Distribution
    st.markdown('<div class="section-title">Price Distribution</div>', unsafe_allow_html=True)
    col_a, col_b = st.columns(2)

    with col_a:
        fig = px.histogram(df, x="Price", nbins=60, title="Price Distribution (After Cleaning)",
                           color_discrete_sequence=["#4361ee"])
        fig.update_layout(bargap=0.05, xaxis_title="Price (TND)", yaxis_title="Count")
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        fig = px.histogram(df, x="log_price", nbins=60, title="Log-Price Distribution (log1p)",
                           color_discrete_sequence=["#2ec4b6"])
        fig.update_layout(bargap=0.05, xaxis_title="log(Price + 1)", yaxis_title="Count")
        st.plotly_chart(fig, use_container_width=True)

    # Surface vs Price scatter
    st.markdown('<div class="section-title">Surface vs Price</div>', unsafe_allow_html=True)
    sample = df.sample(min(3000, len(df)), random_state=42)
    fig = px.scatter(sample, x="Surface", y="Price", color="Nature",
                     title="Surface vs Price (sample of 3,000)",
                     labels={"Surface": "Surface (m²)", "Price": "Price (TND)"},
                     opacity=0.5)
    st.plotly_chart(fig, use_container_width=True)

    # Categorical breakdowns
    st.markdown('<div class="section-title">Listings by Category</div>', unsafe_allow_html=True)
    col_c, col_d = st.columns(2)

    with col_c:
        top_gov = df["Governorate"].value_counts().head(12).reset_index()
        top_gov.columns = ["Governorate", "Count"]
        fig = px.bar(top_gov, x="Count", y="Governorate", orientation="h",
                     title="Top 12 Governorates by Listings",
                     color_discrete_sequence=["#4361ee"])
        fig.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True)

    with col_d:
        nat = df["Nature"].value_counts().reset_index()
        nat.columns = ["Nature", "Count"]
        fig = px.pie(nat, values="Count", names="Nature", title="Distribution by Nature",
                     color_discrete_sequence=px.colors.qualitative.Set2)
        st.plotly_chart(fig, use_container_width=True)

    # Median price by governorate
    st.markdown('<div class="section-title">Median Price by Governorate</div>', unsafe_allow_html=True)
    med_gov = df.groupby("Governorate")["Price"].median().sort_values(ascending=False).head(15).reset_index()
    fig = px.bar(med_gov, x="Governorate", y="Price",
                 title="Top 15 Governorates — Median Price (TND)",
                 color="Price", color_continuous_scale="Blues")
    fig.update_layout(xaxis_tickangle=-35)
    st.plotly_chart(fig, use_container_width=True)

    # Raw data preview
    with st.expander("🔍 Raw Data Preview"):
        st.dataframe(df.head(100), use_container_width=True)


# ═══════════════════════════════════════════════════════════
# PAGE 2 — MODEL TRAINING
# ═══════════════════════════════════════════════════════════
elif page == "🤖 Model Training":
    st.markdown('<div class="main-title">🤖 Model Training & Evaluation</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Comparing Linear Regression, Random Forest, and Gradient Boosting</div>', unsafe_allow_html=True)

    if st.session_state["df"] is None:
        st.info("👈 Upload the dataset first from the sidebar.")
        st.stop()

    df = st.session_state["df"]

    if st.button("🚀 Train All Models", type="primary"):
        with st.spinner("Training models... this may take a minute ⏳"):
            trained, results_df, scaler, feature_cols, df_enc = train_models(df)
            st.session_state["trained"]      = trained
            st.session_state["results_df"]   = results_df
            st.session_state["scaler"]       = scaler
            st.session_state["feature_cols"] = feature_cols
            st.session_state["df_enc"]       = df_enc

    if "results_df" not in st.session_state:
        st.info("Click the button above to train the models.")
        st.stop()

    results_df = st.session_state["results_df"]
    trained    = st.session_state["trained"]

    # Results table
    st.markdown('<div class="section-title">📊 Results Comparison Table</div>', unsafe_allow_html=True)
    st.dataframe(results_df.set_index("Model").style.highlight_max(subset=["R² Score"], color="#c8f0d8")
                                                     .highlight_min(subset=["MAE (TND)", "RMSE (TND)"], color="#c8f0d8"),
                 use_container_width=True)

    # Metric charts
    col1, col2, col3 = st.columns(3)
    colors = ["#4361ee", "#f72585", "#2ec4b6"]
    for col, metric in zip([col1, col2, col3], ["MAE (TND)", "RMSE (TND)", "R² Score"]):
        fig = px.bar(results_df, x="Model", y=metric, title=metric,
                     color="Model", color_discrete_sequence=colors)
        fig.update_layout(showlegend=False, xaxis_tickangle=-20)
        col.plotly_chart(fig, use_container_width=True)

    # Predicted vs Actual
    st.markdown('<div class="section-title">📈 Predicted vs Actual Price</div>', unsafe_allow_html=True)
    tabs = st.tabs(list(trained.keys()))
    for tab, (name, (model, y_pred, y_actual)) in zip(tabs, trained.items()):
        with tab:
            r2 = r2_score(y_actual, y_pred)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=y_actual, y=y_pred, mode="markers",
                                     marker=dict(size=4, opacity=0.4, color="#4361ee"),
                                     name="Predictions"))
            max_v = max(y_actual.max(), y_pred.max())
            fig.add_trace(go.Scatter(x=[0, max_v], y=[0, max_v], mode="lines",
                                     line=dict(color="red", dash="dash"), name="Perfect"))
            fig.update_layout(title=f"{name} — R² = {r2:.4f}",
                              xaxis_title="Actual Price (TND)", yaxis_title="Predicted Price (TND)")
            st.plotly_chart(fig, use_container_width=True)

    # Feature importance (RF)
    st.markdown('<div class="section-title">🌳 Feature Importances (Random Forest)</div>', unsafe_allow_html=True)
    rf_model = trained["Random Forest"][0]
    feature_cols = st.session_state["feature_cols"]
    imp = pd.Series(rf_model.feature_importances_, index=feature_cols).nlargest(20).sort_values()
    fig = px.bar(x=imp.values, y=imp.index, orientation="h",
                 title="Top 20 Feature Importances",
                 color=imp.values, color_continuous_scale="Blues")
    fig.update_layout(xaxis_title="Importance", yaxis_title="")
    st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════
# PAGE 3 — INTERACTIVE PREDICTION
# ═══════════════════════════════════════════════════════════
elif page == "🔮 Interactive Prediction":
    st.markdown('<div class="main-title">🔮 Interactive Price Prediction</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Enter property details below to get an estimated price</div>', unsafe_allow_html=True)

    if st.session_state.get("df") is None:
        st.info("👈 Upload the dataset first.")
        st.stop()
    if "trained" not in st.session_state:
        st.info("Please go to **🤖 Model Training** and train the models first.")
        st.stop()

    df           = st.session_state["df"]
    scaler       = st.session_state["scaler"]
    feature_cols = st.session_state["feature_cols"]
    trained      = st.session_state["trained"]

    # ── Input form ──────────────────────────────
    st.markdown('<div class="section-title">Property Details</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        surface = st.slider("📐 Surface (m²)",
                            min_value=int(df["Surface"].min()),
                            max_value=int(df["Surface"].max()),
                            value=int(df["Surface"].median()),
                            step=5)

        governorate = st.selectbox("🗺️ Governorate",
                                   sorted(df["Governorate"].dropna().unique()))

        nature = st.selectbox("🏷️ Nature",
                              sorted(df["Nature"].dropna().unique()))

    with col2:
        property_type = st.selectbox("🏠 Type of Real Estate",
                                     sorted(df["Type of Real Estate"].dropna().unique()))

        delegation = st.selectbox("📍 Delegation",
                                  sorted(df[df["Governorate"] == governorate]["Delegation"].dropna().unique()))

        locality_opts = df[df["Delegation"] == delegation]["Locality"].dropna().unique()
        locality = st.selectbox("📌 Locality",
                                sorted(locality_opts) if len(locality_opts) > 0 else ["Unknown"])

    model_choice = st.selectbox("🤖 Choose Model",
                                ["Random Forest", "Gradient Boosting", "Linear Regression"])

    if st.button("💡 Predict Price", type="primary"):
        # Build input row
        input_dict = {col: 0 for col in feature_cols}

        # Numerical
        if "Surface" in input_dict:
            input_dict["Surface"] = surface

        # One-hot flags
        for col_name, val in [
            ("Governorate", governorate),
            ("Delegation",  delegation),
            ("Locality",    locality),
            ("Nature",      nature),
            ("Type of Real Estate", property_type),
        ]:
            key = f"{col_name}_{val}"
            if key in input_dict:
                input_dict[key] = 1

        X_input = pd.DataFrame([input_dict])
        X_scaled = scaler.transform(X_input)

        model = trained[model_choice][0]
        log_pred = model.predict(X_scaled)[0]
        price_pred = np.expm1(log_pred)

        # ── Display result ──────────────────────────
        st.markdown("---")
        st.success(f"### 🏷️ Estimated Price: **{price_pred:,.0f} TND**")
        st.caption("Prediction uncertainty is not implemented yet. The value above is a point estimate, not a guaranteed price range.")

        # Context
        median_gov = df[df["Governorate"] == governorate]["Price"].median()
        delta_pct  = ((price_pred - median_gov) / median_gov) * 100
        direction  = "above" if delta_pct > 0 else "below"
        st.markdown(f"ℹ️ This is **{abs(delta_pct):.1f}% {direction}** the median price in **{governorate}** "
                    f"({median_gov:,.0f} TND)")

        # Gauge chart
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=price_pred,
            title={"text": "Predicted Price (TND)"},
            gauge={
                "axis": {"range": [0, df["Price"].quantile(0.95)]},
                "bar":  {"color": "#4361ee"},
                "steps": [
                    {"range": [0,  df["Price"].quantile(0.33)], "color": "#d0f0c0"},
                    {"range": [df["Price"].quantile(0.33), df["Price"].quantile(0.66)], "color": "#ffe8a3"},
                    {"range": [df["Price"].quantile(0.66), df["Price"].quantile(0.95)], "color": "#ffc4b0"},
                ],
            }
        ))
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)
