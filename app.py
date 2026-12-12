'''
"""
Flood Risk Prediction - Streamlit app
Models: Random Forest and Logistic Regression (trained on startup from flood_dataset.csv)
Run locally:  streamlit run app.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Flood Risk Predictor",
    page_icon="🌧️",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_PATH = Path(__file__).parent / "flood_dataset.csv"
FEATURES = ["rain", "temperature", "pressure", "wind_speed"]
TARGET = "FLOOD_RISK"
UNITS = {
    "rain": "mm",
    "temperature": "°C",
    "pressure": "hPa",
    "wind_speed": "m/s",
}
CLASS_NAMES = {0: "No flood risk (0)", 1: "Flood risk (1)"}
COLORS = {0: "#1f77b4", 1: "#d62728"}

PRESETS = {
    "Clear day": dict(rain=0.0, temperature=28.0, pressure=1009.0, wind_speed=1.0),
    "Light rain": dict(rain=0.5, temperature=25.0, pressure=1008.0, wind_speed=1.2),
    "Heavy rain": dict(rain=8.0, temperature=24.0, pressure=1004.0, wind_speed=2.5),
}


# ----------------------------------------------------------------------------
# Data + models (cached so they load / train only once per server session)
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading dataset...")
def load_data():
    """Return (clean model data, all 8 columns for the same cleaned rows)."""
    if not DATA_PATH.exists():
        st.error(f"Dataset not found: {DATA_PATH.name}. Place it next to app.py.")
        st.stop()

    raw = pd.read_csv(DATA_PATH)
    missing = [c for c in FEATURES + [TARGET] if c not in raw.columns]
    if missing:
        st.error(f"Dataset is missing required columns: {missing}")
        st.stop()

    df = raw[FEATURES + [TARGET]].drop_duplicates().copy()
    df = df.dropna(subset=[TARGET])
    df[FEATURES] = df[FEATURES].fillna(df[FEATURES].median())
    df = df.apply(pd.to_numeric, errors="coerce").dropna()
    df = df[(df["rain"] >= 0) & (df["wind_speed"] >= 0)].copy()
    df[TARGET] = df[TARGET].astype(int)

    full = raw.loc[df.index].copy()
    return df, full


@st.cache_resource(show_spinner="Training models...")
def train_models():
    df, _ = load_data()
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    Xtr, Xte = scaler.transform(X_train), scaler.transform(X_test)

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, class_weight="balanced", random_state=42
        ),
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=42
        ),
    }

    results = {}
    for name, model in models.items():
        model.fit(Xtr, y_train)
        prob = model.predict_proba(Xte)[:, 1]
        pred = (prob >= 0.5).astype(int)
        report = classification_report(
            y_test, pred, output_dict=True, zero_division=0
        )
        importance = (
            model.feature_importances_
            if hasattr(model, "feature_importances_")
            else model.coef_[0]
        )
        results[name] = {
            "model": model,
            "accuracy": report["accuracy"],
            "roc_auc": roc_auc_score(y_test, prob),
            "precision": report["1"]["precision"],
            "recall": report["1"]["recall"],
            "f1": report["1"]["f1-score"],
            "cm": confusion_matrix(y_test, pred),
            "importance": importance,
        }
    return scaler, results, len(X_train), len(X_test)


def predict_proba(model_name, rows: pd.DataFrame):
    """Flood probability for each row of a DataFrame holding the 4 features."""
    scaler, results, _, _ = train_models()
    model = results[model_name]["model"]
    return model.predict_proba(scaler.transform(rows[FEATURES]))[:, 1]


# ----------------------------------------------------------------------------
# Plot helpers
# ----------------------------------------------------------------------------
def show(fig):
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def fig_min_avg_max(full):
    cols = [c for c in full.columns if c != TARGET]
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5))
    axes = axes.ravel()
    for ax, col in zip(axes, cols):
        vals = [full[col].min(), full[col].mean(), full[col].max()]
        bars = ax.bar(["Min", "Average", "Max"], vals,
                      color=["#2ca02c", "#ff7f0e", "#9467bd"])
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
        ax.set_title(col)
        ax.margins(y=0.15)
    counts = full[TARGET].value_counts().sort_index()
    bars = axes[7].bar([CLASS_NAMES[i] for i in counts.index], counts.values,
                       color=[COLORS[i] for i in counts.index])
    axes[7].bar_label(bars, padding=2, fontsize=8)
    axes[7].set_title("Class balance")
    axes[7].margins(y=0.15)
    fig.tight_layout()
    return fig


def fig_hist_box(full, col):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.hist(full[col], bins=30, color="#1f77b4", edgecolor="white")
    a1.axvline(full[col].mean(), color="#d62728", linestyle="--", label="Average")
    a1.set_title(f"Distribution of {col}")
    a1.set_ylabel("Count")
    a1.legend()

    data = [full.loc[full[TARGET] == c, col] for c in (0, 1)]
    bp = a2.boxplot(data, patch_artist=True, tick_labels=["No flood", "Flood"])
    for patch, c in zip(bp["boxes"], (0, 1)):
        patch.set_facecolor(COLORS[c])
        patch.set_alpha(0.6)
    a2.set_title(f"{col} by class")
    fig.tight_layout()
    return fig


def fig_by_class(full, col):
    fig, ax = plt.subplots(figsize=(5.5, 4))
    width = 0.38
    for offset, c in ((-width / 2, 0), (width / 2, 1)):
        s = full.loc[full[TARGET] == c, col]
        vals = [s.min(), s.mean(), s.max()]
        bars = ax.bar(np.arange(3) + offset, vals, width, color=COLORS[c],
                      label=CLASS_NAMES[c])
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Min", "Average", "Max"])
    ax.set_title(f"{col}: min / average / max by class")
    ax.margins(y=0.15)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_corr(full):
    corr = full.corr(method="pearson")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.2),
                                 gridspec_kw={"width_ratios": [1.3, 1]})
    im = a1.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    a1.set_xticks(range(len(corr)))
    a1.set_yticks(range(len(corr)))
    a1.set_xticklabels(corr.columns, rotation=45, ha="right")
    a1.set_yticklabels(corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.iloc[i, j]
            a1.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > 0.6 else "black")
    a1.set_title("Pearson correlation heatmap")
    fig.colorbar(im, ax=a1, fraction=0.046, pad=0.04)

    t = corr[TARGET].drop(TARGET).sort_values()
    a2.barh(t.index, t.values, color=["#d62728" if v < 0 else "#1f77b4" for v in t.values])
    a2.axvline(0, color="black", linewidth=0.8)
    a2.set_xlim(-1, 1)
    a2.set_xlabel("Pearson r with FLOOD_RISK")
    a2.set_title("Correlation with FLOOD_RISK")
    fig.tight_layout()
    return fig, corr


def fig_confusion(cm):
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["No flood", "Flood"])
    ax.set_yticklabels(["No flood", "Flood"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    return fig


def fig_importance(model_name, importance):
    fig, ax = plt.subplots(figsize=(5, 3.6))
    order = np.argsort(importance)
    label = ("Feature importance" if model_name == "Random Forest"
             else "Coefficient (scaled features)")
    ax.barh(np.array(FEATURES)[order], importance[order], color="#1f77b4")
    ax.set_xlabel(label)
    ax.set_title(f"{model_name}: {label.lower()}")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# Load everything
# ----------------------------------------------------------------------------
df, full = load_data()
scaler, results, n_train, n_test = train_models()
ranges = {c: (float(df[c].min()), float(df[c].max())) for c in FEATURES}

# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    model_name = st.selectbox("Model", list(results.keys()))
    threshold = st.slider(
        "Decision threshold", 0.05, 0.95, 0.50, 0.05,
        help="A reading is flagged as FLOOD RISK when its probability is at or above this value.",
    )
    st.divider()
    st.caption(
        f"Dataset: {len(df):,} cleaned rows  \n"
        f"Flood cases: {int(df[TARGET].sum())} ({df[TARGET].mean():.1%})  \n"
        f"Train / test split: {n_train} / {n_test}"
    )

st.title("🌧️ Flood Risk Predictor")
st.caption("Predict flood risk from rain, temperature, pressure and wind speed.")

tab_predict, tab_batch, tab_data, tab_corr, tab_perf, tab_about = st.tabs(
    ["Predict", "Batch prediction", "Dataset summary", "Correlation", "Model performance", "About"]
)

# ----------------------------------------------------------------------------
# Tab 1: single prediction
# ----------------------------------------------------------------------------
with tab_predict:
    for k, v in PRESETS["Clear day"].items():
        st.session_state.setdefault(k, v)

    def apply_preset(name):
        for k, v in PRESETS[name].items():
            st.session_state[k] = v

    st.subheader("Enter weather readings")
    pcols = st.columns(len(PRESETS))
    for col, name in zip(pcols, PRESETS):
        col.button(name, on_click=apply_preset, args=(name,), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        rain = st.number_input("Rain (mm)", 0.0, 100.0, step=0.1, key="rain",
                               help=f"Training range: {ranges['rain'][0]:.2f} to {ranges['rain'][1]:.2f} mm")
        pressure = st.number_input("Pressure (hPa)", 850.0, 1100.0, step=1.0, key="pressure",
                                   help=f"Training range: {ranges['pressure'][0]:.0f} to {ranges['pressure'][1]:.0f} hPa")
    with c2:
        temperature = st.number_input("Temperature (°C)", -50.0, 60.0, step=0.5, key="temperature",
                                      help=f"Training range: {ranges['temperature'][0]:.1f} to {ranges['temperature'][1]:.1f} °C")
        wind_speed = st.number_input("Wind speed (m/s)", 0.0, 60.0, step=0.1, key="wind_speed",
                                     help=f"Training range: {ranges['wind_speed'][0]:.2f} to {ranges['wind_speed'][1]:.2f} m/s")

    values = dict(rain=rain, temperature=temperature, pressure=pressure, wind_speed=wind_speed)
    sample = pd.DataFrame([values])[FEATURES]

    outside = [
        f"{k} ({v:g} {UNITS[k]}, training range {ranges[k][0]:g} to {ranges[k][1]:g})"
        for k, v in values.items()
        if not ranges[k][0] <= v <= ranges[k][1]
    ]
    if outside:
        st.warning("Outside the range the models were trained on, so the result is less reliable: "
                   + "; ".join(outside))

    prob = float(predict_proba(model_name, sample)[0])
    flagged = prob >= threshold

    st.divider()
    st.subheader("Result")
    if flagged:
        st.error(f"### 🚨 FLOOD RISK\nProbability: **{prob:.1%}** (threshold {threshold:.0%})")
    else:
        st.success(f"### ✅ No flood risk\nProbability: **{prob:.1%}** (threshold {threshold:.0%})")
    st.progress(min(max(prob, 0.0), 1.0))

    st.markdown("**Comparison of both models**")
    cmp = pd.DataFrame({
        "Model": list(results.keys()),
        "Flood probability": [float(predict_proba(m, sample)[0]) for m in results],
    })
    cmp["Prediction"] = np.where(cmp["Flood probability"] >= threshold, "FLOOD RISK", "No flood risk")
    cmp["Flood probability"] = cmp["Flood probability"].map("{:.1%}".format)
    st.dataframe(cmp, hide_index=True, width="stretch")

# ----------------------------------------------------------------------------
# Tab 2: batch prediction
# ----------------------------------------------------------------------------
with tab_batch:
    st.subheader("Predict from a CSV file")
    st.write(f"Upload a CSV with these columns: `{', '.join(FEATURES)}`.")
    template = pd.DataFrame([PRESETS["Clear day"], PRESETS["Heavy rain"]])[FEATURES]
    st.download_button("Download CSV template", template.to_csv(index=False),
                       file_name="flood_input_template.csv", mime="text/csv")

    uploaded = st.file_uploader("Choose a CSV file", type="csv")
    if uploaded is not None:
        try:
            data = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(f"Could not read the file: {exc}")
            st.stop()

        missing = [c for c in FEATURES if c not in data.columns]
        if missing:
            st.error(f"Missing required columns: {missing}")
        else:
            data[FEATURES] = data[FEATURES].apply(pd.to_numeric, errors="coerce")
            bad = data[FEATURES].isna().any(axis=1) | (data["rain"] < 0) | (data["wind_speed"] < 0)
            if bad.any():
                st.warning(f"{int(bad.sum())} invalid row(s) were skipped (missing, non-numeric or negative values).")
            data = data[~bad].copy()
            if data.empty:
                st.error("No valid rows to predict.")
            else:
                data["flood_probability"] = predict_proba(model_name, data).round(4)
                data["prediction"] = np.where(data["flood_probability"] >= threshold,
                                              "FLOOD RISK", "No flood risk")
                m1, m2 = st.columns(2)
                m1.metric("Rows predicted", len(data))
                m2.metric("Flagged as flood risk", int((data["prediction"] == "FLOOD RISK").sum()))
                st.dataframe(data, width="stretch")
                st.download_button("Download predictions", data.to_csv(index=False),
                                   file_name="flood_predictions.csv", mime="text/csv")

# ----------------------------------------------------------------------------
# Tab 3: dataset summary
# ----------------------------------------------------------------------------
with tab_data:
    st.subheader("Minimum, maximum and average of each column")
    view = st.radio("Show statistics for", ["All rows", CLASS_NAMES[0], CLASS_NAMES[1]], horizontal=True)
    cols = [c for c in full.columns if c != TARGET]
    subset = full if view == "All rows" else full[full[TARGET] == (0 if view == CLASS_NAMES[0] else 1)]
    stats = subset[cols].agg(["min", "max", "mean", "median", "std"]).T.round(2)
    stats.columns = ["Min", "Max", "Average", "Median", "Std dev"]
    st.caption(f"{len(subset):,} rows")
    st.dataframe(stats, width="stretch")

    st.markdown("**Min / average / max of every column**")
    show(fig_min_avg_max(full))

    st.markdown("**Explore one column**")
    col = st.selectbox("Column", cols, index=cols.index("rain"))
    show(fig_hist_box(full, col))
    show(fig_by_class(full, col))

    with st.expander("View raw data"):
        st.dataframe(full, width="stretch")

# ----------------------------------------------------------------------------
# Tab 4: correlation
# ----------------------------------------------------------------------------
with tab_corr:
    st.subheader("Correlation analysis")
    fig, corr = fig_corr(full)
    show(fig)

    st.markdown("**Correlation with FLOOD_RISK**")
    spearman = full.corr(method="spearman")[TARGET]
    table = pd.DataFrame({
        "Pearson": corr[TARGET],
        "Spearman": spearman,
    }).drop(TARGET)
    table = table.reindex(table["Pearson"].abs().sort_values(ascending=False).index).round(3)
    st.dataframe(table, width="stretch")

    max_no = full.loc[full[TARGET] == 0, "rain"].max()
    min_yes = full.loc[full[TARGET] == 1, "rain"].min()
    if max_no < min_yes:
        st.info(
            f"Highest rain with no flood risk is **{max_no} mm** and lowest rain with flood risk is "
            f"**{min_yes} mm**. A single rain threshold separates the two classes perfectly, so "
            "FLOOD_RISK appears to be derived from rainfall."
        )

# ----------------------------------------------------------------------------
# Tab 5: model performance
# ----------------------------------------------------------------------------
with tab_perf:
    st.subheader("Performance on the held-out test set")
    perf = pd.DataFrame({
        name: {
            "Accuracy": r["accuracy"],
            "ROC-AUC": r["roc_auc"],
            "Flood precision": r["precision"],
            "Flood recall": r["recall"],
            "Flood F1": r["f1"],
        }
        for name, r in results.items()
    }).T.round(3)
    st.dataframe(perf, width="stretch")

    st.markdown(f"**Details for the selected model: {model_name}**")
    p1, p2 = st.columns(2)
    with p1:
        show(fig_confusion(results[model_name]["cm"]))
    with p2:
        show(fig_importance(model_name, results[model_name]["importance"]))
    st.caption("Metrics use a 0.5 threshold. Rows = actual class, columns = predicted class.")

# ----------------------------------------------------------------------------
# Tab 6: about
# ----------------------------------------------------------------------------
with tab_about:
    st.subheader("About this project")
    st.markdown(
        """
**Pipeline:** data cleaning, dataset summary, correlation analysis, preprocessing (stratified 80/20 split and
standard scaling), model training, evaluation and prediction.

**Features:** `rain`, `temperature`, `pressure`, `wind_speed`  
**Target:** `FLOOD_RISK` (0 = no flood risk, 1 = flood risk)

**Models:** Random Forest (200 trees, depth 8) and Logistic Regression, both with balanced class weights
because flood cases are only about 12% of the data.

**Important limitation:** in this dataset `FLOOD_RISK` is perfectly separated by a rainfall threshold, so the
models mainly learn that rule and near-perfect scores are expected. Predictions are for learning and demonstration
purposes and must not be used for real emergency decisions.
        """
    )
'''
python -m pip install plotly
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from io import BytesIO, StringIO

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score
)


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Flood Risk Analytics",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# 2. CUSTOM CSS
# ==================================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #eaf6ff,
        #e8fff5,
        #f0f4ff
    );
}

/* Main text */
.stApp p,
.stApp label,
.stApp li,
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4 {
    color: #17324d;
}

/* Main title */
.main-title {
    font-size: 42px;
    font-weight: 900;
    color: #064663;
    text-align: center;
    padding: 20px;
}

.subtitle {
    text-align: center;
    color: #087e8b;
    font-size: 18px;
    font-weight: 600;
    margin-bottom: 30px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #063b55,
        #087e8b
    );
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: white !important;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 14px;
    border-left: 5px solid #00a896;
    box-shadow: 0 4px 12px rgba(0,0,0,0.08);
}

div[data-testid="stMetric"] label {
    color: #526b7c !important;
}

div[data-testid="stMetricValue"] {
    color: #064663 !important;
}

/* Custom cards */
.metric-card {
    padding: 22px;
    border-radius: 15px;
    text-align: center;
    color: white !important;
    box-shadow: 0 5px 15px rgba(0,0,0,0.12);
    margin-bottom: 10px;
}

.metric-card h1,
.metric-card h3,
.metric-card p {
    color: white !important;
}

.card-blue {
    background: linear-gradient(135deg, #087e8b, #00a896);
}

.card-red {
    background: linear-gradient(135deg, #ef4444, #f97316);
}

.card-green {
    background: linear-gradient(135deg, #059669, #34d399);
}

.card-purple {
    background: linear-gradient(135deg, #6d28d9, #a78bfa);
}

/* Buttons */
.stButton > button {
    background: linear-gradient(90deg, #087e8b, #00a896);
    color: white !important;
    border: none;
    border-radius: 10px;
    font-weight: bold;
    padding: 10px 20px;
}

.stButton > button p {
    color: white !important;
}

.stButton > button:hover {
    background: #064663;
}

/* Tabs */
button[data-baseweb="tab"] {
    color: #064663 !important;
    font-weight: bold;
}

/* Input fields */
.stTextInput input,
.stNumberInput input {
    color: #17324d !important;
    background: white !important;
}

/* Footer */
.footer {
    background: linear-gradient(90deg, #063b55, #087e8b);
    color: white !important;
    padding: 22px;
    border-radius: 15px;
    text-align: center;
}

.footer h3,
.footer p {
    color: white !important;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. CONSTANTS
# ==================================================

FEATURES = [
    "rain",
    "temperature",
    "pressure",
    "wind_speed"
]

TARGET = "FLOOD_RISK"


# ==================================================
# 4. HEADER
# ==================================================

st.markdown(
    '<div class="main-title">🌊 FLOOD RISK ANALYTICS</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Smart Environmental Data Analysis & Flood Risk Prediction'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ==================================================
# 5. HELPER FUNCTIONS
# ==================================================

def clean_data(df):

    required = FEATURES + [TARGET]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            "Missing required columns: " + ", ".join(missing)
        )

    data = df[required].copy()

    for col in required:
        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

    data = data.drop_duplicates()
    data = data.dropna(subset=[TARGET])

    data = data[data[TARGET].isin([0, 1])]

    data = data[
        (data["rain"] >= 0) &
        (data["wind_speed"] >= 0)
    ]

    data[TARGET] = data[TARGET].astype(int)

    data = data.dropna(
        subset=FEATURES,
        how="all"
    )

    if data.empty:
        raise ValueError("No valid records found.")

    if data[TARGET].nunique() != 2:
        raise ValueError(
            "FLOOD_RISK must contain both 0 and 1."
        )

    if data[TARGET].value_counts().min() < 2:
        raise ValueError(
            "At least two records of each target class are required."
        )

    return data


def download_csv(data):
    return data.to_csv(index=False).encode("utf-8")


def make_card(title, value, card_class, emoji):

    st.markdown(f"""
    <div class="metric-card {card_class}">
        <h3>{emoji} {title}</h3>
        <h1>{value}</h1>
    </div>
    """, unsafe_allow_html=True)


# ==================================================
# 6. TRAIN MACHINE LEARNING MODELS
# ==================================================

@st.cache_resource
def train_models(data_json):

    data = pd.read_json(StringIO(data_json))

    X = data[FEATURES]
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    models = {

        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=200,
                max_depth=8,
                class_weight="balanced",
                random_state=42
            ))
        ]),

        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=1500,
                class_weight="balanced",
                random_state=42
            ))
        ])

    }

    results = {}

    for name, model in models.items():

        model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_test)[:, 1]

        predictions = (
            probabilities >= 0.5
        ).astype(int)

        results[name] = {
            "model": model,
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "f1": f1_score(
                y_test, predictions, zero_division=0
            ),
            "roc_auc": roc_auc_score(y_test, probabilities),
            "y_test": y_test,
            "probabilities": probabilities,
            "feature_importance": (
                model.named_steps["model"].feature_importances_
                if name == "Random Forest"
                else np.abs(model.named_steps["model"].coef_[0])
            )
        }

    return results


# ==================================================
# 7. SIDEBAR
# ==================================================

st.sidebar.title("🌊 Flood Analytics")

st.sidebar.markdown("### 📁 Upload Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Choose your flood CSV file",
    type=["csv"]
)

st.sidebar.divider()

st.sidebar.markdown("### Project Modules")
st.sidebar.write("📊 Data Analysis")
st.sidebar.write("🌧️ Flood Monitoring")
st.sidebar.write("🤖 Machine Learning")
st.sidebar.write("📈 Model Evaluation")

st.sidebar.divider()

st.sidebar.caption(
    "Flood Risk Prediction Project"
)


# ==================================================
# 8. CSV UPLOAD
# ==================================================

if uploaded_file is None:

    st.info(
        "👈 Upload your flood dataset using the sidebar "
        "to start the analysis."
    )

    st.subheader("✨ What can this application do?")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        ### 📊 Data Analysis

        - CSV preview
        - Missing values
        - Statistical summary
        - Data filtering
        """)

    with col2:
        st.markdown("""
        ### 🌧️ Visualization

        - Rainfall charts
        - Flood distribution
        - Correlation heatmap
        - Weather analysis
        """)

    with col3:
        st.markdown("""
        ### 🤖 Prediction

        - Random Forest
        - Logistic Regression
        - Individual prediction
        - Batch prediction
        """)

    st.stop()


# ==================================================
# 9. LOAD DATASET
# ==================================================

try:

    original_df = pd.read_csv(
        BytesIO(uploaded_file.getvalue())
    )

    df = clean_data(original_df)

    results = train_models(
        df.to_json(orient="records")
    )

except Exception as error:

    st.error(f"❌ Error: {error}")
    st.stop()


# ==================================================
# 10. MODEL SETTINGS
# ==================================================

st.sidebar.divider()

selected_model = st.sidebar.selectbox(
    "🤖 Select ML Model",
    list(results.keys())
)

threshold = st.sidebar.slider(
    "Prediction Threshold",
    min_value=0.05,
    max_value=0.95,
    value=0.50,
    step=0.05
)


# ==================================================
# 11. NAVIGATION TABS
# ==================================================

tabs = st.tabs([
    "🏠 Dashboard",
    "📊 Data Analysis",
    "🌧️ Flood Analysis",
    "🔍 Data Explorer",
    "🤖 Prediction",
    "📦 Batch Prediction",
    "📈 Model Performance",
    "🧹 Data Cleaning"
])


# ==================================================
# TAB 1: DASHBOARD
# ==================================================

with tabs[0]:

    st.header("📊 Dashboard Overview")

    total = len(df)
    flood_count = int((df[TARGET] == 1).sum())
    safe_count = int((df[TARGET] == 0).sum())
    missing_count = int(original_df.isnull().sum().sum())

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        make_card("Total Records", total, "card-blue", "📁")

    with c2:
        make_card("Flood Records", flood_count, "card-red", "🌊")

    with c3:
        make_card("No Flood Records", safe_count, "card-green", "☀️")

    with c4:
        make_card("Missing Values", missing_count, "card-purple", "📊")

    st.write("")

    col1, col2 = st.columns(2)

    flood_data = pd.DataFrame({
        "Status": ["Flood", "No Flood"],
        "Records": [flood_count, safe_count]
    })

    with col1:

        fig = px.pie(
            flood_data,
            names="Status",
            values="Records",
            hole=0.55,
            color="Status",
            color_discrete_map={
                "Flood": "#ef4444",
                "No Flood": "#10b981"
            },
            title="Flood Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        fig = px.bar(
            flood_data,
            x="Status",
            y="Records",
            color="Status",
            color_discrete_map={
                "Flood": "#ef4444",
                "No Flood": "#10b981"
            },
            title="Flood Record Comparison"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("🌧️ Rainfall Distribution")

    fig = px.histogram(
        df,
        x="rain",
        color="FLOOD_RISK",
        nbins=25,
        barmode="overlay",
        opacity=0.75,
        color_discrete_map={
            0: "#0ea5e9",
            1: "#ef4444"
        },
        title="Rainfall by Flood Status"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("📋 Recent Dataset Records")

    st.dataframe(
        original_df.head(10),
        use_container_width=True
    )


# ==================================================
# TAB 2: DATA ANALYSIS
# ==================================================

with tabs[1]:

    st.header("📊 Complete Data Analysis")

    st.subheader("Statistical Summary")

    st.dataframe(
        df.describe().round(2),
        use_container_width=True
    )

    st.subheader("Feature Analysis")

    selected_feature = st.selectbox(
        "Select a feature",
        FEATURES
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Minimum",
        round(df[selected_feature].min(), 2)
    )

    c2.metric(
        "Maximum",
        round(df[selected_feature].max(), 2)
    )

    c3.metric(
        "Average",
        round(df[selected_feature].mean(), 2)
    )

    fig = px.box(
        df,
        x="FLOOD_RISK",
        y=selected_feature,
        color="FLOOD_RISK",
        color_discrete_map={
            0: "#0ea5e9",
            1: "#ef4444"
        },
        title=f"{selected_feature} by Flood Status"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("🔥 Correlation Heatmap")

    correlation = df.corr(numeric_only=True)

    fig = px.imshow(
        correlation,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Feature Correlation Heatmap"
    )

    st.plotly_chart(fig, use_container_width=True)


# ==================================================
# TAB 3: FLOOD ANALYSIS
# ==================================================

with tabs[2]:

    st.header("🌧️ Flood and Weather Analysis")

    st.markdown("""
    Explore the relationship between environmental
    conditions and historical flood records.
    """)

    col1, col2 = st.columns(2)

    with col1:

        fig = px.histogram(
            df,
            x="temperature",
            color="FLOOD_RISK",
            nbins=25,
            barmode="overlay",
            color_discrete_map={
                0: "#06b6d4",
                1: "#f97316"
            },
            title="Temperature Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        fig = px.histogram(
            df,
            x="wind_speed",
            color="FLOOD_RISK",
            nbins=25,
            barmode="overlay",
            color_discrete_map={
                0: "#06b6d4",
                1: "#f97316"
            },
            title="Wind Speed Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Rainfall vs Pressure")

    fig = px.scatter(
        df,
        x="rain",
        y="pressure",
        color="FLOOD_RISK",
        size="wind_speed",
        hover_data=["temperature"],
        color_discrete_map={
            0: "#0ea5e9",
            1: "#ef4444"
        },
        title="Rainfall and Pressure Relationship"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "These charts show patterns in historical data. "
        "They do not prove that a particular weather variable "
        "causes flooding."
    )


# ==================================================
# TAB 4: DATA EXPLORER
# ==================================================

with tabs[3]:

    st.header("🔍 Explore Your Dataset")

    search = st.text_input(
        "Search for any value"
    )

    filtered_df = original_df.copy()

    if search:

        mask = filtered_df.astype(str).apply(
            lambda column: column.str.contains(
                search,
                case=False,
                na=False,
                regex=False
            )
        )

        filtered_df = filtered_df[mask.any(axis=1)]

    status = st.selectbox(
        "Filter by flood status",
        ["All", "Flood", "No Flood"]
    )

    if TARGET in filtered_df.columns:

        target_values = pd.to_numeric(
            filtered_df[TARGET],
            errors="coerce"
        )

        if status == "Flood":
            filtered_df = filtered_df[target_values == 1]

        elif status == "No Flood":
            filtered_df = filtered_df[target_values == 0]

    st.write(f"Matching records: {len(filtered_df)}")

    st.dataframe(
        filtered_df,
        use_container_width=True
    )

    st.download_button(
        "⬇️ Download Filtered CSV",
        download_csv(filtered_df),
        "filtered_flood_data.csv",
        "text/csv"
    )


# ==================================================
# TAB 5: INDIVIDUAL PREDICTION
# ==================================================

with tabs[4]:

    st.header("🤖 Flood Risk Prediction")

    st.write(
        "Enter environmental values to estimate flood risk."
    )

    c1, c2 = st.columns(2)

    with c1:

        rain = st.number_input(
            "🌧️ Rainfall",
            min_value=0.0,
            value=float(df["rain"].median())
        )

        temperature = st.number_input(
            "🌡️ Temperature",
            value=float(df["temperature"].median())
        )

    with c2:

        pressure = st.number_input(
            "🌤️ Pressure",
            value=float(df["pressure"].median())
        )

        wind_speed = st.number_input(
            "💨 Wind Speed",
            min_value=0.0,
            value=float(df["wind_speed"].median())
        )

    input_data = pd.DataFrame([{
        "rain": rain,
        "temperature": temperature,
        "pressure": pressure,
        "wind_speed": wind_speed
    }])

    outside = [
        feature
        for feature in FEATURES
        if (
            input_data.iloc[0][feature] < df[feature].min()
            or input_data.iloc[0][feature] > df[feature].max()
        )
    ]

    if outside:
        st.warning(
            "Values outside training-data range: "
            + ", ".join(outside)
        )

    if st.button("🌊 ANALYZE FLOOD RISK"):

        model = results[selected_model]["model"]

        probability = model.predict_proba(
            input_data[FEATURES]
        )[0][1]

        prediction = int(probability >= threshold)

        st.subheader("Prediction Result")

        c1, c2 = st.columns(2)

        c1.metric(
            "Estimated Flood Probability",
            f"{probability * 100:.2f}%"
        )

        if prediction == 1:
            c2.error("⚠️ FLOOD RISK FLAGGED")
        else:
            c2.success("✅ NO FLOOD RISK FLAGGED")

        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=probability * 100,
                title={"text": "Estimated Flood Probability"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#ef4444"},
                    "steps": [
                        {"range": [0, 30], "color": "#bbf7d0"},
                        {"range": [30, 60], "color": "#fde68a"},
                        {"range": [60, 100], "color": "#fecaca"}
                    ]
                }
            )
        )

        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            f"Model: {selected_model} | Threshold: {threshold:.0%}"
        )

        st.warning(
            "Educational model estimate only. "
            "This is not an official flood warning."
        )


# ==================================================
# TAB 6: BATCH PREDICTION
# ==================================================

with tabs[5]:

    st.header("📦 Batch Flood Prediction")

    st.write(
        "Upload a CSV file containing the four environmental "
        "input columns to predict multiple records."
    )

    template = pd.DataFrame([{
        feature: float(df[feature].median())
        for feature in FEATURES
    }])

    st.download_button(
        "⬇️ Download CSV Template",
        download_csv(template),
        "flood_template.csv",
        "text/csv"
    )

    batch_file = st.file_uploader(
        "Upload batch CSV",
        type=["csv"],
        key="batch_upload"
    )

    if batch_file is not None:

        batch_df = pd.read_csv(batch_file)

        missing = [
            col for col in FEATURES
            if col not in batch_df.columns
        ]

        if missing:

            st.error(
                "Missing columns: " + ", ".join(missing)
            )

        else:

            batch_df[FEATURES] = batch_df[FEATURES].apply(
                pd.to_numeric,
                errors="coerce"
            )

            valid = (
                batch_df[FEATURES].notna().any(axis=1)
                & (
                    batch_df["rain"].isna()
                    | (batch_df["rain"] >= 0)
                )
                & (
                    batch_df["wind_speed"].isna()
                    | (batch_df["wind_speed"] >= 0)
                )
            )

            invalid_count = int((~valid).sum())

            valid_df = batch_df.loc[valid].copy()

            if invalid_count:
                st.warning(
                    f"{invalid_count} invalid rows were skipped."
                )

            if valid_df.empty:

                st.error("No valid records found.")

            else:

                model = results[selected_model]["model"]

                probabilities = model.predict_proba(
                    valid_df[FEATURES]
                )[:, 1]

                valid_df["Flood_Probability"] = probabilities

                valid_df["Prediction"] = np.where(
                    probabilities >= threshold,
                    "Flood Risk",
                    "No Flood Risk"
                )

                st.subheader("Prediction Results")

                c1, c2 = st.columns(2)

                c1.metric(
                    "Total Predictions",
                    len(valid_df)
                )

                c2.metric(
                    "Flood Risk Records",
                    int(
                        (
                            valid_df["Prediction"] == "Flood Risk"
                        ).sum()
                    )
                )

                st.dataframe(
                    valid_df,
                    use_container_width=True
                )

                fig = px.histogram(
                    valid_df,
                    x="Flood_Probability",
                    color="Prediction",
                    nbins=20,
                    title="Batch Prediction Probability Distribution"
                )

                st.plotly_chart(fig, use_container_width=True)

                st.download_button(
                    "⬇️ Download Prediction Results",
                    download_csv(valid_df),
                    "flood_predictions.csv",
                    "text/csv"
                )


# ==================================================
# TAB 7: MODEL PERFORMANCE
# ==================================================

with tabs[6]:

    st.header("📈 Machine Learning Performance")

    performance = pd.DataFrame({

        name: {
            "Accuracy": result["accuracy"],
            "Precision": result["precision"],
            "Recall": result["recall"],
            "F1 Score": result["f1"],
            "ROC AUC": result["roc_auc"]
        }

        for name, result in results.items()

    }).T

    st.subheader("Model Comparison")

    st.dataframe(
        performance.round(3),
        use_container_width=True
    )

    fig = px.bar(
        performance.reset_index(),
        x="index",
        y=[
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC AUC"
        ],
        barmode="group",
        title="Machine Learning Model Comparison",
        color_discrete_sequence=px.colors.qualitative.Bold
    )

    st.plotly_chart(fig, use_container_width=True)

    selected_result = results[selected_model]

    threshold_predictions = (
        selected_result["probabilities"] >= threshold
    ).astype(int)

    st.subheader("Confusion Matrix")

    matrix = confusion_matrix(
        selected_result["y_test"],
        threshold_predictions,
        labels=[0, 1]
    )

    fig = px.imshow(
        matrix,
        text_auto=True,
        x=["No Flood", "Flood"],
        y=["No Flood", "Flood"],
        color_continuous_scale="Blues",
        labels={
            "x": "Predicted",
            "y": "Actual",
            "color": "Records"
        },
        title=f"{selected_model} Confusion Matrix"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Feature Importance")

    importance = pd.DataFrame({
        "Feature": FEATURES,
        "Importance": selected_result["feature_importance"]
    }).sort_values(
        "Importance",
        ascending=True
    )

    fig = px.bar(
        importance,
        x="Importance",
        y="Feature",
        orientation="h",
        color="Importance",
        color_continuous_scale="Tealgrn",
        title="Feature Importance / Coefficient Magnitude"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "Model comparison metrics use a 0.5 threshold. "
        "The confusion matrix uses the selected threshold. "
        "For Logistic Regression, feature values represent "
        "absolute coefficient magnitudes."
    )


# ==================================================
# TAB 8: DATA CLEANING
# ==================================================

with tabs[7]:

    st.header("🧹 Dataset Cleaning Studio")

    st.subheader("Missing Value Analysis")

    missing = original_df.isnull().sum()

    missing_df = pd.DataFrame({
        "Column": missing.index,
        "Missing Values": missing.values,
        "Missing Percentage": (
            original_df.isnull().mean().values * 100
        ).round(2)
    })

    st.dataframe(
        missing_df,
        use_container_width=True
    )

    st.subheader("Duplicate Records")

    st.metric(
        "Duplicate Rows",
        int(original_df.duplicated().sum())
    )

    st.subheader("Cleaned Training Dataset")

    st.write(
        "The training dataset excludes duplicate rows, "
        "invalid target values and negative rainfall or wind speed. "
        "Missing feature values are handled using median imputation."
    )

    st.dataframe(
        df,
        use_container_width=True
    )

    st.download_button(
        "⬇️ Download Cleaned Dataset",
        download_csv(df),
        "cleaned_flood_data.csv",
        "text/csv"
    )


# ==================================================
# 12. FOOTER
# ==================================================

st.divider()

st.markdown("""
<div class="footer">
    <h3>🌊 Flood Risk Analytics Dashboard</h3>
    <p>Built using Python | Streamlit | Pandas | Plotly | Scikit-learn</p>
    <p>Educational project - Not an official flood warning system.</p>
</div>
""", unsafe_allow_html=True)
