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
