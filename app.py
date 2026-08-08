import time

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# ----------------------------------------------------------------------------
# Page config
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Iris Species Classifier", page_icon="🌸", layout="wide")

FEATURES = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]

# Dark-theme palette — shared between CSS and matplotlib/seaborn so charts
# actually blend into the page instead of sitting on a mismatched white box.
BG = "#0E1117"
PANEL = "#1A1D27"
GRID = "#2A2E3A"
TEXT = "#E6E6E6"
MUTED = "#9CA3AF"
ACCENT = "#8B5CF6"

SPECIES_COLORS = {
    "Iris-setosa": "#60A5FA",     
    "Iris-versicolor": "#FBBF24",  
    "Iris-virginica": "#34D399",   
}

# ----------------------------------------------------------------------------
# Hero CSS
# ----------------------------------------------------------------------------
st.markdown(
    f"""
    <style>
        .block-container {{ padding-top: 2rem; padding-bottom: 2rem; }}

        .hero {{
            background: linear-gradient(135deg, #1A1D27 0%, #241B3A 60%, #1A1D27 100%);
            border: 1px solid {GRID};
            border-radius: 16px;
            padding: 2.2rem 2.5rem;
            margin-bottom: 1.8rem;
        }}
        .hero h1 {{
            font-size: 2.1rem;
            font-weight: 700;
            margin: 0 0 0.35rem 0;
            background: linear-gradient(90deg, #C4B5FD, #93C5FD);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}
        .hero p {{
            color: {MUTED};
            font-size: 1.0rem;
            margin: 0;
        }}

        div[data-testid="stMetric"] {{
            background: {PANEL};
            border: 1px solid {GRID};
            border-radius: 12px;
            padding: 0.9rem 1rem;
        }}
        div[data-testid="stMetricLabel"] {{ color: {MUTED}; }}

        .result-card {{
            background: {PANEL};
            border: 1px solid {GRID};
            border-left: 4px solid {ACCENT};
            border-radius: 12px;
            padding: 1.2rem 1.4rem;
            margin-top: 0.6rem;
        }}
        .result-species {{
            font-size: 1.5rem;
            font-weight: 700;
            color: #C4B5FD;
            margin-bottom: 0.2rem;
        }}
        .result-sub {{
            color: {MUTED};
            font-size: 0.9rem;
        }}

        .neighbor-row {{
            display: flex;
            justify-content: space-between;
            padding: 0.4rem 0;
            border-bottom: 1px solid {GRID};
            font-size: 0.88rem;
        }}
    </style>

    <div class="hero">
        <h1>🌸 Iris Species Classifier</h1>
        <p>K-Nearest Neighbors model trained on the classic Iris dataset — predicts species from sepal and petal measurements, live.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Data + model 
# ----------------------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("Iris.csv")
    df = df.drop(columns=["Id"])
    return df


@st.cache_resource
def train_model(df):
    X = df[FEATURES]
    y = df["Species"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = KNeighborsClassifier(n_neighbors=3)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_pred)
    cv_scores = cross_val_score(model, X, y, cv=5)
    cm = confusion_matrix(y_test, y_pred, labels=model.classes_)

    return {
        "model": model,
        "X_train": X_train,
        "y_train": y_train,
        "test_accuracy": test_accuracy,
        "cv_mean": cv_scores.mean(),
        "cv_std": cv_scores.std(),
        "confusion_matrix": cm,
        "classes": model.classes_,
    }


def style_dark_axes(ax, fig):
    """Apply the app's dark palette to a matplotlib figure/axes so charts
    blend into the page instead of showing up as a white box."""
    fig.patch.set_facecolor(PANEL)
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=TEXT, labelsize=8)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.grid(color=GRID, linewidth=0.6, alpha=0.6)


df = load_data()
results = train_model(df)
model = results["model"]

# ----------------------------------------------------------------------------
# Dataset overview metrics
# ----------------------------------------------------------------------------
m1, m2, m3, m4 = st.columns(4)
m1.metric("Samples", len(df))
m2.metric("Species", df["Species"].nunique())
m3.metric("Test Accuracy", f"{results['test_accuracy']*100:.1f}%")
m4.metric("CV Accuracy (5-fold)", f"{results['cv_mean']*100:.1f}%", f"± {results['cv_std']*100:.1f}%")

st.divider()

# ----------------------------------------------------------------------------
# Two-column layout: dataset view | prediction
# ----------------------------------------------------------------------------
left, right = st.columns([1, 1], gap="large")

with left:
    st.subheader("📋 Dataset")
    st.dataframe(df, height=250, use_container_width=True)

    st.markdown("<div style='margin-top: 2.2rem;'></div>", unsafe_allow_html=True)

    st.subheader("📊 Numerical Summary")
    st.dataframe(df[FEATURES].describe().round(2), use_container_width=True)

with right:
    st.subheader("🔮 Predict a Species")
    st.write("Enter measurements (in cm) and click Predict.")

    c1, c2 = st.columns(2)
    with c1:
        sepal_length = st.number_input(
            "Sepal Length", min_value=0.0, max_value=15.0, value=5.8, step=0.1
        )
        petal_length = st.number_input(
            "Petal Length", min_value=0.0, max_value=15.0, value=3.7, step=0.1
        )
    with c2:
        sepal_width = st.number_input(
            "Sepal Width", min_value=0.0, max_value=15.0, value=3.0, step=0.1
        )
        petal_width = st.number_input(
            "Petal Width", min_value=0.0, max_value=15.0, value=1.1, step=0.1
        )

    predict_clicked = st.button("Predict", type="primary", use_container_width=True)

    user_point = None
    if predict_clicked:
        input_df = pd.DataFrame(
            [[sepal_length, sepal_width, petal_length, petal_width]], columns=FEATURES
        )

        # --- timed prediction ---
        start = time.perf_counter()
        prediction = model.predict(input_df)[0]
        probabilities = model.predict_proba(input_df)[0]
        elapsed_ms = (time.perf_counter() - start) * 1000

        # --- nearest neighbors that produced the vote (explainability) ---
        distances, indices = model.kneighbors(input_df, n_neighbors=3)
        neighbor_species = results["y_train"].iloc[indices[0]].values
        neighbor_dist = distances[0]

        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-species">{prediction}</div>
                <div class="result-sub">Predicted in {elapsed_ms:.2f} ms · based on its 3 nearest neighbors in the training set</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("**Nearest neighbors (what the model voted on):**")
        neighbor_html = ""
        for sp, d in zip(neighbor_species, neighbor_dist):
            color = SPECIES_COLORS.get(sp, TEXT)
            neighbor_html += (
                f'<div class="neighbor-row">'
                f'<span style="color:{color}; font-weight:600;">{sp}</span>'
                f'<span style="color:{MUTED};">distance = {d:.3f}</span>'
                f"</div>"
            )
        st.markdown(neighbor_html, unsafe_allow_html=True)

        prob_df = pd.DataFrame(
            {"Species": model.classes_, "Probability": probabilities}
        ).set_index("Species")

        fig, ax = plt.subplots(figsize=(4, 2.4))
        bars = ax.barh(
            prob_df.index, prob_df["Probability"],
            color=[SPECIES_COLORS.get(s, ACCENT) for s in prob_df.index],
        )
        ax.set_xlim(0, 1)
        ax.set_xlabel("Vote share among 3 nearest neighbors")
        style_dark_axes(ax, fig)
        for bar, val in zip(bars, prob_df["Probability"]):
            ax.text(
                min(val + 0.03, 0.93), bar.get_y() + bar.get_height() / 2,
                f"{val*100:.0f}%", va="center", color=TEXT, fontsize=8,
            )
        st.pyplot(fig, use_container_width=True)

        user_point = (petal_length, petal_width, prediction)

st.divider()

# ----------------------------------------------------------------------------
# Analytics dashboard
# ----------------------------------------------------------------------------
st.subheader("📈 Analytics Dashboard")

sns.set_theme(style="darkgrid", rc={
    "axes.facecolor": PANEL,
    "figure.facecolor": PANEL,
    "grid.color": GRID,
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT,
    "ytick.color": TEXT,
})

a1, a2, a3 = st.columns(3)

with a1:
    st.markdown("**Petal Length vs Petal Width**")
    fig, ax = plt.subplots(figsize=(4, 3.2))
    sns.scatterplot(
        data=df, x="PetalLengthCm", y="PetalWidthCm", hue="Species",
        palette=SPECIES_COLORS, ax=ax, s=35, alpha=0.85, edgecolor="none",
    )
    if user_point is not None:
        ax.scatter(
            user_point[0], user_point[1], color="white", marker="X", s=150,
            edgecolor=ACCENT, linewidth=1.5, label="Your input", zorder=5,
        )
    style_dark_axes(ax, fig)
    legend = ax.legend(fontsize=7, facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT)
    st.pyplot(fig, use_container_width=True)

with a2:
    st.markdown("**Feature Distributions**")
    fig, ax = plt.subplots(figsize=(4, 3.2))
    melted = df.melt(id_vars="Species", value_vars=FEATURES)
    sns.boxplot(
        data=melted, x="variable", y="value", ax=ax,
        palette=[ACCENT] * len(FEATURES), fliersize=2,
    )
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right", fontsize=7)
    ax.set_xlabel("")
    ax.set_ylabel("cm")
    style_dark_axes(ax, fig)
    st.pyplot(fig, use_container_width=True)

with a3:
    st.markdown("**Confusion Matrix (test set)**")
    fig, ax = plt.subplots(figsize=(4, 3.2))
    sns.heatmap(
        results["confusion_matrix"], annot=True, fmt="d", cmap="mako",
        xticklabels=results["classes"], yticklabels=results["classes"], ax=ax,
        cbar=False, annot_kws={"color": TEXT, "fontsize": 9},
        linewidths=0.5, linecolor=GRID,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=7, color=TEXT)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=7, color=TEXT)
    style_dark_axes(ax, fig)
    st.pyplot(fig, use_container_width=True)

st.divider()
st.caption("Built with scikit-learn (KNN, k=3) + Streamlit · Dataset: Iris (150 samples, 3 species)")