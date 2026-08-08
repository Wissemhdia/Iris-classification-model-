<div align="center">

<img src="https://cdn.jsdelivr.net/gh/twitter/twemoji@14.0.2/assets/72x72/1fab4.png" width="110" alt="Iris plant icon"/>

# 🌸 Iris Species Classifier

### An Intelligent Dashboard for Iris Flower Classification
Built with Streamlit, Machine Learning & a Custom Dark UI

![Accuracy](https://img.shields.io/badge/CV%20Accuracy-96.7%25-brightgreen)
![Model](https://img.shields.io/badge/Model-KNN-blueviolet)
![UI](https://img.shields.io/badge/UI-Dark%20Theme-1a1d27)
![Status](https://img.shields.io/badge/Status-Complete-success)

</div>

---

An interactive Streamlit dashboard that classifies Iris flowers into one of three species — *Setosa*, *Versicolor*, or *Virginica* — from live sepal and petal measurements, using a K-Nearest Neighbors model.

Built as part of a Data Science internship project (Task 1: Iris Flower Classification).

---

## ✨ Features

- **Live prediction** — enter 4 measurements, get an instant species prediction with timing (ms)
- **Model explainability** — shows the 3 nearest training samples the prediction was based on, with their species and distance, instead of a raw confidence number
- **Dataset overview** — sample count, species count, and both single-split and 5-fold cross-validated accuracy, so the score isn't just a lucky train/test split
- **Analytics dashboard** — petal scatter plot (with your input plotted against the training data), feature distribution boxplots, and a confusion matrix
- **Dark theme UI** — custom CSS hero section and charts styled to match, built with Streamlit's native theming
- **Fast** — model is trained once offline and loaded from a cached `.pkl`, not retrained on every run

## 🛠️ Tech Stack

| Category       | Technology                          |
|-----------------|--------------------------------------|
| Frontend / App  | Streamlit                            |
| ML / Backend    | Python, scikit-learn, pandas, joblib |
| Visualization   | Matplotlib, Seaborn                  |

## 📊 Model

- **Algorithm:** K-Nearest Neighbors (`n_neighbors=3`)
- **Features:** Sepal Length, Sepal Width, Petal Length, Petal Width (cm)
- **Target:** Species (Setosa / Versicolor / Virginica)
- **Test accuracy:** 100% on the held-out 20% split
- **5-fold cross-validation accuracy:** ~96.7% (± 2.1%) — reported alongside the single-split number because Iris is a small, easily-separable dataset where a single split can land on a "lucky" 100%. Cross-validation gives a more honest picture of real-world performance.

## 📁 Project Structure

```
iris-classifier/
├── app.py               # Streamlit app — loads/trains the model and renders the UI
├── iris_model.pkl        # Trained model bundle (model + metrics + train split)
├── Iris.csv              # Dataset (150 samples, 3 species, 4 features)
├── requirements.txt
├── .gitignore
└── .streamlit/
    └── config.toml       # Dark theme configuration
```

## 🚀 Getting Started

**1. Clone the repo**
```bash
git clone <your-repo-link>
cd iris-classifier
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Run App** ✅
```bash
streamlit run app.py
```
If `streamlit` isn't recognized as a command (common on Windows), use:
```bash
python -m streamlit run app.py
```

**4. Open Browser**

Streamlit usually opens it for you automatically. If not, go to:
```
http://localhost:8501
```

A trained `iris_model.pkl` is already included, so the app loads instantly — if it's ever missing (e.g. deleted or excluded from a fork), `app.py` will automatically train a fresh one and save it on first run.

## 🧠 Notes on Approach

- The `Id` column from the raw dataset is dropped before training — it's just a row index and carries no biological signal. Including it risks the model learning spurious patterns from row order instead of actual measurements.
- Training and app logic live together in `app.py`, but are separated by `@st.cache_resource`: the model is trained (or loaded from `iris_model.pkl` if already saved) once per app lifetime, not on every interaction or page rerun — this is what keeps predictions instant.
- The "confidence" shown after a prediction reflects the actual vote share among the 3 nearest neighbors (KNN's real mechanism), alongside a list of those neighbors — this is more transparent than a single opaque percentage.

## 📄 License

This project is open source and available for learning purposes.
