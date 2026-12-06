# 🏏 IPL Intelligence

**An Interactive IPL Analytics & Machine Learning Platform**

IPL Intelligence is a Python-based analytics application built using Streamlit. It combines historical IPL data analysis, interactive visualizations, and machine learning models to explore cricket performance and predict match outcomes.

## 🚀 Features

The application contains six interactive modules:

1. **Dashboard** – Overall IPL statistics and key insights.
2. **Team Analytics** – Team performance and comparative statistics.
3. **Venue Analytics** – Venue-wise match analysis.
4. **Player Analytics** – Individual player performance.
5. **Score Predictor** – Predicts the expected final innings score.
6. **Win Predictor** – Estimates match-winning probability.

## 🧠 Machine Learning Models

**Score Prediction**
- Linear Regression
- Random Forest
- Gradient Boosting

**Win Probability Prediction**
- Logistic Regression
- Random Forest
- Gradient Boosting

## 🛠️ Technology Stack

- Python
- Streamlit
- Pandas and NumPy
- Plotly
- Matplotlib and Seaborn
- Scikit-learn
- Joblib

## 📁 Project Structure

```text
IPL_Intelligence_Project/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── models/
│   ├── score_models.pkl
│   ├── win_models.pkl
│   └── model_features.pkl
└── data/
    ├── matches_clean.csv
    └── ipl_integrated_data.csv
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd IPL_Intelligence_Project
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment (Windows PowerShell)

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Add the datasets

The datasets are excluded from this repository because of their size.

Place these files inside the `data/` directory:

- `matches_clean.csv`
- `ipl_integrated_data.csv`

### 6. Run the application

```bash
streamlit run app.py
```

## 📦 Model Files

The `models/` directory contains:

- `score_models.pkl` – Score prediction models.
- `win_models.pkl` – Win probability models.
- `model_features.pkl` – Prediction feature configuration.

The project specifies Scikit-learn version 1.6.1 for compatibility with the saved models.

Only load model files from trusted sources.

## 📊 Data Availability

The datasets are not included in this repository. Users must obtain the required datasets separately and place them in the `data/` directory before running the application.

## 🔬 Future Scope

- Explainable AI and feature importance analysis
- Advanced model evaluation
- Improved prediction systems
- Advanced player performance analytics
- Public application deployment

## 📌 Project Status

The application includes six interactive modules, historical IPL analytics, and two machine learning prediction systems.

## 👨‍💻 Author

**Shivaa Kiran**

IPL Intelligence – Data Analytics & Machine Learning Project