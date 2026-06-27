# End-to-End Credit Risk Modeling Platform

This repository contains an end-to-end data science portfolio project focused on **Credit Risk Scoring**. It simulates a real-world machine learning pipeline for a lending institution, encompassing data engineering, advanced machine learning, automated testing, and a stakeholder-facing dashboard.

## 🚀 Key Features & Methodologies

1. **Data Engineering (DuckDB)**
   - Utilizes DuckDB to execute highly optimized OLAP SQL queries directly in Python.
   - Cleanses, aggregates, and joins multiple massive relational datasets (bureau history, previous applications) into a single master Parquet file.

2. **Machine Learning (Scikit-Learn & LightGBM)**
   - **Baseline Model:** Implements a robust `scikit-learn` pipeline with automated imputation, One-Hot Encoding, and a balanced Logistic Regression model.
   - **SOTA Model:** Trains an advanced **LightGBM** classifier that inherently handles histogram-based parameter binning and missing values.
   - The LightGBM model outperformed the baseline Logistic Regression model by **+0.0105 AUC points** (0.7579 vs 0.7473).

3. **Automated Testing (Pytest)**
   - Includes unit tests to validate SQL query logic and verify that the Machine Learning model artifact correctly maps edge-case pandas data types during real-time inference.

4. **Interactive Dashboard (Streamlit)**
   - A multi-page web application acting as a Credit Risk Platform.
   - **Model Performance:** Visualizes LightGBM feature importances and metrics.
   - **Interactive Scorer:** Allows stakeholders to select a customer, simulate an inference request, and output a Probability of Default and a FICO-style Credit Risk Score.

## 🛠️ Tech Stack
- **Python 3**
- **Data Processing:** DuckDB, Pandas, Numpy
- **Machine Learning:** LightGBM, Scikit-Learn
- **Dashboard:** Streamlit
- **Testing:** Pytest

## 💻 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd Project3
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   .\.venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Add Raw Data:**
   - Download the [Home Credit Default Risk dataset from Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/data).
   - Extract the CSVs into the `data/raw/` folder.

5. **Run the Data Pipeline & ML Training:**
   ```bash
   python src/data/make_dataset.py
   python src/models/train_model.py
   ```

6. **Launch the Dashboard:**
   ```bash
   streamlit run app.py
   ```

## 🧪 Running Tests
To run the unit tests, execute:
```bash
pytest tests/ -v
```
