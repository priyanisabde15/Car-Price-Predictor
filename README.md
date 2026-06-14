# Car Market Intelligence Dashboard with Price Prediction

A professional, end-to-end data science and machine learning project that analyzes used-car market trends and predicts selling prices. This project is built as part of the InternPE Internship (Week 2).

---

## 📌 Project Overview
This repository contains a complete, internship-level analytics dashboard and price prediction engine. By leveraging the **CarDekho Vehicle Dataset**, the project performs extensive data preprocessing, generates exploratory visualizations (a 6-chart dashboard), extracts key market insights, trains and evaluates predictive models (Linear Regression vs. Random Forest Regressor), and ranks features by their impact on vehicle valuation.

---

## 🗂️ File Directory
All files are organized as follows:
*   [car_market_intelligence_dashboard.py]
*   [car_market_intelligence_dashboard.ipynb]
*   [PROJECT_DOCUMENTATION.md]
*   [PROJECT_SUMMARY.md]
*   [requirements.txt]
*   [car_data.csv]

---

## 🛠️ Installation & Setup
1.  **Clone or Open the Workspace:**
    Ensure you are in the project folder:
    ```bash
    c:\Professional docs\InternPE Internship\Task 2 Car Price Predictor
    ```
2.  **Install Dependencies:**
    Install all required python libraries via pip:
    ```bash
    pip install -r requirements.txt
    ```

---

## 🚀 Execution Instructions
### Running the Script
Run the main script to execute the preprocessing, visualize market trends, evaluate regression models, and launch the interactive price predictor:
```bash
python car_market_intelligence_dashboard.py
```
*When prompted, type `y` to launch the interactive command-line interface to enter custom vehicle specs and get instant price estimates.*

### Running the Jupyter Notebook
Start the Jupyter Notebook server to view inline charts, markdown details, and structured code blocks:
```bash
jupyter notebook car_market_intelligence_dashboard.ipynb
```

---

## 📊 Summary of Results
*   **Total Cars Analyzed:** 301
*   **Average Selling Resale Price:** 4.66 Lakhs
*   **Best Performing Model:** Random Forest Regressor ($R^2$ = **0.9621**, RMSE = **0.9342 Lakhs**)
*   **Top Pricing Factor:** Present Ex-Showroom Price (accounts for **88.29%** of model decisions)
*   **Best Value-Retaining Fuel Type:** Diesel (retains **67.96%** of showroom value on average)
