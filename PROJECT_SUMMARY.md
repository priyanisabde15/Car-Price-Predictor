# Project Summary: Car Market Intelligence & Price Prediction

---

## 📊 Executive Dashboard Summary

### Key Performance Indicators (KPIs)
*   **Total Vehicles Analyzed**: `301`
*   **Average Selling Price**: `4.66 Lakhs`
*   **Average Original Showroom Price**: `7.63 Lakhs`
*   **Average Vehicle Age**: `4.37 Years` (relative to 2018)
*   **Average Odometer Reading**: `36,947 Kms`

---

## 🤖 Model Performance Comparison

We compared two regression algorithms for price prediction:

| Evaluation Metric | Linear Regression | Random Forest Regressor (Best) |
| :--- | :---: | :---: |
| **R² Score** (Variance Explained) | `0.8490` | **`0.9621`** |
| **MAE** (Average Absolute Error) | `1.216 Lakhs` | **`0.622 Lakhs`** |
| **RMSE** (Residual Std Dev) | `1.865 Lakhs` | **`0.934 Lakhs`** |

*The **Random Forest Regressor** is the best-performing model, demonstrating superior non-linear capture with a low MAE of ~62,000 rupees.*

---

## 🎯 Top Pricing Factors (Relative Importance)

The Random Forest model identified the following features as most influential:

1.  **Present Ex-Showroom Price** (`Present_Price`): **`88.29%`**
2.  **Vehicle Age** (`Vehicle_Age`): **`6.01%`**
3.  **Kilometers Driven** (`Kms_Driven`): **`3.62%`**
4.  **Transmission Type (Manual vs. Auto)**: **`1.04%`**
5.  **Fuel and Seller Type**: **`< 1.00%`** combined

---

## 💡 Key Market Findings

1.  **Original Value Anchor**: The resale price of a used car is heavily anchored to its original retail showroom price. High-end cars retain value in absolute numbers, while budget models remain cheap.
2.  **Transmission Premium**: Automatic cars command double the selling price of manual models, showing a massive premium for automatic transmission in urban centers.
3.  **Fuel Value Retention**: Diesel cars retain **`67.96%`** of their ex-showroom value, compared to Petrol (**`62.41%`**) and CNG (**`50.98%`**). Diesel vehicles represent the most stable resale asset.
4.  **Ownership Depreciation**: Resale value drops sharply with each subsequent owner. A single owner transfer drastically reduces buyer confidence and market valuation.
5.  **Odometer vs. Age**: Vehicle age has a much stronger correlation with price depreciation ($-0.236$) than odometer mileage ($-0.029$), meaning buyers prioritize vehicle age over mileage.
