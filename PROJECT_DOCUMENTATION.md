# Project Documentation: Used Car Market Intelligence Dashboard

---

## ⚙️ 1. Data Preprocessing

Data preprocessing is the foundational step of any machine learning pipeline. It transforms raw, noisy data into a structured format that regression models can interpret mathematically.

### Preprocessing Importance
*   **Preventing Model Errors**: Machine learning algorithms expect structured numerical arrays. Categorical text values (like "Petrol" or "Manual") and missing data must be handled beforehand or the code will crash.
*   **Removing Scale Dominance**: Raw features have widely varying units. For instance, `Kms_Driven` is measured in tens of thousands, while `Owner` ranges from 0 to 3. Without scaling, optimization algorithms (like gradient descent in Linear Regression) will treat `Kms_Driven` as exponentially more important, distorting model coefficients.
*   **Evaluating Generalization**: Splitting the dataset ensures we have a separate, unseen "test set" to verify if the model has learned general patterns or has simply memorized (overfitted) the training set.

### Implemented Preprocessing Workflow
1.  **Dataset Inspection**: We verified that our dataset contains 301 records and 9 features: `Car_Name, Year, Selling_Price, Present_Price, Kms_Driven, Fuel_Type, Seller_Type, Transmission, Owner`.
2.  **Missing Value Handling**: Checked using `df.isnull().sum()`. The CarDekho dataset contains no missing values, but a robust pipeline was designed to automatically impute numerical columns using their *median* (resistant to outliers) and categorical columns with their *mode* (most frequent class) in case of noisy input.
3.  **Feature Engineering (Vehicle Age)**: Resale value is strongly tied to age rather than the raw calendar year. We engineered `Vehicle_Age` as:
    $$\text{Vehicle Age} = \max(\text{Year}) - \text{Year} = 2018 - \text{Year}$$
    The redundant column `Year` and identifier `Car_Name` were dropped.
4.  **Categorical Encoding**: Used dummy coding (One-Hot Encoding) to convert text columns into numeric indicators. We dropped the first category of each variable (multicollinearity prevention) resulting in:
    *   `Fuel_Type` $\rightarrow$ `Fuel_Type_Diesel` and `Fuel_Type_Petrol` (CNG as reference)
    *   `Seller_Type` $\rightarrow$ `Seller_Type_Individual` (Dealer as reference)
    *   `Transmission` $\rightarrow$ `Transmission_Manual` (Automatic as reference)
5.  **Train/Test Split**: We performed an **80/20 train/test split** (240 training instances, 61 test instances) using a fixed `random_state=42` to guarantee reproducibility.
6.  **Feature Scaling**: Applied `StandardScaler` to continuous features (`Present_Price`, `Kms_Driven`, `Vehicle_Age`) to standardize them to have a mean of $0$ and standard deviation of $1$:
    $$z = \frac{x - \mu}{\sigma}$$
    The scaler was fitted strictly on the *train set* and applied to both *train and test sets* to prevent data leakage.

---

## 📊 2. Market Analytics Dashboard

We generated and saved 6 key visualization charts to analyze used-car market dynamics:

1.  **Average Price by Fuel Type (`average_price_by_fuel.png`)**
    *   *Insight*: Diesel vehicles command a significantly higher average selling price (~10.27 Lakhs) compared to Petrol (~3.26 Lakhs) and CNG (~3.10 Lakhs) vehicles. This is driven by fuel economy expectations and larger vehicle types (SUVs/MUVs) utilizing Diesel.
2.  **Average Price by Transmission (`average_price_by_transmission.png`)**
    *   *Insight*: Automatic cars sell for an average of over double the price of Manual transmission cars. This demonstrates a strong premium for automatic convenience in urban markets.
3.  **Average Price by Owner Type (`average_price_by_owner.png`)**
    *   *Insight*: Cars with 0 previous owners retain the highest value. Resale values drop sharply as ownership transfers to subsequent owners, reflecting increased depreciation risk.
4.  **Selling Price vs Vehicle Age (`price_vs_vehicle_age.png`)**
    *   *Insight*: A scatter plot with a fitted regression line shows a clear, downward trend. Newer cars (0-2 years old) sell near their ex-showroom value, while cars older than 10 years depreciate close to scrap value.
5.  **Selling Price vs Kilometers Driven (`price_vs_kms_driven.png`)**
    *   *Insight*: Negative trendline showing that high mileage reduces resale value. However, the scatter is wider here, showing that present price and age exert more influence than odometer readings alone.
6.  **Correlation Heatmap (`correlation_heatmap.png`)**
    *   *Insight*: Correlation matrix of numerical features. Highlights a massive positive correlation ($+0.88$) between `Selling_Price` and `Present_Price`. It also shows a moderate negative correlation ($-0.24$) with `Vehicle_Age`.

---

## 💡 3. Market Insights Module

The analytics engine extracted the following findings from the used car market:
*   **Value Retention Winner**: Diesel cars retain value best, maintaining **67.96%** of their original ex-showroom price on average, compared to Petrol (**62.41%**) and CNG (**50.98%**).
*   **Age Depreciation**: The Pearson correlation between vehicle age and selling price is **-0.236**, confirming a steady, significant loss of value over time.
*   **Odometer Impact**: Mileage shows a weak overall linear correlation (**-0.029**) with selling price, indicating that high mileage affects value less than vehicle age and starting price.
*   **Primary Price Anchor**: Original ex-showroom price (`Present_Price`) is the single most influential pricing anchor, showing a strong linear relationship ($+0.88$).

---

## 🤖 4. Model Development & Evaluation

We trained two regression algorithms to predict used-car selling prices.

### 1. Linear Regression
A parametric baseline model that fits a linear relationship between features and selling price:
$$\hat{y} = \beta_0 + \beta_1 x_1 + \dots + \beta_n x_n$$

### 2. Random Forest Regressor
An ensemble learning method that fits multiple decision trees and averages their outputs, capturing non-linear relationships and interactions:
$$\hat{y} = \frac{1}{B} \sum_{b=1}^{B} T_b(x)$$

### Evaluation Metrics
We evaluated both models on the test set using standard regression metrics:
*   **R² (Coefficient of Determination)**: Proportion of variance in the target explained by features.
*   **MAE (Mean Absolute Error)**: Average absolute magnitude of errors:
    $$\text{MAE} = \frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|$$
*   **RMSE (Root Mean Squared Error)**: Standard deviation of residuals, penalizing larger errors:
    $$\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}$$

### Model Comparison Table
| Model Name | R² Score | MAE (Lakhs) | RMSE (Lakhs) |
| :--- | :--- | :--- | :--- |
| **Linear Regression** | 0.8490 | 1.2162 | 1.8652 |
| **Random Forest Regressor** | **0.9621** | **0.6218** | **0.9342** |

*   **Best Model**: **Random Forest Regressor** is chosen as the final model. It explains **96.21%** of the variance in used car prices and achieves an RMSE of just **0.93 Lakhs**, outperforming the baseline Linear Regression by a wide margin.

---

## 📈 5. Feature Importance Analysis

We extracted the relative importances of features from our trained Random Forest Regressor:

1.  **Present Price** (ex-showroom): **88.29%**
2.  **Vehicle Age**: **6.01%**
3.  **Kms Driven**: **3.62%**
4.  **Transmission (Manual)**: **1.04%**
5.  **Fuel Type (Petrol)**: **0.40%**
6.  **Fuel Type (Diesel)**: **0.29%**
7.  **Seller Type (Individual)**: **0.21%**
8.  **Owner**: **0.14%**

*   **Conclusion**: **Present Price** is by far the most dominant pricing driver (88.29%), followed by **Vehicle Age** (6.01%) and **Kilometers Driven** (3.62%). The categorical identifiers (Fuel, Seller, and Transmission) have a smaller, secondary influence.

---

## 🔮 6. Price Prediction Module

The system includes a prediction pipeline designed as follows:
1.  **Raw Input**: User enters Year, Present Price (Lakhs), Kms Driven, Fuel Type, Seller Type, Transmission, and Owner.
2.  **Conversion**: `Year` is transformed to `Vehicle_Age` ($2018 - \text{Year}$). Categorical inputs are dummy encoded.
3.  **Alignment**: Features are aligned to match the exact 8 columns expected by the model.
4.  **Scaling**: The numerical variables are scaled using the mean and standard deviation from the training set scaler.
5.  **Prediction**: The preprocessed features are passed to the Random Forest model to output the estimated selling price.
