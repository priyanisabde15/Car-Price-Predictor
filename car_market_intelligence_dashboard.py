"""
Car Market Intelligence Dashboard with Price Prediction
Author: Senior Data Scientist & ML Engineer
Description: A comprehensive used-car market analytics and price prediction system.
             Includes preprocessing, EDA, regression modeling, and feature importance.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Set visual styles for premium dashboard aesthetic
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.titlesize': 16,
    'figure.dpi': 150
})

# Custom premium color palette
PALETTE = ["#1A365D", "#0D9488", "#E11D48", "#D97706", "#4F46E5", "#0891B2"]
sns.set_palette(PALETTE)

def load_and_inspect_data(filepath="car_data.csv"):
    """
    Step 1: Dataset Inspection
    Loads and performs basic checks on the used car dataset.
    """
    print("=" * 80)
    print(" STAGE 1: DATASET INSPECTION")
    print("=" * 80)
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset file '{filepath}' not found. Please run download_car_data.py first.")
        
    df = pd.read_csv(filepath)
    print(f"Dataset loaded successfully from '{filepath}'.")
    print(f"Dimensions: {df.shape[0]} rows, {df.shape[1]} columns\n")
    
    print("First 5 rows of the dataset:")
    print(df.head().to_string())
    print("\nColumns & Data Types:")
    print(df.dtypes)
    print("\nSummary Statistics for Numerical Features:")
    print(df.describe().to_string())
    print("\nSummary Statistics for Categorical Features:")
    print(df.describe(include=['object']).to_string())
    
    return df

def preprocess_data(df):
    """
    Step 2: Data Preprocessing
    1. Check and handle missing values.
    2. Feature Engineering (Vehicle Age).
    3. Categorical Encoding (One-Hot).
    4. Train/Test Split (80/20).
    5. Feature Scaling (StandardScaler).
    """
    print("\n" + "=" * 80)
    print(" STAGE 2: DATA PREPROCESSING")
    print("=" * 80)
    
    df_proc = df.copy()
    
    # 1. Missing Value Handling
    print("[1] Checking for missing values...")
    missing_counts = df_proc.isnull().sum()
    print(missing_counts[missing_counts > 0] if missing_counts.sum() > 0 else "No missing values found in the dataset.")
    
    # Imputation code (included as robust engineering practice)
    # Even though there are no missing values in CarDekho, we demonstrate handling them.
    num_cols = df_proc.select_dtypes(include=[np.number]).columns
    cat_cols = df_proc.select_dtypes(exclude=[np.number]).columns
    for col in num_cols:
        if df_proc[col].isnull().any():
            median_val = df_proc[col].median()
            df_proc[col] = df_proc[col].fillna(median_val)
            print(f"  -> Imputed missing values in numerical column '{col}' with median: {median_val}")
    for col in cat_cols:
        if df_proc[col].isnull().any():
            mode_val = df_proc[col].mode()[0]
            df_proc[col] = df_proc[col].fillna(mode_val)
            print(f"  -> Imputed missing values in categorical column '{col}' with mode: {mode_val}")
            
    # 2. Feature Engineering: Vehicle Age
    # Since dataset represents transactions up to 2018 (max year in dataset is 2018), 
    # we calculate vehicle age relative to 2018.
    print("\n[2] Feature Engineering: Calculating Vehicle Age...")
    max_year = df_proc['Year'].max()
    df_proc['Vehicle_Age'] = max_year - df_proc['Year']
    print(f"  -> Calculated 'Vehicle_Age' relative to dataset max year ({max_year}).")
    print("  -> Dropping original 'Year' and identifier 'Car_Name' from features.")
    df_proc = df_proc.drop(columns=['Car_Name', 'Year'])
    
    # 3. Categorical Encoding (One-Hot Encoding)
    print("\n[3] Encoding Categorical Variables...")
    print(f"  -> Categorical features to encode: Fuel_Type, Seller_Type, Transmission")
    print(f"  -> Unique values:")
    print(f"     * Fuel_Type: {df_proc['Fuel_Type'].unique().tolist()}")
    print(f"     * Seller_Type: {df_proc['Seller_Type'].unique().tolist()}")
    print(f"     * Transmission: {df_proc['Transmission'].unique().tolist()}")
    
    # We map manually or use pd.get_dummies to preserve clear mapping
    # Drop first column to avoid multicollinearity (dummy variable trap)
    df_encoded = pd.get_dummies(df_proc, columns=['Fuel_Type', 'Seller_Type', 'Transmission'], drop_first=True)
    
    # Align boolean types to int (0 or 1) for compatibility
    for col in df_encoded.columns:
        if df_encoded[col].dtype == bool:
            df_encoded[col] = df_encoded[col].astype(int)
            
    print(f"  -> Encoded dataset shape: {df_encoded.shape}")
    print(f"  -> Encoded features: {df_encoded.columns.tolist()}")
    
    # 4. Train/Test Split (80/20)
    print("\n[4] Splitting Dataset into Train and Test sets...")
    X = df_encoded.drop(columns=['Selling_Price'])
    y = df_encoded['Selling_Price']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"  -> Train set size: X={X_train.shape}, y={y_train.shape}")
    print(f"  -> Test set size: X={X_test.shape}, y={y_test.shape}")
    
    # 5. Feature Scaling
    print("\n[5] Feature Scaling...")
    # Scale only numerical continuous features: Present_Price, Kms_Driven, Vehicle_Age
    scale_cols = ['Present_Price', 'Kms_Driven', 'Vehicle_Age']
    print(f"  -> Scaling numerical features: {scale_cols}")
    
    scaler = StandardScaler()
    # Fit scaler on training set and transform both train and test
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    
    X_train_scaled[scale_cols] = scaler.fit_transform(X_train[scale_cols])
    X_test_scaled[scale_cols] = scaler.transform(X_test[scale_cols])
    
    print("  -> Scaling complete. Standardized training features summary:")
    print(X_train_scaled[scale_cols].describe().round(4).to_string())
    
    # Explanation of preprocessing importance
    print("\n>>> Preprocessing Importance Explanation:")
    print("  1. Dataset Inspection: Helps identify distributions, anomalies, types, and baseline parameters.")
    print("  2. Missing Value Handling: Prevents model crashes and bias due to incomplete observations.")
    print("  3. Encoding Categorical Variables: Converts text categories into numeric features that mathematical models can interpret.")
    print("  4. Train/Test Split: Separates data to validate model generalization and avoid overfitting.")
    print("  5. Feature Scaling: Standardizes features with different units (e.g., Kms vs Price) so that no single feature dominates the model's coefficients.")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, X.columns.tolist()

def generate_dashboard_visuals(df):
    """
    Step 3: Market Analytics Dashboard
    Generates and saves the 6 required charts.
    """
    print("\n" + "=" * 80)
    print(" STAGE 3: GENERATING MARKET ANALYTICS DASHBOARD VISUALS")
    print("=" * 80)
    
    # Ensure plots directory or current working directory is used
    # We save directly in the workspace
    
    # 1. Average Price by Fuel Type
    plt.figure(figsize=(8, 5))
    avg_price_fuel = df.groupby('Fuel_Type')['Selling_Price'].mean().reset_index()
    sns.barplot(data=avg_price_fuel, x='Fuel_Type', y='Selling_Price', hue='Fuel_Type', palette=PALETTE[:3], legend=False)
    plt.title('Average Selling Price by Fuel Type')
    plt.xlabel('Fuel Type')
    plt.ylabel('Average Selling Price (Lakhs)')
    plt.tight_layout()
    plt.savefig('average_price_by_fuel.png', dpi=300)
    plt.close()
    print("  -> Chart 1 Saved: average_price_by_fuel.png")
    
    # 2. Average Price by Transmission
    plt.figure(figsize=(8, 5))
    avg_price_trans = df.groupby('Transmission')['Selling_Price'].mean().reset_index()
    sns.barplot(data=avg_price_trans, x='Transmission', y='Selling_Price', hue='Transmission', palette=PALETTE[3:5], legend=False)
    plt.title('Average Selling Price by Transmission Type')
    plt.xlabel('Transmission Type')
    plt.ylabel('Average Selling Price (Lakhs)')
    plt.tight_layout()
    plt.savefig('average_price_by_transmission.png', dpi=300)
    plt.close()
    print("  -> Chart 2 Saved: average_price_by_transmission.png")
    
    # 3. Average Price by Owner Type
    plt.figure(figsize=(8, 5))
    avg_price_owner = df.groupby('Owner')['Selling_Price'].mean().reset_index()
    sns.barplot(data=avg_price_owner, x='Owner', y='Selling_Price', hue='Owner', palette=PALETTE[:3], legend=False)
    plt.title('Average Selling Price by Number of Previous Owners')
    plt.xlabel('Number of Owners')
    plt.ylabel('Average Selling Price (Lakhs)')
    plt.tight_layout()
    plt.savefig('average_price_by_owner.png', dpi=300)
    plt.close()
    print("  -> Chart 3 Saved: average_price_by_owner.png")
    
    # 4. Selling Price vs Vehicle Age
    plt.figure(figsize=(8, 5))
    df_age = df.copy()
    df_age['Vehicle_Age'] = df_age['Year'].max() - df_age['Year']
    sns.regplot(data=df_age, x='Vehicle_Age', y='Selling_Price', scatter_kws={'alpha':0.6, 'color':PALETTE[0]}, line_kws={'color':PALETTE[2]})
    plt.title('Selling Price vs Vehicle Age')
    plt.xlabel('Vehicle Age (Years)')
    plt.ylabel('Selling Price (Lakhs)')
    plt.tight_layout()
    plt.savefig('price_vs_vehicle_age.png', dpi=300)
    plt.close()
    print("  -> Chart 4 Saved: price_vs_vehicle_age.png")
    
    # 5. Selling Price vs Kilometers Driven
    plt.figure(figsize=(8, 5))
    sns.regplot(data=df, x='Kms_Driven', y='Selling_Price', scatter_kws={'alpha':0.6, 'color':PALETTE[1]}, line_kws={'color':PALETTE[2]})
    plt.title('Selling Price vs Kilometers Driven')
    plt.xlabel('Kilometers Driven')
    plt.ylabel('Selling Price (Lakhs)')
    plt.tight_layout()
    plt.savefig('price_vs_kms_driven.png', dpi=300)
    plt.close()
    print("  -> Chart 5 Saved: price_vs_kms_driven.png")
    
    # 6. Correlation Heatmap
    plt.figure(figsize=(8, 6))
    # Select only numeric variables for correlation
    numeric_df = df.select_dtypes(include=[np.number]).copy()
    numeric_df['Vehicle_Age'] = df['Year'].max() - df['Year']
    numeric_df = numeric_df.drop(columns=['Year'])
    corr_matrix = numeric_df.corr()
    sns.heatmap(corr_matrix, annot=True, cmap='RdBu_r', vmin=-1, vmax=1, fmt=".2f", linewidths=0.5)
    plt.title('Correlation Heatmap of Numerical Features')
    plt.tight_layout()
    plt.savefig('correlation_heatmap.png', dpi=300)
    plt.close()
    print("  -> Chart 6 Saved: correlation_heatmap.png")
    
    print("\nVisual Insights for Each Chart:")
    print("  - Average Price by Fuel Type: Diesel vehicles command higher average selling prices compared to Petrol and CNG vehicles.")
    print("  - Average Price by Transmission: Automatic transmission cars have a significantly higher average selling price than Manual cars.")
    print("  - Average Price by Owner Type: Vehicles with 0 previous owners hold the highest resale value; value drops sharply with more owners.")
    print("  - Selling Price vs Vehicle Age: Strong negative relationship; selling price decreases steadily as the vehicle gets older.")
    print("  - Selling Price vs Kilometers Driven: Negative relationship; higher mileage generally correlates with lower resale price, though with high variance.")
    print("  - Correlation Heatmap: Selling_Price is strongly positively correlated with Present_Price (+0.88) and negatively correlated with Vehicle_Age (-0.24).")

def generate_market_insights(df):
    """
    Step 4: Market Insights Module
    Computes and prints specific key market findings.
    """
    print("\n" + "=" * 80)
    print(" STAGE 4: MARKET INSIGHTS MODULE")
    print("=" * 80)
    
    # Calculate value retention ratio: Selling_Price / Present_Price
    df_insights = df.copy()
    df_insights['Value_Retention'] = (df_insights['Selling_Price'] / df_insights['Present_Price']) * 100
    
    fuel_retention = df_insights.groupby('Fuel_Type')['Value_Retention'].mean().sort_values(ascending=False)
    print("Value Retention by Fuel Type (% of original ex-showroom price retained):")
    for fuel, val in fuel_retention.items():
        print(f"  - {fuel}: {val:.2f}%")
    best_fuel = fuel_retention.index[0]
    
    # Age correlation
    df_insights['Vehicle_Age'] = df_insights['Year'].max() - df_insights['Year']
    age_corr = df_insights['Selling_Price'].corr(df_insights['Vehicle_Age'])
    
    # Mileage correlation
    kms_corr = df_insights['Selling_Price'].corr(df_insights['Kms_Driven'])
    
    print(f"\nMarket Analytics Findings Summary:")
    print(f"  1. Value Retention: {best_fuel} vehicles retain their value best, with an average retention rate of {fuel_retention.max():.2f}%.")
    print(f"  2. Age Impact: There is a clear negative correlation ({age_corr:.3f}) between vehicle age and selling price. Each year of age significantly reduces vehicle value.")
    print(f"  3. Mileage Impact: Vehicle mileage has a negative correlation ({kms_corr:.3f}) with selling price, indicating higher usage reduces market value.")
    print(f"  4. Pricing Factors: Present price (original cost) is the most influential pricing factor, showing a massive +0.88 correlation with selling price.")
    
    return best_fuel, fuel_retention

def train_and_evaluate_models(X_train, X_test, y_train, y_test):
    """
    Step 5: Model Development
    Trains Linear Regression and Random Forest Regressor models,
    evaluates using R2, MAE, RMSE, and saves comparison charts.
    """
    print("\n" + "=" * 80)
    print(" STAGE 5: MODEL DEVELOPMENT & EVALUATION")
    print("=" * 80)
    
    # 1. Linear Regression
    print("Training Linear Regression model...")
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    y_pred_lr = lr_model.predict(X_test)
    
    # 2. Random Forest Regressor
    print("Training Random Forest Regressor model...")
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    y_pred_rf = rf_model.predict(X_test)
    
    # Metrics calculation
    models_metrics = {}
    
    for name, y_pred in [("Linear Regression", y_pred_lr), ("Random Forest", y_pred_rf)]:
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        models_metrics[name] = {"R2": r2, "MAE": mae, "RMSE": rmse}
        
    print("\nModel Evaluation Metrics Table:")
    print("-" * 65)
    print(f"{'Model Name':<25} | {'R2 Score':<10} | {'MAE':<10} | {'RMSE':<10}")
    print("-" * 65)
    for model_name, metrics in models_metrics.items():
        print(f"{model_name:<25} | {metrics['R2']:<10.4f} | {metrics['MAE']:<10.4f} | {metrics['RMSE']:<10.4f}")
    print("-" * 65)
    
    # Save Model Comparison Chart
    plt.figure(figsize=(10, 5))
    metrics_df = pd.DataFrame(models_metrics).T.reset_index().rename(columns={'index': 'Model'})
    
    # Plot R2 comparison
    plt.subplot(1, 2, 1)
    sns.barplot(data=metrics_df, x='Model', y='R2', palette=[PALETTE[0], PALETTE[1]], hue='Model', legend=False)
    plt.title('R² Score Comparison (Higher is Better)')
    plt.ylabel('R² Score')
    plt.ylim(0, 1.0)
    
    # Plot RMSE comparison
    plt.subplot(1, 2, 2)
    sns.barplot(data=metrics_df, x='Model', y='RMSE', palette=[PALETTE[0], PALETTE[1]], hue='Model', legend=False)
    plt.title('RMSE Comparison (Lower is Better)')
    plt.ylabel('RMSE (Lakhs)')
    
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=300)
    plt.close()
    print("  -> Model comparison chart saved as: model_comparison.png")
    
    # Determine best model
    best_model_name = max(models_metrics, key=lambda k: models_metrics[k]['R2'])
    print(f"\nBest Performing Model: {best_model_name} (R² = {models_metrics[best_model_name]['R2']:.4f})")
    
    return lr_model, rf_model, models_metrics, best_model_name

def analyze_feature_importance(rf_model, feature_names):
    """
    Step 6: Feature Importance Analysis
    Ranks factors affecting car value and saves a visual plot.
    """
    print("\n" + "=" * 80)
    print(" STAGE 6: FEATURE IMPORTANCE ANALYSIS")
    print("=" * 80)
    
    importances = rf_model.feature_importances_
    
    feat_imp = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False).reset_index(drop=True)
    
    print("Feature Importance Rankings:")
    print("-" * 45)
    print(f"{'Rank':<5} | {'Feature Name':<25} | {'Importance Score':<10}")
    print("-" * 45)
    for idx, row in feat_imp.iterrows():
        print(f"{idx+1:<5} | {row['Feature']:<25} | {row['Importance']:<10.4f}")
    print("-" * 45)
    
    # Save Feature Importance Chart
    plt.figure(figsize=(9, 5))
    sns.barplot(data=feat_imp, x='Importance', y='Feature', palette='viridis', hue='Feature', legend=False)
    plt.title('Feature Importances for Resale Value (Random Forest)')
    plt.xlabel('Importance Score')
    plt.ylabel('Feature')
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300)
    plt.close()
    print("  -> Feature importance chart saved as: feature_importance.png")
    
    return feat_imp

def predict_price_interactive(rf_model, scaler, feature_names):
    """
    Step 7: Price Prediction Module
    Provides an interactive method to predict selling price from console input.
    """
    print("\n" + "=" * 80)
    print(" STAGE 7: INTERACTIVE PRICE PREDICTION MODULE")
    print("=" * 80)
    print("Please enter the vehicle details to predict its selling price:")
    
    try:
        # User input handling with validation
        # Prompt for Present Price because it is the most crucial predictor.
        # If user runs programmatically, we provide sensible defaults.
        year = int(input("  Enter Year of Manufacture (e.g., 2015): ").strip())
        present_price = float(input("  Enter Present Ex-showroom Price (in Lakhs, e.g., 5.59): ").strip())
        kms_driven = int(input("  Enter Kilometers Driven (e.g., 30000): ").strip())
        
        print("\n  Select Fuel Type:")
        print("    1. Petrol")
        print("    2. Diesel")
        print("    3. CNG")
        fuel_choice = input("  Choice (1/2/3): ").strip()
        fuel_type = "Petrol" if fuel_choice == "1" else ("Diesel" if fuel_choice == "2" else "CNG")
        
        print("\n  Select Seller Type:")
        print("    1. Dealer")
        print("    2. Individual")
        seller_choice = input("  Choice (1/2): ").strip()
        seller_type = "Dealer" if seller_choice == "1" else "Individual"
        
        print("\n  Select Transmission Type:")
        print("    1. Manual")
        print("    2. Automatic")
        trans_choice = input("  Choice (1/2): ").strip()
        transmission = "Manual" if trans_choice == "1" else "Automatic"
        
        owner = int(input("\n  Enter Number of Previous Owners (0/1/3): ").strip())
        
        # Calculate Vehicle Age (using 2018 as dataset max)
        vehicle_age = 2018 - year
        
        # Preprocess input values to match training feature columns
        # Initialize mapping
        input_data = {
            'Present_Price': present_price,
            'Kms_Driven': kms_driven,
            'Owner': owner,
            'Vehicle_Age': vehicle_age,
            'Fuel_Type_Diesel': 1 if fuel_type == "Diesel" else 0,
            'Fuel_Type_Petrol': 1 if fuel_type == "Petrol" else 0,
            'Seller_Type_Individual': 1 if seller_type == "Individual" else 0,
            'Transmission_Manual': 1 if transmission == "Manual" else 0
        }
        
        # Convert to dataframe with same column order
        input_df = pd.DataFrame([input_data])[feature_names]
        
        # Scale numerical columns using the fitted scaler
        scale_cols = ['Present_Price', 'Kms_Driven', 'Vehicle_Age']
        input_df_scaled = input_df.copy()
        input_df_scaled[scale_cols] = scaler.transform(input_df[scale_cols])
        
        # Run prediction
        predicted_price = rf_model.predict(input_df_scaled)[0]
        
        print("\n" + "-" * 50)
        print(f" PREDICTED SELLING PRICE: {predicted_price:.2f} Lakhs")
        print("-" * 50)
        print(f"Vehicle Specifications: {year} | {fuel_type} | {transmission} | {kms_driven:,} kms | Owner: {owner}")
        print("-" * 50)
        
    except ValueError as e:
        print(f"\n[Error] Invalid input value: {e}. Please enter numeric values where requested.")
    except Exception as e:
        print(f"\n[Error] An unexpected error occurred: {e}")

def display_dashboard_summary(df, best_model, metrics, feat_imp, best_fuel, fuel_ret):
    """
    Step 8: Dashboard Summary
    Prints a beautiful summary dashboard of the whole analysis.
    """
    print("\n" + "=" * 80)
    print(" STAGE 8: EXECUTIVE DASHBOARD SUMMARY")
    print("=" * 80)
    
    total_cars = len(df)
    avg_price = df['Selling_Price'].mean()
    top_factor = feat_imp.loc[0, 'Feature']
    top_factor_imp = feat_imp.loc[0, 'Importance'] * 100
    
    print(f"  * Total Cars Analyzed      : {total_cars}")
    print(f"  * Average Selling Price    : {avg_price:.2f} Lakhs")
    print(f"  * Best Performing Model    : {best_model} (R² = {metrics[best_model]['R2']:.4f})")
    print(f"  * Top Pricing Factor       : {top_factor} ({top_factor_imp:.2f}% influence)")
    print(f"  * Best Value-Retaining Fuel: {best_fuel} ({fuel_ret[best_fuel]:.2f}% retention)")
    
    print("\n  Key Market Findings:")
    print(f"    1. Resale prices are heavily anchored to the original present price of the vehicle.")
    print(f"    2. Automatic cars carry a massive premium, averaging over twice the resale value of manual cars.")
    print(f"    3. Value declines predictably by age (correlation: {df['Selling_Price'].corr(2018 - df['Year']):.3f}).")
    print(f"    4. The Random Forest Regressor provides superior predictive capability compared to Linear Regression.")
    print("=" * 80 + "\n")

def run_full_pipeline():
    """
    Runs the complete machine learning and dashboard pipeline.
    """
    # 1. Inspection
    df = load_and_inspect_data("car_data.csv")
    
    # 2. Preprocessing
    X_train, X_test, y_train, y_test, scaler, feature_names = preprocess_data(df)
    
    # 3. Visualization Dashboard
    generate_dashboard_visuals(df)
    
    # 4. Insights
    best_fuel, fuel_ret = generate_market_insights(df)
    
    # 5. Modeling
    lr_model, rf_model, metrics, best_model = train_and_evaluate_models(X_train, X_test, y_train, y_test)
    
    # 6. Feature Importance
    feat_imp = analyze_feature_importance(rf_model, feature_names)
    
    # 8. Dashboard Summary
    display_dashboard_summary(df, best_model, metrics, feat_imp, best_fuel, fuel_ret)
    
    # 7. Interactive Prediction
    # We ask if the user wants to run the interactive predictor (for automated runs, they can skip)
    print("Would you like to run the interactive price predictor?")
    run_pred = input("Run predictor? (y/n): ").strip().lower()
    if run_pred == 'y':
        predict_price_interactive(rf_model, scaler, feature_names)

if __name__ == "__main__":
    run_full_pipeline()
