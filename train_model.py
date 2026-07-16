"""
Model Training Script for House Price Prediction project.
Loads dataset, preprocesses data, trains a Linear Regression model,
evaluates performance, and saves model artifacts.
"""

import os
import urllib.request
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from HousePricePrediction.utils.preprocess import (
    clean_data,
    fit_preprocessors,
    transform_data,
    NUMERICAL_COLS,
    CATEGORICAL_COLS,
    TARGET_COL
)

DATA_URL = "https://github.com/ageron/handson-ml2/raw/master/datasets/housing/housing.csv"
DATA_FILENAME = "housing.csv"


def download_dataset(target_dir: str) -> str:
    """
    Downloads the housing dataset if it doesn't already exist.
    """
    os.makedirs(target_dir, exist_ok=True)
    target_path = os.path.join(target_dir, DATA_FILENAME)
    
    if not os.path.exists(target_path):
        print(f"Downloading dataset from {DATA_URL}...")
        try:
            urllib.request.urlretrieve(DATA_URL, target_path)
            print(f"Dataset downloaded successfully and saved to {target_path}")
        except Exception as e:
            raise RuntimeError(f"Failed to download dataset: {str(e)}")
    else:
        print(f"Dataset already exists at {target_path}")
        
    return target_path


def run_training(project_dir: str):
    """
    Main training execution function.
    """
    print("=" * 60)
    print("STEP 1: Data Loading & Exploration")
    print("=" * 60)
    
    csv_path = download_dataset(project_dir)
    
    # Load dataset
    df = pd.read_csv(csv_path)
    
    # Display shape, columns, types, missing values, duplicates
    print(f"Dataset Shape: {df.shape}")
    print("\nColumns and Data Types:")
    print(df.dtypes)
    
    print("\nMissing Values Count:")
    print(df.isnull().sum())
    
    print(f"\nDuplicate Rows: {df.duplicated().sum()}")
    
    print("=" * 60)
    print("STEP 2: Data Cleaning")
    print("=" * 60)
    
    # Clean data (removes duplicates)
    df_cleaned = clean_data(df)
    
    # Handle missing values & encode categorical feature (handled within preprocessing pipeline)
    print("Data cleaning completed. Split and Preprocessing Pipeline initiated.")
    
    print("=" * 60)
    print("STEP 5: Machine Learning (Splitting & Preprocessing)")
    print("=" * 60)
    
    # Split dataset: 80% Train, 20% Test
    train_df, test_df = train_test_split(df_cleaned, test_size=0.2, random_state=42)
    print(f"Training set size: {train_df.shape[0]}")
    print(f"Test set size: {test_df.shape[0]}")
    
    # Fit preprocessors on training dataset
    imputer, scaler, encoder = fit_preprocessors(train_df)
    
    # Transform training and test datasets
    X_train, y_train = transform_data(train_df, imputer, scaler, encoder)
    X_test, y_test = transform_data(test_df, imputer, scaler, encoder)
    
    print("\nProcessed training features shape:", X_train.shape)
    print("Processed test features shape:", X_test.shape)
    
    # Train Linear Regression model
    print("\nTraining Linear Regression model...")
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Extract Intercept and Coefficients
    intercept = float(model.intercept_)
    coefficients = model.coef_
    feature_names = X_train.columns.tolist()
    
    # Build coefficients DataFrame
    coeff_df = pd.DataFrame({
        'Feature': feature_names,
        'Coefficient': coefficients
    }).sort_values(by='Coefficient', key=abs, ascending=False)
    
    print(f"\nIntercept: {intercept:,.2f}")
    print("\nCoefficients (Sorted by Absolute Magnitude):")
    print(coeff_df.to_string(index=False))
    
    # Display the equation
    equation = f"median_house_value = {intercept:,.2f}"
    for idx, row in coeff_df.iterrows():
        coeff_val = row['Coefficient']
        feat_name = row['Feature']
        sign = " + " if coeff_val >= 0 else " - "
        equation += f"{sign}({abs(coeff_val):,.2f} * {feat_name})"
    
    print("\nLinear Regression Equation:")
    # Print truncated equation for readability in logs
    print(equation[:200] + "... (truncated for display)")
    
    print("=" * 60)
    print("STEP 6: Model Evaluation")
    print("=" * 60)
    
    # Predict on test set
    y_pred = model.predict(X_test)
    
    # Metrics calculation
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    
    n = len(y_test)
    p = X_test.shape[1]
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
    
    print(f"R² Score: {r2:.5f}")
    print(f"Adjusted R²: {adj_r2:.5f}")
    print(f"MAE: ${mae:,.2f}")
    print(f"MSE: {mse:,.2f}")
    print(f"RMSE: ${rmse:,.2f}")
    
    # Attach evaluation metrics and coefficients to the model object for UI visualization
    model.r2_ = r2
    model.adj_r2_ = adj_r2
    model.mae_ = mae
    model.mse_ = mse
    model.rmse_ = rmse
    model.intercept_val_ = intercept
    model.coeff_df_ = coeff_df
    model.equation_ = equation
    
    print("=" * 60)
    print("STEP 7: Saving Model & Artifacts")
    print("=" * 60)
    
    # Save artifacts using Pickle
    model_path = os.path.join(project_dir, 'model.pkl')
    scaler_path = os.path.join(project_dir, 'scaler.pkl')
    encoder_path = os.path.join(project_dir, 'encoder.pkl')
    
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
        
    with open(scaler_path, 'wb') as f:
        # Save imputer and scaler together in a tuple
        pickle.dump((imputer, scaler), f)
        
    with open(encoder_path, 'wb') as f:
        pickle.dump(encoder, f)
        
    print(f"Artifacts successfully saved to:")
    print(f" - {model_path}")
    print(f" - {scaler_path}")
    print(f" - {encoder_path}")
    print("Training process finished successfully!")


if __name__ == "__main__":
    # If run standalone, use parent of parent or the active working directory
    base_dir = os.path.dirname(os.path.abspath(__file__))
    run_training(base_dir)
