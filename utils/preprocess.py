"""
Preprocessing module for the House Price Prediction project.
Provides functions for cleaning, imputing, scaling, and encoding the data.
"""

import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Define features
NUMERICAL_COLS = [
    'longitude',
    'latitude',
    'housing_median_age',
    'total_rooms',
    'total_bedrooms',
    'population',
    'households',
    'median_income'
]
CATEGORICAL_COLS = ['ocean_proximity']
TARGET_COL = 'median_house_value'


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans the dataset by removing duplicate rows.

    Parameters:
    df (pd.DataFrame): Raw input DataFrame.

    Returns:
    pd.DataFrame: Cleaned DataFrame.
    """
    try:
        if df is None or df.empty:
            raise ValueError("Input DataFrame is empty or None")
        
        cleaned_df = df.copy()
        
        # Remove duplicates
        initial_rows = len(cleaned_df)
        cleaned_df = cleaned_df.drop_duplicates()
        final_rows = len(cleaned_df)
        
        if initial_rows - final_rows > 0:
            print(f"Removed {initial_rows - final_rows} duplicate rows.")
            
        return cleaned_df
    except Exception as e:
        raise RuntimeError(f"Error during data cleaning: {str(e)}")


def fit_preprocessors(df: pd.DataFrame) -> tuple:
    """
    Fits SimpleImputer, StandardScaler, and OneHotEncoder on the training data.

    Parameters:
    df (pd.DataFrame): Training DataFrame.

    Returns:
    tuple: (SimpleImputer, StandardScaler, OneHotEncoder) fitted instances.
    """
    try:
        # Check if required columns exist in the dataframe
        missing_num = [col for col in NUMERICAL_COLS if col not in df.columns]
        missing_cat = [col for col in CATEGORICAL_COLS if col not in df.columns]
        
        if missing_num or missing_cat:
            raise KeyError(f"Missing required columns in DataFrame. Numerical: {missing_num}, Categorical: {missing_cat}")

        # 1. Fit Imputer on numerical columns
        imputer = SimpleImputer(strategy='median')
        imputer.fit(df[NUMERICAL_COLS])
        
        # Transform numerical columns to fit the scaler
        numerical_imputed = imputer.transform(df[NUMERICAL_COLS])
        
        # 2. Fit Scaler on imputed numerical columns
        scaler = StandardScaler()
        scaler.fit(numerical_imputed)
        
        # 3. Fit Encoder on categorical columns
        encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        encoder.fit(df[CATEGORICAL_COLS])
        
        return imputer, scaler, encoder
    except Exception as e:
        raise RuntimeError(f"Error fitting preprocessors: {str(e)}")


def transform_data(
    df: pd.DataFrame, 
    imputer: SimpleImputer, 
    scaler: StandardScaler, 
    encoder: OneHotEncoder
) -> tuple:
    """
    Transforms the input DataFrame using pre-fitted imputer, scaler, and encoder.

    Parameters:
    df (pd.DataFrame): Input DataFrame to transform.
    imputer (SimpleImputer): Fitted SimpleImputer.
    scaler (StandardScaler): Fitted StandardScaler.
    encoder (OneHotEncoder): Fitted OneHotEncoder.

    Returns:
    tuple: (X_processed_df, y)
           X_processed_df (pd.DataFrame): Preprocessed features.
           y (np.ndarray or None): Target values if target column exists, else None.
    """
    try:
        df = df.copy()
        
        # Impute numerical features
        num_imputed = imputer.transform(df[NUMERICAL_COLS])
        
        # Scale numerical features
        num_scaled = scaler.transform(num_imputed)
        
        # Encode categorical features
        cat_encoded = encoder.transform(df[CATEGORICAL_COLS])
        cat_cols_names = list(encoder.get_feature_names_out(CATEGORICAL_COLS))
        
        # Combine processed numerical and categorical columns
        processed_features = np.hstack([num_scaled, cat_encoded])
        all_feature_names = NUMERICAL_COLS + cat_cols_names
        
        # Create DataFrame
        X_processed_df = pd.DataFrame(
            processed_features, 
            columns=all_feature_names, 
            index=df.index
        )
        
        # Extract target if it exists
        y = None
        if TARGET_COL in df.columns:
            y = df[TARGET_COL].values
            
        return X_processed_df, y
    except Exception as e:
        raise RuntimeError(f"Error transforming data: {str(e)}")
