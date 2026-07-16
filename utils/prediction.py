"""
Prediction module for the House Price Prediction project.
Provides utility functions to load model artifacts and make house price predictions.
"""

import os
import pickle
import pandas as pd
import numpy as np
from HousePricePrediction.utils.preprocess import transform_data, NUMERICAL_COLS, CATEGORICAL_COLS

def load_artifacts(directory: str) -> tuple:
    """
    Loads model.pkl, scaler.pkl, and encoder.pkl from the specified directory.

    Parameters:
    directory (str): Path to the folder containing pickle files.

    Returns:
    tuple: (model, imputer, scaler, encoder)
    """
    try:
        model_path = os.path.join(directory, 'model.pkl')
        scaler_path = os.path.join(directory, 'scaler.pkl')
        encoder_path = os.path.join(directory, 'encoder.pkl')

        for path in [model_path, scaler_path, encoder_path]:
            if not os.path.exists(path):
                raise FileNotFoundError(f"Required artifact not found: {path}")

        with open(model_path, 'rb') as f:
            model = pickle.load(f)

        with open(scaler_path, 'rb') as f:
            # Scaler is saved as a tuple: (imputer, scaler)
            imputer, scaler = pickle.load(f)

        with open(encoder_path, 'rb') as f:
            encoder = pickle.load(f)

        return model, imputer, scaler, encoder
    except Exception as e:
        raise RuntimeError(f"Error loading model artifacts: {str(e)}")


def predict_house_price(
    input_dict: dict, 
    model, 
    imputer, 
    scaler, 
    encoder
) -> tuple:
    """
    Predicts house price and calculates prediction intervals.

    Parameters:
    input_dict (dict): Dictionary containing input features.
    model: Trained linear regression model.
    imputer: Fitted SimpleImputer.
    scaler: Fitted StandardScaler.
    encoder: Fitted OneHotEncoder.

    Returns:
    tuple: (prediction_price, lower_bound, upper_bound, confidence_msg)
    """
    try:
        # Convert input dictionary to DataFrame
        df_input = pd.DataFrame([input_dict])

        # Preprocess input data
        X_processed, _ = transform_data(df_input, imputer, scaler, encoder)

        # Make prediction
        pred_array = model.predict(X_processed)
        pred_price = float(pred_array[0])

        # Get RMSE from model (we will attach this as model.rmse_ during training)
        rmse = getattr(model, 'rmse_', 50000.0)  # Default fallback to 50k if not set

        # 95% Prediction Interval: Pred +- 1.96 * RMSE
        lower_bound = max(0.0, pred_price - 1.96 * rmse)
        upper_bound = pred_price + 1.96 * rmse

        # Outlier Detection: check if any numerical input exceeds 3 std devs from the mean
        outlier_warnings = []
        for i, col in enumerate(NUMERICAL_COLS):
            val = float(input_dict[col])
            mean_val = scaler.mean_[i]
            std_val = np.sqrt(scaler.var_[i])
            z_score = abs(val - mean_val) / std_val if std_val > 0 else 0
            
            if z_score > 3.0:
                outlier_warnings.append(col)

        if outlier_warnings:
            warn_cols = ", ".join(outlier_warnings)
            confidence_msg = (
                f"⚠️ Caution: Input features ({warn_cols}) are statistical outliers "
                f"relative to the training dataset. The model's prediction may have higher uncertainty. "
                f"The 95% prediction interval is estimated between ${lower_bound:,.2f} and ${upper_bound:,.2f}."
            )
        else:
            confidence_msg = (
                f"✅ Standard Prediction: Features are within the normal operational range of the model. "
                f"We are 95% confident that the actual house value lies between "
                f"${lower_bound:,.2f} and ${upper_bound:,.2f} (based on Test RMSE of ${rmse:,.2f})."
            )

        return pred_price, lower_bound, upper_bound, confidence_msg
    except Exception as e:
        raise RuntimeError(f"Error during house price prediction: {str(e)}")
