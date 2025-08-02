"""
Utility functions for the MLOps pipeline.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
import joblib
import os


def load_california_housing_data():
    """
    Load California Housing dataset and split into train/test sets.
    
    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    # Load the California Housing dataset
    california_housing = fetch_california_housing()
    X = california_housing.data
    y = california_housing.target
    
    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    return X_train, X_test, y_train, y_test


def evaluate_model(model, X_test, y_test):
    """
    Evaluate the model using R² score and MSE.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test targets
        
    Returns:
        dict: Dictionary containing R² score and MSE
    """
    y_pred = model.predict(X_test)
    
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    
    return {
        'r2_score': r2,
        'mse': mse,
        'rmse': np.sqrt(mse)
    }


def save_model(model, filepath):
    """
    Save the model using joblib.
    
    Args:
        model: Model to save
        filepath: Path where to save the model
    """
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(model, filepath)


def load_model(filepath):
    """
    Load a model using joblib.
    
    Args:
        filepath: Path to the saved model
        
    Returns:
        Loaded model
    """
    return joblib.load(filepath)


def print_evaluation_results(results):
    """
    Print evaluation results.
    
    Args:
        results: Dictionary containing evaluation metrics
    """
    print(f"R² Score: {results['r2_score']:.4f}")
    print(f"Mean Squared Error: {results['mse']:.4f}")
    print(f"Root Mean Squared Error: {results['rmse']:.4f}")


def quantize_parameters(coef, intercept):
    """
    Quantize model parameters using per-element min-max scaling for better precision.
    
    Args:
        coef: Model coefficients
        intercept: Model intercept
        
    Returns:
        tuple: (quantized_coef, quantized_intercept, quantization_params)
    """
    # Convert to numpy arrays for consistency
    coef = np.asarray(coef)
    intercept = np.asarray(intercept)
    
    # Quantize coefficients with per-element scaling
    quantized_coef, coef_min, coef_max = compress_to_uint8(coef)
    
    # Quantize intercept (treat as single element)
    intercept_reshaped = intercept.reshape(-1)
    quantized_intercept, intercept_min, intercept_max = compress_to_uint8(intercept_reshaped)
    
    quantization_params = {
        'coef_min': coef_min,
        'coef_max': coef_max,
        'intercept_min': intercept_min,
        'intercept_max': intercept_max
    }
    
    return quantized_coef, quantized_intercept[0], quantization_params


def dequantize_parameters(quantized_coef, quantized_intercept, quantization_params):
    """
    Dequantize model parameters using per-element min-max scaling.
    
    Args:
        quantized_coef: Quantized coefficients
        quantized_intercept: Quantized intercept
        quantization_params: Dictionary containing quantization parameters
        
    Returns:
        tuple: (dequantized_coef, dequantized_intercept)
    """
    # Dequantize coefficients
    dequantized_coef = decompress_from_uint8(quantized_coef, quantization_params['coef_min'], quantization_params['coef_max'])
    
    # Dequantize intercept
    intercept_reshaped = np.array([quantized_intercept])
    dequantized_intercept = decompress_from_uint8(intercept_reshaped, quantization_params['intercept_min'], quantization_params['intercept_max'])[0]
    
    return dequantized_coef, dequantized_intercept


def compress_to_uint8(arr):
    """
    Quantize float array to uint8 using per-element min-max scaling.
    This approach preserves precision better than global scaling.
    
    Args:
        arr: Input array to quantize
        
    Returns:
        tuple: (quantized_array, min_values, max_values)
    """
    arr = np.asarray(arr)
    
    # Handle different array shapes
    if arr.ndim == 1:
        if arr.size == 1:
            min_v = max_v = arr
        else:
            min_v = arr.copy()
            max_v = arr.copy()
    else:
        min_v = arr.min(axis=0)
        max_v = arr.max(axis=0)
    
    min_v = np.asarray(min_v)
    max_v = np.asarray(max_v)
    
    # Initialize quantized array
    quant = np.zeros_like(arr, dtype=np.uint8)
    
    # Quantize each element individually
    for idx in range(arr.size):
        val = arr.flat[idx]
        mn = min_v.flat[idx]
        mx = max_v.flat[idx]
        
        if mx == mn:
            quant.flat[idx] = 0
        else:
            scale = 255.0 / (mx - mn)
            quant.flat[idx] = np.round((val - mn) * scale).astype(np.uint8)
    
    return quant, min_v.astype(float), max_v.astype(float)


def decompress_from_uint8(quant, min_v, max_v):
    """
    Dequantize uint8 array back to float using per-element min-max scaling.
    
    Args:
        quant: Quantized array
        min_v: Minimum values for each element
        max_v: Maximum values for each element
        
    Returns:
        Dequantized array
    """
    quant = np.asarray(quant, dtype=np.uint8)
    min_v = np.asarray(min_v)
    max_v = np.asarray(max_v)
    
    # Initialize dequantized array
    dequant = np.zeros_like(quant, dtype=np.float32)
    
    # Dequantize each element individually
    for idx in range(quant.size):
        mn = min_v.flat[idx]
        mx = max_v.flat[idx]
        
        if mx == mn:
            dequant.flat[idx] = mn
        else:
            scale = (mx - mn) / 255.0
            dequant.flat[idx] = quant.flat[idx] * scale + mn
    
    return dequant 