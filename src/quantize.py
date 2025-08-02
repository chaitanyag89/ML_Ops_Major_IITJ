"""
Quantization script for Linear Regression model parameters.
Implements per-element quantization for better precision preservation.
"""

import sys
import os
import numpy as np
import joblib
from sklearn.linear_model import LinearRegression

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import (
    load_model,
    save_model,
    quantize_parameters,
    dequantize_parameters,
    load_california_housing_data,
    evaluate_model
)


def run_quantization():
    """
    Load trained model, extract parameters, quantize them, and save both versions.
    Uses per-element quantization for better precision.
    """
    model_path = "models/linear_regression_model.joblib"
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}. Please run train.py first.")
        return None
    
    model = load_model(model_path)
    coef = model.coef_
    intercept = model.intercept_
    
    # Save unquantized parameters
    unquant_params = {
        'coef': coef,
        'intercept': intercept
    }
    save_model(unquant_params, "models/unquant_params.joblib")
    
    # Quantize parameters using per-element approach
    quantized_coef, quantized_intercept, quantization_params = quantize_parameters(coef, intercept)
    
    # Save quantized parameters
    quant_params = {
        'quantized_coef': quantized_coef,
        'quantized_intercept': quantized_intercept,
        'quantization_params': quantization_params
    }
    save_model(quant_params, "models/quant_params.joblib")
    
    # Verify quantization quality
    dequantized_coef, dequantized_intercept = dequantize_parameters(
        quantized_coef, quantized_intercept, quantization_params
    )
    
    coef_diff = np.abs(coef - dequantized_coef).max()
    intercept_diff = abs(intercept - dequantized_intercept)
    
    # Create dequantized model for comparison
    dequantized_model = LinearRegression()
    dequantized_model.coef_ = dequantized_coef
    dequantized_model.intercept_ = dequantized_intercept
    
    # Load test data for inference comparison
    X_train, X_test, y_train, y_test = load_california_housing_data()
    
    original_predictions = model.predict(X_test[:10])
    dequantized_predictions = dequantized_model.predict(X_test[:10])
    prediction_diff = np.abs(original_predictions - dequantized_predictions).max()
    
    # Evaluate both models
    original_results = evaluate_model(model, X_test, y_test)
    dequantized_results = evaluate_model(dequantized_model, X_test, y_test)
    
    print("Model Comparison:")
    print(f"Original Model R² Score: {original_results['r2_score']:.4f}")
    print(f"Dequantized Model R² Score: {dequantized_results['r2_score']:.4f}")
    print(f"R² Score Difference: {abs(original_results['r2_score'] - dequantized_results['r2_score']):.6f}")
    
    # Calculate size reduction
    original_size = coef.nbytes + 8
    quantized_size = quantized_coef.nbytes + 1
    size_reduction = (original_size - quantized_size) / original_size * 100
    
    print(f"Size reduction: {size_reduction:.1f}%")
    print(f"Max prediction difference: {prediction_diff:.6f}")
    
    return {
        'original_model': model,
        'dequantized_model': dequantized_model,
        'quantization_params': quantization_params,
        'original_results': original_results,
        'dequantized_results': dequantized_results,
        'size_reduction': size_reduction
    }


if __name__ == "__main__":
    try:
        results = run_quantization()
        if results:
            print(f"Quantization completed. Size reduced by {results['size_reduction']:.1f}%")
        else:
            sys.exit(1)
    except Exception as e:
        print(f"Quantization failed: {str(e)}")
        sys.exit(1) 