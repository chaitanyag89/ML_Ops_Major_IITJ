"""
Prediction script for model verification.
"""

import sys
import os
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import load_model, load_california_housing_data, evaluate_model


def run_predictions():
    """
    Load trained model and run predictions on test set.
    """
    model_path = "models/linear_regression_model.joblib"
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}. Please run train.py first.")
        return None
    
    model = load_model(model_path)
    X_train, X_test, y_train, y_test = load_california_housing_data()
    predictions = model.predict(X_test)
    
    print("Sample Predictions:")
    print("Actual\t\tPredicted\t\tDifference")
    print("-" * 50)
    
    for i in range(min(10, len(y_test))):
        actual = y_test[i]
        predicted = predictions[i]
        difference = abs(actual - predicted)
        print(f"{actual:.4f}\t\t{predicted:.4f}\t\t{difference:.4f}")
    
    results = evaluate_model(model, X_test, y_test)
    print(f"\nR² Score: {results['r2_score']:.4f}")
    print(f"Mean Squared Error: {results['mse']:.4f}")
    print(f"Root Mean Squared Error: {results['rmse']:.4f}")
    
    mae = np.mean(np.abs(y_test - predictions))
    mape = np.mean(np.abs((y_test - predictions) / y_test)) * 100
    print(f"Mean Absolute Error: {mae:.4f}")
    print(f"Mean Absolute Percentage Error: {mape:.2f}%")
    
    return {
        'model': model,
        'predictions': predictions,
        'actual': y_test,
        'results': results,
        'mae': mae,
        'mape': mape
    }


if __name__ == "__main__":
    try:
        results = run_predictions()
        if results:
            print(f"Model achieved R² score of {results['results']['r2_score']:.4f}")
        else:
            sys.exit(1)
    except Exception as e:
        print(f"Predictions failed: {str(e)}")
        sys.exit(1) 