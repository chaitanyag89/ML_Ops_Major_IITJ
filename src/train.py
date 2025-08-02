"""
Training script for Linear Regression model on California Housing dataset.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.linear_model import LinearRegression
from utils import (
    load_california_housing_data,
    evaluate_model,
    save_model,
    print_evaluation_results
)


def train_model():
    """
    Train Linear Regression model on California Housing dataset.
    """
    X_train, X_test, y_train, y_test = load_california_housing_data()
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    evaluation_results = evaluate_model(model, X_test, y_test)
    print_evaluation_results(evaluation_results)
    
    model_path = "models/linear_regression_model.joblib"
    save_model(model, model_path)
    
    return model, evaluation_results


if __name__ == "__main__":
    try:
        model, results = train_model()
        print(f"Model saved with R² score: {results['r2_score']:.4f}")
    except Exception as e:
        print(f"Training failed: {str(e)}")
        sys.exit(1) 