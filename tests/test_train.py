"""
Unit tests for the training pipeline.
"""

import sys
import os
import pytest
import numpy as np
from sklearn.linear_model import LinearRegression

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from utils import load_california_housing_data, evaluate_model, save_model, load_model


class TestDatasetLoading:
    """Test dataset loading functionality."""
    
    def test_load_california_housing_data(self):
        """Test that California Housing dataset loads correctly."""
        X_train, X_test, y_train, y_test = load_california_housing_data()
        
        # Check data shapes
        assert X_train.shape[1] == 8  # California Housing has 8 features
        assert X_test.shape[1] == 8
        assert len(X_train) == len(y_train)
        assert len(X_test) == len(y_test)
        
        # Check data types
        assert isinstance(X_train, np.ndarray)
        assert isinstance(X_test, np.ndarray)
        assert isinstance(y_train, np.ndarray)
        assert isinstance(y_test, np.ndarray)
        
        # Check for non-empty data
        assert X_train.size > 0
        assert X_test.size > 0
        assert y_train.size > 0
        assert y_test.size > 0
        
        # Check for no NaN values
        assert not np.isnan(X_train).any()
        assert not np.isnan(X_test).any()
        assert not np.isnan(y_train).any()
        assert not np.isnan(y_test).any()


class TestModelCreation:
    """Test model creation and training."""
    
    def test_linear_regression_creation(self):
        """Test that LinearRegression model can be created."""
        model = LinearRegression()
        assert isinstance(model, LinearRegression)
        assert hasattr(model, 'fit')
        assert hasattr(model, 'predict')
    
    def test_model_training(self):
        """Test that model can be trained on the dataset."""
        X_train, X_test, y_train, y_test = load_california_housing_data()
        
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        # Check that model was trained (coefficients exist)
        assert hasattr(model, 'coef_')
        assert hasattr(model, 'intercept_')
        assert len(model.coef_) == X_train.shape[1]
        assert isinstance(model.intercept_, (int, float))
        
        # Check that model can make predictions
        predictions = model.predict(X_test)
        assert len(predictions) == len(y_test)
        assert isinstance(predictions, np.ndarray)
    
    def test_model_performance_threshold(self):
        """Test that model achieves minimum performance threshold."""
        X_train, X_test, y_train, y_test = load_california_housing_data()
        
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        # Evaluate model
        results = evaluate_model(model, X_test, y_test)
        
        # Check that R² score is reasonable (should be > 0.1 for this dataset)
        assert results['r2_score'] > 0.1, f"R² score {results['r2_score']} is too low"
        
        # Check that MSE is finite
        assert np.isfinite(results['mse'])
        assert np.isfinite(results['rmse'])
        
        # Check that R² score is between 0 and 1
        assert 0 <= results['r2_score'] <= 1


class TestModelPersistence:
    """Test model saving and loading."""
    
    def test_model_save_load(self, tmp_path):
        """Test that model can be saved and loaded correctly."""
        X_train, X_test, y_train, y_test = load_california_housing_data()
        
        # Train model
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        # Save model
        model_path = tmp_path / "test_model.joblib"
        save_model(model, str(model_path))
        
        # Check that file exists
        assert model_path.exists()
        
        # Load model
        loaded_model = load_model(str(model_path))
        
        # Check that loaded model is the same type
        assert isinstance(loaded_model, LinearRegression)
        
        # Check that coefficients are the same
        np.testing.assert_array_almost_equal(model.coef_, loaded_model.coef_)
        assert abs(model.intercept_ - loaded_model.intercept_) < 1e-10
        
        # Check that predictions are the same
        original_predictions = model.predict(X_test)
        loaded_predictions = loaded_model.predict(X_test)
        np.testing.assert_array_almost_equal(original_predictions, loaded_predictions)


class TestEvaluationMetrics:
    """Test evaluation metrics calculation."""
    
    def test_evaluation_metrics(self):
        """Test that evaluation metrics are calculated correctly."""
        X_train, X_test, y_train, y_test = load_california_housing_data()
        
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        results = evaluate_model(model, X_test, y_test)
        
        # Check that all required metrics are present
        required_metrics = ['r2_score', 'mse', 'rmse']
        for metric in required_metrics:
            assert metric in results
            assert np.isfinite(results[metric])
        
        # Check that R² score is between 0 and 1
        assert 0 <= results['r2_score'] <= 1
        
        # Check that MSE and RMSE are positive
        assert results['mse'] > 0
        assert results['rmse'] > 0
        
        # Check that RMSE is sqrt of MSE
        assert abs(results['rmse'] - np.sqrt(results['mse'])) < 1e-10


if __name__ == "__main__":
    pytest.main([__file__]) 