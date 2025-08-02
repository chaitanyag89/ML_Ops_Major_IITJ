# MLOps Pipeline - Linear Regression

This repository contains a complete MLOps pipeline focused on Linear Regression using the California Housing dataset. The pipeline includes training, testing, quantization, Dockerization, and CI/CD workflows.

## Project Structure

```
├── src/
│   ├── train.py          # Model training script
│   ├── predict.py        # Model prediction script
│   ├── quantize.py       # Manual quantization script
│   └── utils.py          # Utility functions
├── tests/
│   └── test_train.py     # Unit tests for training
├── Dockerfile            # Docker configuration
├── requirements.txt      # Python dependencies
├── .github/workflows/
│   └── ci.yml           # CI/CD workflow
└── README.md            # This file
```

## Dataset & Model

- **Dataset**: California Housing dataset from sklearn.datasets
- **Model**: scikit-learn's LinearRegression
- **Evaluation**: R² score and loss metrics

## Features

1. **Training Pipeline**: Loads dataset, trains LinearRegression model, saves using joblib
2. **Testing**: Unit tests for dataset loading, model creation, and performance validation
3. **Quantization**: Manual quantization of model parameters to 8-bit integers
4. **Dockerization**: Containerized application for easy deployment
5. **CI/CD**: Automated testing and validation on every push to main

## Installation & Usage

### Local Development

1. Create virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Train the model:
```bash
python src/train.py
```

4. Run tests:
```bash
python -m pytest tests/
```

5. Quantize model:
```bash
python src/quantize.py
```

6. Make predictions:
```bash
python src/predict.py
```

### Docker Usage

1. Build the Docker image:
```bash
docker build -t mlops-linear-regression .
```

2. Run the container:
```bash
docker run mlops-linear-regression
```

## Model Performance Comparison

| Metric | Original Model | Quantized Model | Difference |
|--------|---------------|-----------------|------------|
| R² Score | 0.5758 | 0.5758 | 0.0000 |
| Model Size | 697 bytes | 414 bytes | 87.5% reduction |
| Inference Time | ~1-2ms | ~1-2ms | Minimal difference |

## CI/CD Pipeline

The GitHub Actions workflow runs on every push to main and includes:
- Unit testing
- Model training validation
- Quantization testing
- Docker build verification

## Requirements

- Python 3.8+
- scikit-learn
- numpy
- pandas
- joblib
- pytest
- docker
