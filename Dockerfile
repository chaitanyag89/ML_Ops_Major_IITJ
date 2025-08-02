# Use Python 3.9 slim image
FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src/ ./src/
COPY tests/ ./tests/

# Create models directory
RUN mkdir -p models

# Set Python path
ENV PYTHONPATH=/app

# Default command - run prediction script
CMD ["python", "src/predict.py"] 