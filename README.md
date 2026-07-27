# Continuous Glucose Monitoring (CGM) Forecasting Benchmark

A structured benchmark repository for continuous glucose forecasting across multiple datasets and deep learning architectures (Transformers, Mamba/SSMs, Baseline models).

## Project Structure
- `data/`: Raw and preprocessed CGM datasets.
- `notebooks/`: Exploratory Data Analysis (EDA) and experimental notebooks.
- `src/`: Core Python modules for data loaders, models, and evaluation metrics.
- `configs/`: Hyperparameter settings and model configs.

## Setup
```bash
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt