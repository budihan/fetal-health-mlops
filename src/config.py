"""
This module contains configuration settings for the fetal health classification project.
"""

import mlflow
import dagshub
from pathlib import Path

# Project root directory
ROOT_DIR = Path(__file__).parent.parent

# Data paths
DATA_DIR = ROOT_DIR / "data"
FETAL_HEALTH_CSV = DATA_DIR / "fetal_health.csv"

# MLflow configuration
MLFLOW_TRACKING_URI = "https://dagshub.com/budihan/fetal-health-mlops.mlflow"
MLFLOW_EXPERIMENT_NAME = "fetal-health-classification"
MLFLOW_MODEL_NAME = "fetal_health_xgboost_model"


def start_mlflow():
    dagshub.init(repo_owner="budihan", repo_name="fetal-health-mlops", mlflow=True)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
