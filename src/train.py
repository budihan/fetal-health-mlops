from xgboost import XGBClassifier
import mlflow
from tuner import tune_model, get_best_params
from evaluation import evaluate_classification_model, print_classification_report

from dataloader import load_and_prep_data
import config

# setup logging
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler("logs/training.log"), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


def train_model(data_path: str = config.FETAL_HEALTH_CSV, tuning: bool = True):
    # Start MLflow run
    logger.info("Starting MLflow run...")
    config.start_mlflow()
    mlflow.start_run(run_name="XGBoost-tuned")

    # Load and prepare data
    logger.info("Loading and preparing data...")
    X_train, y_train, X_val, y_val, X_test, y_test, _, _, labels = load_and_prep_data(
        data_path
    )

    # instantiate XGBoost model with best hyperparameters from MLflow
    if tuning:
        logger.info("Tuning model hyperparameters...")
        best_params = tune_model(X_train, y_train, X_val, y_val)

        mlflow.log_params(best_params)
    else:
        logger.info("Retrieving best hyperparameters from MLflow...")
        best_params = get_best_params()

    model = XGBClassifier(
        **best_params, random_state=42, eval_metric="mlogloss", verbosity=0
    )

    # Fit the model on the training data
    logger.info("Training the model...")
    model.fit(X_train, y_train)
    logger.info("Model training completed.")

    # Evaluate on the test set
    logger.info("Evaluating model on test set...")
    y_pred = model.predict(X_test)

    val_metrics = evaluate_classification_model(y_test, y_pred, labels=labels)

    # Log test metrics
    print("Test metrics:")
    for metric_name, metric_value in val_metrics.items():
        if isinstance(metric_value, float):
            mlflow.log_metric(f"{metric_name}", metric_value)
            print(f"    {metric_name}: {metric_value:.4f}")

    # Print detailed classification report
    print_classification_report(y_test, y_pred, labels=labels)

    # Log the trained model
    mlflow.sklearn.log_model(
        model, "model", registered_model_name=config.MLFLOW_MODEL_NAME
    )

    mlflow.end_run()


if __name__ == "__main__":
    train_model(config.FETAL_HEALTH_CSV, tuning=True)
