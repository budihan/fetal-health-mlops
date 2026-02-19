import mlflow
from optuna import Trial
import optuna
from sklearn.metrics import f1_score
from xgboost import XGBClassifier
import config


def tune_model(X_train, y_train, X_val, y_val) -> float:
    # Create a study and optimize
    print("Starting Optuna optimization for XGBoost (with F1-weighted scoring)...")

    def objective_xgb(trial: Trial):
        """
        Objective function for XGBoost hyperparameter optimization.
        Args:
            trial: Optuna trial object for suggesting hyperparameters
        """
        # Define the hyperparameters to tune
        params = {
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3),
            "n_estimators": trial.suggest_int("n_estimators", 50, 300),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "gamma": trial.suggest_float("gamma", 0, 5),
            "reg_alpha": trial.suggest_float("reg_alpha", 0, 2),
            "reg_lambda": trial.suggest_float("reg_lambda", 0, 2),
        }

        # Train on TRAIN set
        model = XGBClassifier(
            **params, random_state=42, eval_metric="mlogloss", verbosity=0
        )
        model.fit(X_train, y_train)

        # Evaluate on VALIDATION set
        y_pred = model.predict(X_val)
        f1_weighted = f1_score(y_val, y_pred, average="weighted")
        return f1_weighted

    study_xgb = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler()
    )
    study_xgb.optimize(objective_xgb, n_trials=100, show_progress_bar=True)

    print("\nBest XGBoost Parameters:")
    print(study_xgb.best_params)
    print(f"Best XGBoost F1-Weighted Score: {study_xgb.best_value:.4f}")

    return study_xgb.best_params


def get_best_params(experiment_name=config.MLFLOW_EXPERIMENT_NAME) -> dict:
    """
    Get best XGBoost hyperparameters from MLflow.

    Args:
        experiment_name: MLflow experiment name
    Returns:
        dict: Best hyperparameters
    """
    try:
        best_run = mlflow.search_runs(
            experiment_names=[experiment_name], order_by=["metrics.f1_weighted DESC"]
        ).iloc[0]

        best_params = {
            k.split(".")[-1]: v
            for k, v in best_run.to_dict()["params"].items()
            if k.startswith("params.")
        }

        return best_params

    except Exception as e:
        print(f"Error fetching best params: {e}")
        return {}
