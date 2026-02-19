import pandas as pd
from sklearn.discriminant_analysis import StandardScaler
from sklearn.model_selection import train_test_split
import config


def load_and_prep_data(data_path: str) -> tuple:
    """
    Load and prepare the fetal health dataset for modeling.

    Args:
        data_path (str): Path to the raw fetal health dataset
    Returns:
        tuple: Prepared training, validation, and test sets along with column names and class distribution
    """
    data = pd.read_csv(data_path)

    # Assigning values to features as X and target as y
    X_temp = data.drop(["fetal_health"], axis=1)
    y = (
        data["fetal_health"] - 1
    )  # Convert classes from [1,2,3] to [0,1,2] for XGBoost compatibility

    # Get unique class labels
    labels = sorted(y.unique().tolist())

    # Class distribution info
    class_dist = y.value_counts().to_dict()

    # Set up a standard scaler for the features
    col_names = list(X_temp.columns)
    s_scaler = StandardScaler()
    X = s_scaler.fit_transform(X_temp)
    X = pd.DataFrame(X, columns=col_names)

    # Split the data into training, validation, and test sets (60% train, 20% val, 20% test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.40, random_state=42, stratify=y
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    return X_train, y_train, X_val, y_val, X_test, y_test, col_names, class_dist, labels


if __name__ == "__main__":
    # Example usage
    data_dict = load_and_prep_data(config.FETAL_HEALTH_CSV)
    print(data_dict["class_dist"])
