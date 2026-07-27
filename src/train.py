import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# ==========================================
# Load Processed Dataset
# ==========================================

X_train = pd.read_csv("data/processed/X_train.csv")
X_test = pd.read_csv("data/processed/X_test.csv")

y_train = pd.read_csv("data/processed/y_train.csv").values.ravel()
y_test = pd.read_csv("data/processed/y_test.csv").values.ravel()

print("Datasets Loaded Successfully!")

# ==========================================
# MLflow Experiment
# ==========================================

mlflow.set_experiment("Hotel Booking Cancellation Prediction")


# ==========================================
# Training Function
# ==========================================

def train_and_log(model, model_name, register_model=False):

    with mlflow.start_run(run_name=model_name):

        # -----------------------
        # Train
        # -----------------------

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        # -----------------------
        # Metrics
        # -----------------------

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions)
        recall = recall_score(y_test, predictions)
        f1 = f1_score(y_test, predictions)
        roc_auc = roc_auc_score(y_test, probabilities)

        # -----------------------
        # Print Results
        # -----------------------

        print("\n" + "=" * 60)
        print(model_name)
        print("=" * 60)

        print(f"Accuracy : {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall   : {recall:.4f}")
        print(f"F1 Score : {f1:.4f}")
        print(f"ROC AUC  : {roc_auc:.4f}")

        print("\nConfusion Matrix")
        print(confusion_matrix(y_test, predictions))

        print("\nClassification Report")
        print(classification_report(y_test, predictions))

        # -----------------------
        # MLflow Logging
        # -----------------------

        mlflow.log_param("Model", model_name)

        mlflow.log_metric("Accuracy", accuracy)
        mlflow.log_metric("Precision", precision)
        mlflow.log_metric("Recall", recall)
        mlflow.log_metric("F1 Score", f1)
        mlflow.log_metric("ROC AUC", roc_auc)

        # -----------------------
        # Register Production Model
        # -----------------------

        if register_model:

            print("\nRegistering Production Model...")

            mlflow.sklearn.log_model(
                sk_model=model,
                name=model_name,
                registered_model_name="hotel_booking_cancellation_model"
            )

        else:

            mlflow.sklearn.log_model(
                sk_model=model,
                name=model_name
            )

        return accuracy


# ==========================================
# Logistic Regression
# ==========================================

train_and_log(
    LogisticRegression(max_iter=1000),
    "Logistic Regression"
)

# ==========================================
# Decision Tree
# ==========================================

train_and_log(
    DecisionTreeClassifier(
        random_state=42
    ),
    "Decision Tree"
)

# ==========================================
# Original Random Forest
# ==========================================

original_rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

original_accuracy = train_and_log(
    original_rf,
    "Random Forest"
)

print("\n" + "=" * 60)
print("Hyperparameter Tuning - Random Forest")
print("=" * 60)

param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [10, 20, None],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2]
}

grid_search = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_grid=param_grid,
    cv=3,
    scoring="accuracy",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

best_rf = grid_search.best_estimator_

print("\nBest Parameters:")
print(grid_search.best_params_)
# ==========================================
# Evaluate Tuned Random Forest
# ==========================================

tuned_accuracy = train_and_log(
    best_rf,
    "Random Forest Tuned"
)

# ==========================================
# Compare Models
# ==========================================

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(f"Original Random Forest Accuracy : {original_accuracy:.4f}")
print(f"Tuned Random Forest Accuracy    : {tuned_accuracy:.4f}")

# ==========================================
# Register Best Model Automatically
# ==========================================

if tuned_accuracy > original_accuracy:

    print("\nImproved model found.")
    print("Replacing Production Model with Tuned Random Forest...")

    with mlflow.start_run(run_name="Production Model - Tuned Random Forest"):

        mlflow.sklearn.log_model(
            sk_model=best_rf,
            name="Random Forest Tuned",
            registered_model_name="hotel_booking_cancellation_model"
        )

        mlflow.log_metric("Accuracy", tuned_accuracy)

else:

    print("\nOriginal Random Forest is still the best model.")
    print("Keeping the existing Production Model...")

    with mlflow.start_run(run_name="Production Model - Random Forest"):

        mlflow.sklearn.log_model(
            sk_model=original_rf,
            name="Random Forest",
            registered_model_name="hotel_booking_cancellation_model"
        )

        mlflow.log_metric("Accuracy", original_accuracy)

print("\n" + "=" * 60)
print("PROJECT COMPLETED SUCCESSFULLY!")
print("=" * 60)

print("\nSummary")
print("--------")
print("1. Logistic Regression trained.")
print("2. Decision Tree trained.")
print("3. Random Forest trained.")
print("4. Random Forest improved using GridSearchCV.")
print("5. Original and Tuned models compared.")
print("6. Best model automatically registered in MLflow.")
print("7. Production model ready for inference.")