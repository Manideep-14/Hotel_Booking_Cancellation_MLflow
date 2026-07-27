# Hotel Booking Cancellation Prediction using MLflow

## Project Overview

This project predicts whether a hotel booking will be cancelled using Machine Learning models. The complete ML pipeline includes data preprocessing, model training, experiment tracking with MLflow, model registration, and inference.

---

## Dataset

Dataset: Hotel Bookings Updated 2024

Target Variable:
- is_canceled

Features include:
- Lead Time
- Hotel Type
- Meal
- Country
- Market Segment
- Deposit Type
- Customer Type
- ADR
- Previous Cancellations
- Special Requests
- and more.

---

## Project Structure

```
Hotel_Booking_Cancellation_MLflow
│
├── data/
│   ├── raw/
│   └── processed/
│
├── mlruns/
├── notebooks/
├── reports/
├── screenshots/
│
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   └── inference.py
│
├── README.md
├── requirements.txt
└── mlflow.db
```

---

## Machine Learning Models

The following models were trained and compared:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

---

## Model Performance

| Model | Accuracy | ROC-AUC |
|--------|----------|---------|
| Logistic Regression | 78.15% | 0.8336 |
| Decision Tree | 82.74% | 0.8162 |
| Random Forest | **87.64%** | **0.9467** |
| XGBoost | 86.19% | 0.9392 |

Random Forest achieved the best performance and was selected as the production model.

---

## MLflow Features

- Experiment Tracking
- Metrics Logging
- Model Registry
- Model Versioning
- Model Comparison
- Production Model Registration

---

## Inference

The trained model can predict whether a new booking will be cancelled using `inference.py`.

Example Output:

```
Prediction: [0]
Booking will likely NOT be Cancelled.
```

---

## Technologies Used

- Python
- Pandas
- Scikit-learn
- XGBoost
- MLflow
- VS Code

---

## Future Improvements

- Hyperparameter Tuning
- Flask/FastAPI Deployment
- Docker Containerization
- Cloud Deployment