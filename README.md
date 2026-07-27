# Hotel Booking Cancellation Prediction using MLflow

## Project Overview

This project predicts whether a hotel booking will be cancelled using Machine Learning. The project demonstrates the complete Machine Learning lifecycle using MLflow, including data preprocessing, model training, experiment tracking, model registration, model improvement through hyperparameter tuning, and inference.

---

## Dataset

**Dataset:** Hotel Booking Cancellation Dataset

The dataset contains hotel booking information such as:

- Lead Time
- Number of Adults
- Number of Children
- Market Segment
- Deposit Type
- Average Daily Rate (ADR)
- Previous Cancellations
- Booking Changes
- Customer Type
- Special Requests
- City
- And other booking-related features.

Target Variable:

- `is_canceled`
    - 0 = Booking Not Cancelled
    - 1 = Booking Cancelled

---

## Project Structure

```
Hotel_Booking_Cancellation_MLflow/

│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   └── 01_eda.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   └── inference.py
│
├── screenshots/
├── reports/
├── models/
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- MLflow
- Git
- GitHub
- VS Code

---

## Machine Learning Workflow

### 1. Data Preprocessing

- Missing value handling
- Label Encoding
- Train-Test Split
- Feature preparation

---

### 2. Models Trained

The following Machine Learning models were trained and evaluated:

- Logistic Regression
- Decision Tree
- Random Forest
- Tuned Random Forest (GridSearchCV)

---

### 3. Model Evaluation

Models were evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC Score

---

### 4. Best Model Selection

Random Forest achieved the best overall performance and was selected as the production model.

---

### 5. Model Improvement

The Random Forest model was further improved using GridSearchCV hyperparameter tuning.

Optimized Parameters included:

- Number of Trees
- Maximum Depth
- Minimum Samples Split
- Minimum Samples Leaf

The tuned model was compared with the original Random Forest model.

If the tuned model performed better, it was automatically registered as the latest version in MLflow Model Registry.

This demonstrates the Machine Learning lifecycle and model versioning.

---

### 6. MLflow Features Used

- Experiment Tracking
- Run Comparison
- Metric Logging
- Parameter Logging
- Model Logging
- Model Registry
- Model Versioning

---

### 7. Inference

The trained production model can predict whether a hotel booking is likely to be cancelled using new booking information.

Example Output:

```
Prediction: [0]

Booking will likely NOT be Cancelled.
```

---

## Performance Metrics

The final model achieved approximately:

| Metric | Score |
|---------|--------|
| Accuracy | 87.5% |
| Precision | 87.7% |
| Recall | 77.0% |
| F1 Score | 82.0% |
| ROC-AUC | 94.7% |

---

## How to Run

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

### Preprocess Data

```bash
python src/preprocessing.py
```

---

### Train Models

```bash
python src/train.py
```

---

### Run Inference

```bash
python src/inference.py
```

---

## MLflow UI

Start MLflow UI:

```bash
mlflow ui
```

Open:

```
http://127.0.0.1:5000
```

---

## GitHub Repository

The complete project, including source code, documentation, and screenshots, is maintained on GitHub.

---

## Author

Manideep Thammaiahgari Chowdegowd

MSc Applied Data Science and Artificial Intelligence

SRH University of Applied Sciences

Hamburg, Germany

---

## Conclusion

This project demonstrates a complete production-style Machine Learning workflow using MLflow.

The project includes:

- Data preprocessing
- Multiple ML models
- Model comparison
- Hyperparameter tuning
- Model registration
- Model versioning
- Automatic production model replacement
- Inference using the registered production model

This showcases the complete Machine Learning lifecycle from data preparation to deployment-ready model management.