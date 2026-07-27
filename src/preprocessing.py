"""
Hotel Booking Cancellation Prediction
Data Preprocessing
"""

import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("data/raw/hotel_bookings_updated_2024.csv")

print("Dataset Loaded Successfully!")
print("Shape:", df.shape)

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# -----------------------------
# Handle Missing Values
# -----------------------------

# Fill missing values in children
df["children"] = df["children"].fillna(0)

# Fill missing values in country
df["country"] = df["country"].fillna("Unknown")

# Fill missing values in agent
df["agent"] = df["agent"].fillna(0)

# Drop company column
df.drop(columns=["company"], inplace=True)

print("\nMissing values after preprocessing:")
print(df.isnull().sum())

# -----------------------------
# Remove Data Leakage Columns
# -----------------------------

df.drop(
    columns=[
        "reservation_status",
        "reservation_status_date"
    ],
    inplace=True
)

print("\nShape after removing leakage columns:")
print(df.shape)

# -----------------------------
# Encode Categorical Columns
# -----------------------------

label_encoder = LabelEncoder()

categorical_columns = [
    "hotel",
    "arrival_date_month",
    "meal",
    "country",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "assigned_room_type",
    "deposit_type",
    "customer_type",
    "city"
]

for column in categorical_columns:
    df[column] = label_encoder.fit_transform(df[column])

print("\nCategorical columns encoded successfully!")
print(df.head())

# -----------------------------
# Split Features and Target
# -----------------------------

X = df.drop("is_canceled", axis=1)
y = df["is_canceled"]

print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)

# -----------------------------
# Train-Test Split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTrain-Test Split Completed!")
print("X_train:", X_train.shape)
print("X_test :", X_test.shape)
print("y_train:", y_train.shape)
print("y_test :", y_test.shape)

# -----------------------------
# Save Processed Data
# -----------------------------

X_train.to_csv("data/processed/X_train.csv", index=False)
X_test.to_csv("data/processed/X_test.csv", index=False)
y_train.to_csv("data/processed/y_train.csv", index=False)
y_test.to_csv("data/processed/y_test.csv", index=False)

print("\nProcessed datasets saved successfully!")
