import mlflow
import pandas as pd

# ==========================================
# Load Registered Model
# ==========================================

model_uri = "models:/hotel_booking_cancellation_model/latest"

model = mlflow.pyfunc.load_model(model_uri)

print("Model Loaded Successfully!")

# ==========================================
# Sample New Booking
# ==========================================

sample = pd.DataFrame([{
    "hotel": 10,
    "lead_time": 120,
    "arrival_date_year": 2024,
    "arrival_date_month": 5,
    "arrival_date_week_number": 20,
    "arrival_date_day_of_month": 15,
    "stays_in_weekend_nights": 1,
    "stays_in_week_nights": 3,
    "adults": 2,
    "children": 0,
    "babies": 0,
    "meal": 0,
    "country": 50,
    "market_segment": 2,
    "distribution_channel": 1,
    "is_repeated_guest": 0,
    "previous_cancellations": 0,
    "previous_bookings_not_canceled": 0,
    "reserved_room_type": 1,
    "assigned_room_type": 1,
    "booking_changes": 0,
    "deposit_type": 0,
    "agent": 10,
    "days_in_waiting_list": 0,
    "customer_type": 0,
    "adr": 120.5,
    "required_car_parking_spaces": 0,
    "total_of_special_requests": 1,
    "city": 5
}])

# ==========================================
# Predict
# ==========================================

prediction = model.predict(sample)

print("\nPrediction:", prediction)

if prediction[0] == 1:
    print("Booking will likely be Cancelled.")
else:
    print("Booking will likely NOT be Cancelled.")