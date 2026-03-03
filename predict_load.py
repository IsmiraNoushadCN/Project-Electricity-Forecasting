# ============================================================
# User Input Based Electricity Load Prediction
# ============================================================

import joblib
import pandas as pd

# ------------------------------------------------------------
# 1. Load Model
# ------------------------------------------------------------
model = joblib.load("load_forecast_model.pkl")
print("Model loaded successfully")

# ------------------------------------------------------------
# 2. Feature List (MUST MATCH TRAINING)
# ------------------------------------------------------------
FEATURES = [
    'hour', 'day', 'month', 'dayofweek',
    'lag_1', 'lag_24', 'rolling_mean_24',
    'holiday', 'school'
]

# ------------------------------------------------------------
# 3. User Input
# ------------------------------------------------------------
print("\nEnter details for prediction:")

hour = int(input("Hour (0-23): "))
day = int(input("Day (1-31): "))
month = int(input("Month (1-12): "))
dayofweek = int(input("Day of week (0=Mon, 6=Sun): "))

lag_1 = float(input("Previous hour demand (lag_1): "))
lag_24 = float(input("Same hour previous day demand (lag_24): "))
rolling_mean_24 = float(input("24-hour rolling average demand: "))

holiday = int(input("Holiday? (0 = No, 1 = Yes): "))
school = int(input("School day? (0 = No, 1 = Yes): "))

# ------------------------------------------------------------
# 4. Create Input DataFrame
# ------------------------------------------------------------
input_data = pd.DataFrame([[
    hour, day, month, dayofweek,
    lag_1, lag_24, rolling_mean_24,
    holiday, school
]], columns=FEATURES)

# ------------------------------------------------------------
# 5. Prediction
# ------------------------------------------------------------
predicted_load = model.predict(input_data)

print("\n🔮 Predicted Electricity Load:")
print(f"{predicted_load[0]:.2f}")
