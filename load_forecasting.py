# ============================================================
# Electricity Load Forecasting with Anomaly Detection
# (Training + Model Saving)
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ------------------------------------------------------------
# 1. Load Dataset
# ------------------------------------------------------------
df = pd.read_csv("Electricity Load Dataset.csv")
print("Dataset loaded successfully")

# ------------------------------------------------------------
# 2. Datetime Conversion & Sorting
# ------------------------------------------------------------
df['datetime'] = pd.to_datetime(df['datetime'])
df = df.sort_values('datetime')

# ------------------------------------------------------------
# 3. Data Cleaning
# ------------------------------------------------------------
df.ffill(inplace=True)
df.drop_duplicates(inplace=True)

# ------------------------------------------------------------
# 4. Feature Engineering
# ------------------------------------------------------------
# Time features
df['hour'] = df['datetime'].dt.hour
df['day'] = df['datetime'].dt.day
df['month'] = df['datetime'].dt.month
df['dayofweek'] = df['datetime'].dt.dayofweek

# Lag features
df['lag_1'] = df['nat_demand'].shift(1)
df['lag_24'] = df['nat_demand'].shift(24)

# Rolling mean
df['rolling_mean_24'] = df['nat_demand'].rolling(24).mean()

# Drop rows created by lagging
df.dropna(inplace=True)

# ------------------------------------------------------------
# 5. Define FINAL FEATURES (IMPORTANT FIX)
# ------------------------------------------------------------
FEATURES = [
    'hour', 'day', 'month', 'dayofweek',
    'lag_1', 'lag_24', 'rolling_mean_24',
    'holiday', 'school'
]

TARGET = 'nat_demand'

# ------------------------------------------------------------
# 6. Train-Test Split (Time Series)
# ------------------------------------------------------------
train_size = int(len(df) * 0.8)

train = df.iloc[:train_size].copy()
test = df.iloc[train_size:].copy()

X_train = train[FEATURES]
y_train = train[TARGET]

X_test = test[FEATURES]
y_test = test[TARGET]

# ------------------------------------------------------------
# 7. Train Model
# ------------------------------------------------------------
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)
print("Model training completed")

# ------------------------------------------------------------
# 8. Predictions
# ------------------------------------------------------------
test.loc[:, 'predicted_load'] = model.predict(X_test)

# ------------------------------------------------------------
# 9. Model Evaluation
# ------------------------------------------------------------
mae = mean_absolute_error(y_test, test['predicted_load'])
rmse = np.sqrt(mean_squared_error(y_test, test['predicted_load']))

print(f"MAE : {mae:.2f}")
print(f"RMSE: {rmse:.2f}")

# ------------------------------------------------------------
# 10. Anomaly Detection
# ------------------------------------------------------------
test.loc[:, 'residual'] = test['nat_demand'] - test['predicted_load']

threshold = 3 * test['residual'].std()

test.loc[:, 'anomaly'] = test['residual'].apply(
    lambda x: 1 if abs(x) > threshold else 0
)

print("Total anomalies detected:", test['anomaly'].sum())

# ------------------------------------------------------------
# 11. Save Output for Power BI
# ------------------------------------------------------------
final_df = test[['datetime', 'nat_demand', 'predicted_load', 'residual', 'anomaly']]
final_df.to_csv("powerbi_output.csv", index=False)

print("powerbi_output.csv created successfully")

# ------------------------------------------------------------
# 12. Save Model
# ------------------------------------------------------------
joblib.dump(model, "load_forecast_model.pkl")
print("Model saved as load_forecast_model.pkl")

# ------------------------------------------------------------
# 13. Optional Visualization
# ------------------------------------------------------------
plt.figure(figsize=(12, 6))
plt.plot(test['datetime'], test['nat_demand'], label='Actual Load')
plt.plot(test['datetime'], test['predicted_load'], label='Predicted Load')

anomalies = test[test['anomaly'] == 1]
plt.scatter(anomalies['datetime'], anomalies['nat_demand'],
            color='red', label='Anomaly', s=10)

plt.title("Electricity Load Forecasting with Anomaly Detection")
plt.xlabel("Datetime")
plt.ylabel("Electricity Demand")
plt.legend()
plt.tight_layout()
plt.show()
