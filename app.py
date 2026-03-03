from flask import Flask, render_template, request
import joblib
import pandas as pd

# ------------------------------------------------------------
# Initialize Flask App
# ------------------------------------------------------------
app = Flask(__name__)

# ------------------------------------------------------------
# Load Trained Model
# ------------------------------------------------------------
try:
    model = joblib.load("load_forecast_model.pkl")
    print("Model loaded successfully")
except Exception as e:
    print("Error loading model:", e)
    model = None

# ------------------------------------------------------------
# Feature List (Must match training)
# ------------------------------------------------------------
FEATURES = [
    'hour', 'day', 'month', 'dayofweek',
    'lag_1', 'lag_24', 'rolling_mean_24',
    'holiday', 'school'
]

# ------------------------------------------------------------
# Home (Cover Page) Route
# ------------------------------------------------------------
@app.route("/")
def home():
    return render_template("home.html")

# ------------------------------------------------------------
# Dashboard (Prediction) Route
# ------------------------------------------------------------
@app.route("/dashboard", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST" and model is not None:
        try:
            # Get form values safely
            values = [float(request.form.get(f)) for f in FEATURES]

            # Create DataFrame
            input_data = pd.DataFrame([values], columns=FEATURES)

            # Predict
            prediction = round(model.predict(input_data)[0], 2)

        except Exception as e:
            prediction = f"Error: {str(e)}"

    return render_template("index.html", prediction=prediction)

# ------------------------------------------------------------
# Details Route
# ------------------------------------------------------------
@app.route("/details")
def details():
    return render_template("details.html")

# ------------------------------------------------------------
# Contact Route
# ------------------------------------------------------------
@app.route("/contact")
def contact():
    return render_template("contact.html")

# ------------------------------------------------------------
# Run App
# ------------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)