from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)
model = joblib.load("model.joblib")

FEATURES = [
    "age", "weight", "hemoglobin",
    "systolic_bp", "diastolic_bp",
    "recent_illness", "medication", "months_since_donation"
]

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/form", methods=["GET", "POST"])
def form():
    result = None
    reason = None

    if request.method == "POST":
        data = {
            "age": float(request.form["age"]),
            "weight": float(request.form["weight"]),
            "hemoglobin": float(request.form["hemoglobin"]),
            "systolic_bp": float(request.form["systolic_bp"]),
            "diastolic_bp": float(request.form["diastolic_bp"]),
            "recent_illness": int(request.form["recent_illness"]),
            "medication": int(request.form["medication"]),
            "months_since_donation": float(request.form["months_since_donation"]),
        }

        X = pd.DataFrame([data], columns=FEATURES)
        prediction = int(model.predict(X)[0])
        probability = float(model.predict_proba(X)[0][1])

        result = "Likely eligible for further screening" if prediction == 1 else "Likely not eligible"
        reason = f"Model confidence for the eligible class: {probability * 100:.1f}%."

    return render_template("form.html", result=result, reason=reason)

if __name__ == "__main__":
    app.run(debug=True)
