import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Educational synthetic dataset.
# It is intentionally labeled as a prototype dataset and is NOT medical guidance.
df = pd.read_csv("data/donation_eligibility.csv")

features = [
    "age", "weight", "hemoglobin",
    "systolic_bp", "diastolic_bp",
    "recent_illness", "medication", "months_since_donation"
]

X = df[features]
y = df["eligible"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000))
])

model.fit(X_train, y_train)

predictions = model.predict(X_test)
print("Prototype accuracy:", round(accuracy_score(y_test, predictions), 3))
print(classification_report(y_test, predictions))

joblib.dump(model, "model.joblib")
print("Saved model.joblib")
