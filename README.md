# Blood Donation Eligibility AI — Educational Prototype

A small Flask + scikit-learn project that demonstrates how a machine-learning classifier can estimate whether an entered donor profile is **likely eligible for further screening**.

## Important medical disclaimer

This is an educational software project, not a medical device or medical advice. The model is trained on a **synthetic prototype dataset** created for learning. It must not be used to decide whether a real person can donate blood. Actual eligibility must be determined by a qualified blood-donation professional using current local rules and screening procedures.

## Tech stack

- Python
- Flask
- Pandas
- scikit-learn
- Logistic Regression
- HTML/CSS

## How it works

1. A user enters a donor profile.
2. Flask receives the form data.
3. The trained Logistic Regression pipeline predicts class 0 or 1.
4. The app displays a prototype result and model probability.
5. The result explicitly says that professional screening is still required.

## Run locally

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the prototype model:

```bash
python train_model.py
```

Start the Flask app:

```bash
python app.py
```

Then open the local address shown by Flask.

## Project structure

```text
blood_donation_eligibility_ai/
├── app.py
├── train_model.py
├── model.joblib
├── requirements.txt
├── README.md
├── data/
│   └── donation_eligibility.csv
├── templates/
│   └── index.html
└── static/
    └── style.css
```
