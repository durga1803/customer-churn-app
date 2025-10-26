# webapp/app.py
from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import os
import numpy as np

app = Flask(__name__, template_folder='templates')

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'model', 'model.pkl')
SCALER_PATH = os.path.join(os.path.dirname(__file__), '..', 'model', 'scaler.joblib')

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

@app.route('/')
def index():
    return render_template('index.html')

def preprocess_input(data):
    # data: dict with age, plan, monthly_charges, tenure_months, international_plan, num_complaints, avg_minutes_per_month, data_usage_gb
    plan_map = {'Basic': 0, 'Plus': 1, 'Premium': 2}
    df = pd.DataFrame([data])
    df['plan_code'] = df['plan'].map(plan_map).fillna(0).astype(int)
    df['is_international'] = (df['international_plan'] == 'Yes').astype(int)
    df = df.drop(columns=['plan','international_plan'])
    # scale numeric columns (must match training order)
    numeric_cols = list(scaler.feature_names_in_)
    X_num = scaler.transform(df[numeric_cols])
    return X_num

@app.route('/predict', methods=['POST'])
def predict():
    payload = request.form.to_dict()
    # convert types
    payload['age'] = int(payload.get('age', 30))
    payload['monthly_charges'] = float(payload.get('monthly_charges', 50.0))
    payload['tenure_months'] = int(payload.get('tenure_months', 12))
    payload['num_complaints'] = int(payload.get('num_complaints', 0))
    payload['avg_minutes_per_month'] = float(payload.get('avg_minutes_per_month', 800.0))
    payload['data_usage_gb'] = float(payload.get('data_usage_gb', 5.0))
    payload['plan'] = payload.get('plan', 'Basic')
    payload['international_plan'] = payload.get('international_plan', 'No')
    X = preprocess_input(payload)
    proba = model.predict_proba(X)[:,1][0]
    return jsonify({"churn_probability": float(proba)})

if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=5000)
