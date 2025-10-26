# src/create_dataset.py
import numpy as np
import pandas as pd
import os

np.random.seed(42)
n = 2000
age = np.random.randint(18, 80, size=n)
plan = np.random.choice(['Basic','Plus','Premium'], size=n, p=[0.45,0.35,0.20])
monthly_charges = np.round(np.random.normal(60,25,size=n),2)
monthly_charges = np.clip(monthly_charges, 15, 200)
tenure_months = np.random.randint(0,73,size=n)
international_plan = np.random.choice(['No','Yes'], size=n, p=[0.9,0.1])
num_complaints = np.random.poisson(0.3,size=n)
avg_minutes_per_month = np.round(np.random.normal(800,300,size=n),1)
avg_minutes_per_month = np.clip(avg_minutes_per_month, 50, 3000)
data_usage_gb = np.round(np.random.exponential(10,size=n),2)
data_usage_gb = np.clip(data_usage_gb, 0.1, 200)

score = (
    (1 - (tenure_months / 72)) * 1.5 +
    (monthly_charges / 100) * 0.8 +
    num_complaints * 1.2 +
    (plan == 'Basic').astype(int) * 0.6 +
    (international_plan == 'Yes').astype(int) * 0.9 +
    (data_usage_gb < 2).astype(int) * 0.5 +
    (avg_minutes_per_month < 300).astype(int) * 0.4
)
prob = 1 / (1 + np.exp(- (score - 1.5)))
churn = np.random.binomial(1, prob)

df = pd.DataFrame({
    'customer_id': [f"CUST{100000+i}" for i in range(n)],
    'age': age,
    'plan': plan,
    'monthly_charges': monthly_charges,
    'tenure_months': tenure_months,
    'international_plan': international_plan,
    'num_complaints': num_complaints,
    'avg_minutes_per_month': avg_minutes_per_month,
    'data_usage_gb': data_usage_gb,
    'churn': churn
})

out_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, 'telecom_churn_dataset.csv')
df.to_csv(out_path, index=False)
print("Wrote dataset to:", out_path)
print("Rows:", len(df))
