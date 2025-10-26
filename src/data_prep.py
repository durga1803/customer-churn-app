# src/data_prep.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import joblib
import os

def load_data(path):
    return pd.read_csv(path)

def basic_clean(df):
    # drop exact duplicates
    df = df.drop_duplicates().copy()
    # simple missing value treatment: fill numeric with median, categorical with mode
    for col in df.select_dtypes(include=[np.number]).columns:
        df[col] = df[col].fillna(df[col].median())
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].fillna(df[col].mode()[0])
    return df

def feature_engineer(df):
    # Example: encode plan and international_plan
    df = df.copy()
    df['is_international'] = (df['international_plan'] == 'Yes').astype(int)
    # map plan to ordered numeric (optional)
    plan_map = {'Basic': 0, 'Plus': 1, 'Premium': 2}
    df['plan_code'] = df['plan'].map(plan_map).fillna(0).astype(int)
    # drop customer_id & original plan if not required
    df = df.drop(columns=['customer_id'])
    return df

def split_X_y(df, target='churn'):
    X = df.drop(columns=[target])
    y = df[target]
    return X, y

def prepare_for_model(df, scaler_path=None, fit_scaler=True):
    df = df.copy()
    # keep numeric columns for basic model
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != 'churn']
    scaler = StandardScaler()
    if scaler_path and not fit_scaler:
        scaler = joblib.load(scaler_path)
        X_num = scaler.transform(df[numeric_cols])
    else:
        X_num = scaler.fit_transform(df[numeric_cols])
        if scaler_path:
            joblib.dump(scaler, scaler_path)
    X = pd.DataFrame(X_num, columns=numeric_cols, index=df.index)
    return X, scaler, numeric_cols

if __name__ == "__main__":
    df = load_data('../data/telecom_churn_dataset.csv')
    df = basic_clean(df)
    df = feature_engineer(df)
    X, y = split_X_y(df)
    X, scaler, cols = prepare_for_model(pd.concat([X, y], axis=1), scaler_path='../model/scaler.joblib')
    print("Prepared X shape:", X.shape)
