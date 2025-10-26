# src/train_model.py
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, accuracy_score
from data_prep import load_data, basic_clean, feature_engineer, split_X_y, prepare_for_model
import os
import sys
sys.path.append(os.path.dirname(__file__))

DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'telecom_churn_dataset.csv')
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'model', 'model.pkl')
SCALER_PATH = os.path.join(os.path.dirname(__file__), '..', 'model', 'scaler.joblib')

def train():
    df = load_data(DATA_PATH)
    df = basic_clean(df)
    df = feature_engineer(df)
    X_raw, y = split_X_y(df)
    # prepare numeric features (fit scaler)
    X_num, scaler, num_cols = prepare_for_model(pd.concat([X_raw, y], axis=1), scaler_path=SCALER_PATH, fit_scaler=True)
    X_train, X_test, y_train, y_test = train_test_split(X_num, y, test_size=0.2, random_state=42, stratify=y)
    clf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    probs = clf.predict_proba(X_test)[:,1]
    print("Accuracy:", accuracy_score(y_test, preds))
    print("ROC-AUC:", roc_auc_score(y_test, probs))
    print(classification_report(y_test, preds))
    joblib.dump(clf, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")

if __name__ == "__main__":
    train()
