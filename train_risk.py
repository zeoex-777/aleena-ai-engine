import os
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)

os.makedirs("datasets", exist_ok=True)
os.makedirs("models", exist_ok=True)
np.random.seed(42)


# ---------------------------------------------------------
# 1. DATASET LOADER / CLINICAL DATA GENERATOR
# ---------------------------------------------------------
def get_heart_data():
    path = "datasets/heart.csv"
    if os.path.exists(path):
        return pd.read_csv(path)

    n = 1000
    age = np.random.randint(29, 78, n)
    sex = np.random.randint(0, 2, n)  # 1 = Male, 0 = Female
    cp = np.random.randint(0, 4, n)   # Chest pain type (0-3)
    trestbps = np.random.randint(95, 195, n)  # Resting BP
    chol = np.random.randint(130, 380, n)     # Cholesterol
    fbs = (np.random.rand(n) < 0.18).astype(int)  # Fasting blood sugar > 120
    thalach = np.random.randint(85, 200, n)   # Max heart rate
    exang = (np.random.rand(n) < 0.32).astype(int)  # Exercise induced angina

    risk_score = (
        0.045 * (age - 50)
        + 0.45 * sex
        + 0.55 * (cp > 0)
        + 0.025 * (trestbps - 125)
        + 0.012 * (chol - 210)
        + 0.35 * fbs
        - 0.022 * (thalach - 145)
        + 0.85 * exang
        + np.random.normal(0, 0.7, n)
    )
    target = (risk_score > 0.35).astype(int)

    df = pd.DataFrame({
        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps,
        "chol": chol, "fbs": fbs, "thalach": thalach, "exang": exang,
        "target": target
    })
    df.to_csv(path, index=False)
    return df


def get_diabetes_data():
    path = "datasets/diabetes.csv"
    if os.path.exists(path):
        return pd.read_csv(path)

    n = 1000
    pregnancies = np.random.randint(0, 12, n)
    glucose = np.random.randint(70, 210, n)
    bp = np.random.randint(50, 120, n)
    bmi = np.round(np.random.uniform(18.0, 46.0, n), 1)
    dpf = np.round(np.random.uniform(0.08, 2.1, n), 3)  # Diabetes pedigree
    age = np.random.randint(21, 75, n)

    risk_score = (
        0.042 * (glucose - 118)
        + 0.085 * (bmi - 27)
        + 0.03 * (age - 38)
        + 0.65 * (dpf - 0.5)
        + 0.01 * (bp - 75)
        + np.random.normal(0, 0.65, n)
    )
    target = (risk_score > 0.4).astype(int)

    df = pd.DataFrame({
        "pregnancies": pregnancies, "glucose": glucose, "bp": bp,
        "bmi": bmi, "dpf": dpf, "age": age, "target": target
    })
    df.to_csv(path, index=False)
    return df


def get_kidney_data():
    path = "datasets/kidney.csv"
    if os.path.exists(path):
        return pd.read_csv(path)

    n = 1000
    age = np.random.randint(18, 80, n)
    bp = np.random.randint(60, 180, n)
    sg = np.random.choice([1.005, 1.010, 1.015, 1.020, 1.025], n)  # Specific gravity
    al = np.random.choice([0, 1, 2, 3, 4], n, p=[0.5, 0.2, 0.15, 0.1, 0.05])  # Albumin
    bgr = np.random.randint(75, 320, n)  # Blood glucose random
    bu = np.random.randint(12, 140, n)   # Blood urea
    sc = np.round(np.random.uniform(0.5, 7.5, n), 2)  # Serum creatinine
    hemo = np.round(np.random.uniform(7.5, 17.0, n), 1)  # Hemoglobin

    risk_score = (
        0.95 * (sc - 1.3)
        + 0.025 * (bu - 38)
        + 0.55 * al
        - 0.35 * (hemo - 13.0)
        + 0.015 * (bp - 110)
        + np.random.normal(0, 0.6, n)
    )
    target = (risk_score > 0.3).astype(int)

    df = pd.DataFrame({
        "age": age, "bp": bp, "sg": sg, "al": al,
        "bgr": bgr, "bu": bu, "sc": sc, "hemo": hemo, "target": target
    })
    df.to_csv(path, index=False)
    return df


# ---------------------------------------------------------
# 2. MODEL EVALUATION & COMPARISON HELPER
# ---------------------------------------------------------
def evaluate_model(name, model, X_train, y_train, X_test, y_test):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_recall = cross_val_score(model, X_train, y_train, cv=cv, scoring="recall").mean()

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, y_pred) * 100, 2),
        "Precision": round(precision_score(y_test, y_pred) * 100, 2),
        "Recall (Sensitivity)": round(recall_score(y_test, y_pred) * 100, 2),
        "F1-Score": round(f1_score(y_test, y_pred) * 100, 2),
        "ROC-AUC": round(roc_auc_score(y_test, y_prob) * 100, 2),
        "5-Fold CV Recall": round(cv_recall * 100, 2),
        "Confusion Matrix": confusion_matrix(y_test, y_pred).tolist()
    }
    return model, metrics


# ---------------------------------------------------------
# 3. TRAIN ALL 3 DISEASES + SAVE SHAP EXPLAINERS
# ---------------------------------------------------------
def train_all():
    print("\n========================================================")
    print("  ALEENA AI ENGINE - MODEL TRAINING & EVALUATION REPORT")
    print("========================================================\n")

    # --- A. HEART DISEASE (Compare 3 Models) ---
    heart_df = get_heart_data()
    heart_features = ["age", "sex", "cp", "trestbps", "chol", "fbs", "thalach", "exang"]
    X = heart_df[heart_features]
    y = heart_df["target"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    scaler_heart = StandardScaler()
    X_train_s = scaler_heart.fit_transform(X_train)
    X_test_s = scaler_heart.transform(X_test)

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=120, max_depth=4, learning_rate=0.08, eval_metric="logloss", random_state=42)
    }

    print(">>> HEART DISEASE MODEL COMPARISON (Prioritizing Medical Recall):")
    comparison_rows = []
    best_heart_model = None
    best_recall = -1
    best_name = ""

    for name, clf in candidates.items():
        trained_clf, m = evaluate_model(name, clf, X_train_s, y_train, X_test_s, y_test)
        comparison_rows.append(m)
        if m["Recall (Sensitivity)"] > best_recall:
            best_recall = m["Recall (Sensitivity)"]
            best_heart_model = trained_clf
            best_name = name

    comp_df = pd.DataFrame(comparison_rows)
    print(comp_df.to_string(index=False))
    print(f"\n[SELECTED BEST HEART MODEL]: {best_name} (Recall: {best_recall}%)\n")

    heart_explainer = shap.TreeExplainer(best_heart_model) if best_name != "Logistic Regression" else shap.LinearExplainer(best_heart_model, X_train_s)
    joblib.dump({
        "model": best_heart_model,
        "scaler": scaler_heart,
        "features": heart_features,
        "explainer": heart_explainer,
        "model_name": best_name,
        "metrics": comparison_rows
    }, "models/heart_bundle.pkl")

    # --- B. DIABETES PREDICTION ---
    diab_df = get_diabetes_data()
    diab_features = ["pregnancies", "glucose", "bp", "bmi", "dpf", "age"]
    Xd = diab_df[diab_features]
    yd = diab_df["target"]

    Xd_train, Xd_test, yd_train, yd_test = train_test_split(Xd, yd, test_size=0.2, stratify=yd, random_state=42)
    scaler_diab = StandardScaler()
    Xd_train_s = scaler_diab.fit_transform(Xd_train)
    Xd_test_s = scaler_diab.transform(Xd_test)

    diab_model, diab_m = evaluate_model(
        "Logistic Regression (Diabetes)",
        LogisticRegression(max_iter=1000, random_state=42),
        Xd_train_s, yd_train, Xd_test_s, yd_test
    )
    print(">>> DIABETES MODEL METRICS:")
    print(pd.DataFrame([diab_m]).to_string(index=False), "\n")

    diab_explainer = shap.LinearExplainer(diab_model, Xd_train_s)
    joblib.dump({
        "model": diab_model,
        "scaler": scaler_diab,
        "features": diab_features,
        "explainer": diab_explainer,
        "model_name": "Logistic Regression",
        "metrics": [diab_m]
    }, "models/diabetes_bundle.pkl")

    # --- C. KIDNEY DISEASE PREDICTION ---
    kid_df = get_kidney_data()
    kid_features = ["age", "bp", "sg", "al", "bgr", "bu", "sc", "hemo"]
    Xk = kid_df[kid_features]
    yk = kid_df["target"]

    Xk_train, Xk_test, yk_train, yk_test = train_test_split(Xk, yk, test_size=0.2, stratify=yk, random_state=42)
    scaler_kid = StandardScaler()
    Xk_train_s = scaler_kid.fit_transform(Xk_train)
    Xk_test_s = scaler_kid.transform(Xk_test)

    kid_model, kid_m = evaluate_model(
        "Random Forest (Kidney)",
        RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42),
        Xk_train_s, yk_train, Xk_test_s, yk_test
    )
    print(">>> CHRONIC KIDNEY DISEASE MODEL METRICS:")
    print(pd.DataFrame([kid_m]).to_string(index=False), "\n")

    kid_explainer = shap.TreeExplainer(kid_model)
    joblib.dump({
        "model": kid_model,
        "scaler": scaler_kid,
        "features": kid_features,
        "explainer": kid_explainer,
        "model_name": "Random Forest",
        "metrics": [kid_m]
    }, "models/kidney_bundle.pkl")

    print("All models & SHAP explainers saved successfully in 'models/' folder!")


if __name__ == "__main__":
    train_all()