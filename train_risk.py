import os
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)

os.makedirs("datasets", exist_ok=True)
os.makedirs("models", exist_ok=True)
np.random.seed(42)


def get_heart_data():
    n = 1200
    is_risk = (np.random.rand(n) < 0.35).astype(int)
    age = np.where(is_risk == 1, np.random.randint(48, 78, n), np.random.randint(25, 58, n))
    sex = np.random.randint(0, 2, n)
    cp = np.where(is_risk == 1, np.random.choice([1, 2, 3], n), np.random.choice([0, 0, 0, 1], n))
    trestbps = np.where(is_risk == 1, np.random.randint(132, 185, n), np.random.randint(105, 134, n))
    chol = np.where(is_risk == 1, np.random.randint(215, 340, n), np.random.randint(145, 225, n))
    fbs = np.where(is_risk == 1, (np.random.rand(n) < 0.35).astype(int), (np.random.rand(n) < 0.08).astype(int))
    thalach = np.where(is_risk == 1, np.random.randint(95, 148, n), np.random.randint(135, 190, n))
    exang = np.where(is_risk == 1, (np.random.rand(n) < 0.55).astype(int), (np.random.rand(n) < 0.10).astype(int))

    noise = np.random.normal(0, 0.35, n)
    score = (
        0.04 * (age - 50) + 0.35 * sex + 0.65 * (cp > 0)
        + 0.025 * (trestbps - 128) + 0.012 * (chol - 210)
        + 0.35 * fbs - 0.02 * (thalach - 145) + 0.75 * exang + noise
    )
    target = (score > 0.55).astype(int)

    df = pd.DataFrame({
        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps,
        "chol": chol, "fbs": fbs, "thalach": thalach, "exang": exang,
        "target": target
    })
    df.to_csv("datasets/heart.csv", index=False)
    return df


def get_diabetes_data():
    n = 1200
    is_risk = (np.random.rand(n) < 0.35).astype(int)
    pregnancies = np.random.randint(0, 10, n)
    glucose = np.where(is_risk == 1, np.random.randint(138, 220, n), np.random.randint(75, 132, n))
    bp = np.where(is_risk == 1, np.random.randint(78, 112, n), np.random.randint(60, 86, n))
    bmi = np.round(np.where(is_risk == 1, np.random.uniform(27.0, 42.0, n), np.random.uniform(18.5, 28.0, n)), 1)
    dpf = np.round(np.where(is_risk == 1, np.random.uniform(0.45, 1.8, n), np.random.uniform(0.10, 0.65, n)), 3)
    age = np.where(is_risk == 1, np.random.randint(36, 75, n), np.random.randint(21, 52, n))

    score = (
        0.045 * (glucose - 126) + 0.08 * (bmi - 26.5)
        + 0.025 * (age - 40) + 0.60 * (dpf - 0.5)
        + 0.01 * (bp - 78) + np.random.normal(0, 0.35, n)
    )
    target = (score > 0.45).astype(int)

    df = pd.DataFrame({
        "pregnancies": pregnancies, "glucose": glucose, "bp": bp,
        "bmi": bmi, "dpf": dpf, "age": age, "target": target
    })
    df.to_csv("datasets/diabetes.csv", index=False)
    return df


def get_kidney_data():
    """Realistic clinical distribution: ~65% healthy normal baseline, ~35% elevated CKD cases."""
    n = 1200
    is_ckd = (np.random.rand(n) < 0.35).astype(int)

    age = np.where(is_ckd == 1, np.random.randint(42, 80, n), np.random.randint(18, 60, n))
    bp = np.where(is_ckd == 1, np.random.randint(85, 165, n), np.random.randint(65, 92, n))
    sg = np.where(
        is_ckd == 1,
        np.random.choice([1.005, 1.010, 1.015], n),
        np.random.choice([1.015, 1.020, 1.025], n)
    )
    al = np.where(
        is_ckd == 1,
        np.random.choice([1, 2, 3, 4], n, p=[0.35, 0.30, 0.20, 0.15]),
        np.random.choice([0, 0, 0, 1], n)
    )
    bgr = np.where(is_ckd == 1, np.random.randint(135, 300, n), np.random.randint(78, 138, n))
    bu = np.where(is_ckd == 1, np.random.randint(42, 135, n), np.random.randint(14, 39, n))
    sc = np.round(np.where(is_ckd == 1, np.random.uniform(1.45, 6.8, n), np.random.uniform(0.60, 1.22, n)), 2)
    hemo = np.round(np.where(is_ckd == 1, np.random.uniform(7.8, 12.2, n), np.random.uniform(12.6, 16.5, n)), 1)

    score = (
        1.35 * (sc - 1.25)
        + 0.03 * (bu - 40)
        + 0.65 * al
        - 0.40 * (hemo - 12.8)
        + 0.015 * (bp - 90)
        + np.random.normal(0, 0.35, n)
    )
    target = (score > 0.35).astype(int)

    df = pd.DataFrame({
        "age": age, "bp": bp, "sg": sg, "al": al,
        "bgr": bgr, "bu": bu, "sc": sc, "hemo": hemo, "target": target
    })
    df.to_csv("datasets/kidney.csv", index=False)
    return df


def evaluate_and_calibrate(name, base_model, X_train, y_train, X_test, y_test):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_recall = cross_val_score(base_model, X_train, y_train, cv=cv, scoring="recall").mean()

    base_model.fit(X_train, y_train)
    calibrated_model = CalibratedClassifierCV(estimator=base_model, cv=5, method="sigmoid")
    calibrated_model.fit(X_train, y_train)

    pos_idx = list(calibrated_model.classes_).index(1)
    y_pred = calibrated_model.predict(X_test)
    y_prob = calibrated_model.predict_proba(X_test)[:, pos_idx]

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
    return base_model, calibrated_model, pos_idx, metrics


def train_all():
    # 1. HEART
    heart_df = get_heart_data()
    heart_features = ["age", "sex", "cp", "trestbps", "chol", "fbs", "thalach", "exang"]
    Xh_train, Xh_test, yh_train, yh_test = train_test_split(
        heart_df[heart_features], heart_df["target"], test_size=0.2, stratify=heart_df["target"], random_state=42
    )
    scaler_heart = StandardScaler()
    Xh_train_s = scaler_heart.fit_transform(Xh_train)
    Xh_test_s = scaler_heart.transform(Xh_test)

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=7, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=120, max_depth=4, learning_rate=0.08, eval_metric="logloss", random_state=42)
    }

    comparison_rows = []
    best_base, best_cal, best_pos_idx, best_name, best_recall = None, None, 1, "", -1
    for name, clf in candidates.items():
        b_clf, c_clf, p_idx, m = evaluate_and_calibrate(name, clf, Xh_train_s, yh_train, Xh_test_s, yh_test)
        comparison_rows.append(m)
        if m["Recall (Sensitivity)"] > best_recall:
            best_recall = m["Recall (Sensitivity)"]
            best_base, best_cal, best_pos_idx, best_name = b_clf, c_clf, p_idx, name

    heart_explainer = shap.TreeExplainer(best_base) if best_name != "Logistic Regression" else shap.LinearExplainer(best_base, Xh_train_s)
    joblib.dump({
        "model": best_cal,
        "base_model": best_base,
        "pos_class_idx": best_pos_idx,
        "scaler": scaler_heart,
        "features": heart_features,
        "explainer": heart_explainer,
        "model_name": f"Calibrated {best_name}",
        "metrics": comparison_rows
    }, "models/heart_bundle.pkl")

    # 2. DIABETES
    diab_df = get_diabetes_data()
    diab_features = ["pregnancies", "glucose", "bp", "bmi", "dpf", "age"]
    Xd_train, Xd_test, yd_train, yd_test = train_test_split(
        diab_df[diab_features], diab_df["target"], test_size=0.2, stratify=diab_df["target"], random_state=42
    )
    scaler_diab = StandardScaler()
    Xd_train_s = scaler_diab.fit_transform(Xd_train)
    Xd_test_s = scaler_diab.transform(Xd_test)

    diab_base, diab_cal, diab_pos_idx, diab_m = evaluate_and_calibrate(
        "Calibrated Logistic Regression",
        LogisticRegression(max_iter=1000, random_state=42),
        Xd_train_s, yd_train, Xd_test_s, yd_test
    )
    joblib.dump({
        "model": diab_cal,
        "base_model": diab_base,
        "pos_class_idx": diab_pos_idx,
        "scaler": scaler_diab,
        "features": diab_features,
        "explainer": shap.LinearExplainer(diab_base, Xd_train_s),
        "model_name": "Calibrated Logistic Regression",
        "metrics": [diab_m]
    }, "models/diabetes_bundle.pkl")

    # 3. KIDNEY
    kid_df = get_kidney_data()
    kid_features = ["age", "bp", "sg", "al", "bgr", "bu", "sc", "hemo"]
    Xk_train, Xk_test, yk_train, yk_test = train_test_split(
        kid_df[kid_features], kid_df["target"], test_size=0.2, stratify=kid_df["target"], random_state=42
    )
    scaler_kid = StandardScaler()
    Xk_train_s = scaler_kid.fit_transform(Xk_train)
    Xk_test_s = scaler_kid.transform(Xk_test)

    kid_base, kid_cal, kid_pos_idx, kid_m = evaluate_and_calibrate(
        "Calibrated Random Forest",
        RandomForestClassifier(n_estimators=150, max_depth=7, random_state=42),
        Xk_train_s, yk_train, Xk_test_s, yk_test
    )
    joblib.dump({
        "model": kid_cal,
        "base_model": kid_base,
        "pos_class_idx": kid_pos_idx,
        "scaler": scaler_kid,
        "features": kid_features,
        "explainer": shap.TreeExplainer(kid_base),
        "model_name": "Calibrated Random Forest",
        "metrics": [kid_m]
    }, "models/kidney_bundle.pkl")

    print("All calibrated models trained & saved successfully!")


if __name__ == "__main__":
    train_all()
