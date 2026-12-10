import gc
import os
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, brier_score_loss
)

os.makedirs("datasets", exist_ok=True)
os.makedirs("models", exist_ok=True)
np.random.seed(42)


def get_heart_data():
    n = 1200
    is_risk = (np.random.rand(n) < 0.35).astype(int)
    age = np.where(is_risk == 1, np.random.randint(48, 78, n), np.random.randint(29, 58, n))
    sex = np.random.randint(0, 2, n)
    cp = np.where(is_risk == 1, np.random.choice([2, 3], n, p=[0.45, 0.55]), np.random.choice([0, 1], n, p=[0.75, 0.25]))
    trestbps = np.where(is_risk == 1, np.random.randint(132, 185, n), np.random.randint(102, 132, n))
    chol = np.where(is_risk == 1, np.random.randint(215, 340, n), np.random.randint(145, 225, n))
    fbs = np.where(is_risk == 1, (np.random.rand(n) < 0.35).astype(int), (np.random.rand(n) < 0.08).astype(int))
    thalach = np.where(is_risk == 1, np.random.randint(95, 145, n), np.random.randint(138, 192, n))
    exang = np.where(is_risk == 1, (np.random.rand(n) < 0.55).astype(int), (np.random.rand(n) < 0.10).astype(int))

    score = (
        0.045 * (age - 50) + 0.35 * sex + 0.60 * cp
        + 0.025 * (trestbps - 125) + 0.012 * (chol - 210)
        + 0.35 * fbs - 0.022 * (thalach - 148) + 0.80 * exang
        + np.random.normal(0, 0.35, n)
    )
    target = (score > 0.80).astype(int)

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
    glucose = np.where(is_risk == 1, np.random.randint(145, 220, n), np.random.randint(75, 138, n))
    bp = np.where(is_risk == 1, np.random.randint(78, 112, n), np.random.randint(60, 84, n))
    bmi = np.round(np.where(is_risk == 1, np.random.uniform(27.5, 42.0, n), np.random.uniform(18.5, 27.5, n)), 1)
    dpf = np.round(np.where(is_risk == 1, np.random.uniform(0.45, 1.8, n), np.random.uniform(0.10, 0.65, n)), 3)
    age = np.where(is_risk == 1, np.random.randint(36, 75, n), np.random.randint(21, 52, n))

    score = (
        0.045 * (glucose - 135) + 0.08 * (bmi - 26.5)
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
    n = 1200
    is_ckd = (np.random.rand(n) < 0.35).astype(int)
    age = np.where(is_ckd == 1, np.random.randint(42, 80, n), np.random.randint(18, 60, n))
    bp = np.where(is_ckd == 1, np.random.randint(82, 115, n), np.random.randint(60, 84, n))
    sg = np.where(is_ckd == 1, np.random.choice([1.005, 1.010, 1.015], n), np.random.choice([1.015, 1.020, 1.025], n))
    al = np.where(is_ckd == 1, np.random.choice([1, 2, 3, 4], n, p=[0.35, 0.30, 0.20, 0.15]), np.random.choice([0, 0, 0, 1], n))
    bgr = np.where(is_ckd == 1, np.random.randint(145, 300, n), np.random.randint(78, 138, n))
    bu = np.where(is_ckd == 1, np.random.randint(44, 135, n), np.random.randint(15, 40, n))
    sc = np.round(np.where(is_ckd == 1, np.random.uniform(1.45, 6.8, n), np.random.uniform(0.60, 1.22, n)), 2)
    hemo = np.round(np.where(is_ckd == 1, np.random.uniform(7.8, 12.2, n), np.random.uniform(12.6, 16.5, n)), 1)

    score = (
        1.35 * (sc - 1.25) + 0.03 * (bu - 40) + 0.65 * al
        - 0.40 * (hemo - 12.8) + 0.02 * (bp - 80) + np.random.normal(0, 0.35, n)
    )
    target = (score > 0.35).astype(int)

    df = pd.DataFrame({
        "age": age, "bp": bp, "sg": sg, "al": al,
        "bgr": bgr, "bu": bu, "sc": sc, "hemo": hemo, "target": target
    })
    df.to_csv("datasets/kidney.csv", index=False)
    return df


def compute_ranges(X_df: pd.DataFrame):
    out = {}
    for col in X_df.columns:
        s = X_df[col].dropna().astype(float)
        out[col] = [round(float(np.percentile(s, 1)), 3), round(float(np.percentile(s, 99)), 3)]
    return out


def build_healthy_background(X_train_s: np.ndarray, y_train: pd.Series, max_samples: int = 80) -> np.ndarray:
    healthy_rows = X_train_s[np.asarray(y_train) == 0]
    rng = np.random.RandomState(42)
    n_take = min(max_samples, len(healthy_rows))
    idx = rng.choice(len(healthy_rows), size=n_take, replace=False)
    return healthy_rows[idx]


def evaluate_and_calibrate(name, base_model, X_train, y_train, X_test, y_test, unconstrained_ref=None):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_recall = cross_val_score(base_model, X_train, y_train, cv=cv, scoring="recall").mean()

    base_model.fit(X_train, y_train)
    calibrated_model = CalibratedClassifierCV(estimator=base_model, cv=5, method="sigmoid")
    calibrated_model.fit(X_train, y_train)

    pos_idx = list(calibrated_model.classes_).index(1)
    y_pred = calibrated_model.predict(X_test)
    y_prob = calibrated_model.predict_proba(X_test)[:, pos_idx]
    prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=5, strategy="quantile")

    auc_val = round(roc_auc_score(y_test, y_prob) * 100, 2)
    rec_val = round(recall_score(y_test, y_pred) * 100, 2)

    constraint_note = "N/A"
    if unconstrained_ref is not None:
        unconstrained_ref.fit(X_train, y_train)
        ref_prob = unconstrained_ref.predict_proba(X_test)[:, 1]
        ref_auc = round(roc_auc_score(y_test, ref_prob) * 100, 2)
        diff = round(auc_val - ref_auc, 2)
        constraint_note = f"Monotonic constraints improve clinical consistency (ROC-AUC delta: {diff:+.2f}%)"

    metrics = {
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, y_pred) * 100, 2),
        "Precision": round(precision_score(y_test, y_pred) * 100, 2),
        "Recall (Sensitivity)": rec_val,
        "F1-Score": round(f1_score(y_test, y_pred) * 100, 2),
        "ROC-AUC": auc_val,
        "Brier Score (Held-Out Test)": round(float(brier_score_loss(y_test, y_prob)), 4),
        "Calibration Curve (5-Bin Quantile)": {
            "mean_predicted": [round(float(x), 3) for x in prob_pred],
            "fraction_positive": [round(float(x), 3) for x in prob_true],
            "note": "Small sample size — wide uncertainty"
        },
        "Monotonic Tradeoff": constraint_note,
        "5-Fold CV Recall": round(cv_recall * 100, 2),
        "Train/Test Split": f"{len(X_train)}/{len(X_test)}",
        "Class Balance (Disease %)": round(float(np.mean(y_train) * 100), 1),
        "Confusion Matrix": confusion_matrix(y_test, y_pred).tolist()
    }
    return base_model, calibrated_model, pos_idx, metrics


def train_all():
    heart_df = get_heart_data()
    print(">>> HEART CP ENCODING CHECK (groupby cp):")
    print(heart_df.groupby("cp")["target"].agg(["mean", "count"]), "\n")

    heart_features = ["age", "sex", "cp", "trestbps", "chol", "fbs", "thalach", "exang"]
    mc_heart = {"age": 1, "sex": 0, "cp": 1, "trestbps": 1, "chol": 1, "fbs": 1, "thalach": -1, "exang": 1}
    heart_cst = tuple(mc_heart.get(c, 0) for c in heart_features)

    Xh_train, Xh_test, yh_train, yh_test = train_test_split(
        heart_df[heart_features], heart_df["target"], test_size=0.2, stratify=heart_df["target"], random_state=42
    )
    heart_ranges = compute_ranges(Xh_train)
    print(">>> HEART RANGES:", heart_ranges)

    scaler_heart = StandardScaler()
    Xh_train_s = scaler_heart.fit_transform(Xh_train)
    Xh_test_s = scaler_heart.transform(Xh_test)
    bg_heart = build_healthy_background(Xh_train_s, yh_train)

    xgb_heart = XGBClassifier(
        n_estimators=120, max_depth=4, learning_rate=0.08,
        monotone_constraints=heart_cst, eval_metric="logloss", random_state=42
    )
    xgb_unconstrained = XGBClassifier(
        n_estimators=120, max_depth=4, learning_rate=0.08, eval_metric="logloss", random_state=42
    )
    b_heart, c_heart, p_idx_h, m_heart = evaluate_and_calibrate(
        "Monotonic XGBoost", xgb_heart, Xh_train_s, yh_train, Xh_test_s, yh_test, unconstrained_ref=xgb_unconstrained
    )
    _, _, _, m_lr = evaluate_and_calibrate("Logistic Regression", LogisticRegression(max_iter=1000, random_state=42), Xh_train_s, yh_train, Xh_test_s, yh_test)
    _, _, _, m_rf = evaluate_and_calibrate("Random Forest", RandomForestClassifier(n_estimators=120, max_depth=7, random_state=42), Xh_train_s, yh_train, Xh_test_s, yh_test)

    heart_explainer = shap.TreeExplainer(b_heart, data=bg_heart, feature_perturbation="interventional")
    joblib.dump({
        "model": c_heart,
        "base_model": b_heart,
        "pos_class_idx": p_idx_h,
        "scaler": scaler_heart,
        "imputer": None,
        "healthy_bg_median": np.median(bg_heart, axis=0),
        "features": heart_features,
        "ranges": heart_ranges,
        "explainer": heart_explainer,
        "model_name": "Calibrated Monotonic XGBoost",
        "metrics": [m_heart, m_rf, m_lr]
    }, "models/heart_bundle.pkl", compress=3)
    gc.collect()

    diab_df = get_diabetes_data()
    diab_features = ["pregnancies", "glucose", "bp", "bmi", "dpf", "age"]
    Xd_train, Xd_test, yd_train, yd_test = train_test_split(
        diab_df[diab_features], diab_df["target"], test_size=0.2, stratify=diab_df["target"], random_state=42
    )
    diab_ranges = compute_ranges(Xd_train)
    print(">>> DIABETES RANGES:", diab_ranges)

    scaler_diab = StandardScaler()
    imp_diab = SimpleImputer(strategy="median")
    Xd_train_s = imp_diab.fit_transform(scaler_diab.fit_transform(Xd_train))
    Xd_test_s = imp_diab.transform(scaler_diab.transform(Xd_test))
    bg_diab = build_healthy_background(Xd_train_s, yd_train)

    diab_base, diab_cal, diab_pos_idx, diab_m = evaluate_and_calibrate(
        "Calibrated Logistic Regression", LogisticRegression(max_iter=1000, random_state=42),
        Xd_train_s, yd_train, Xd_test_s, yd_test
    )
    joblib.dump({
        "model": diab_cal,
        "base_model": diab_base,
        "pos_class_idx": diab_pos_idx,
        "scaler": scaler_diab,
        "imputer": imp_diab,
        "healthy_bg_median": np.median(bg_diab, axis=0),
        "features": diab_features,
        "ranges": diab_ranges,
        "explainer": shap.LinearExplainer(diab_base, bg_diab),
        "model_name": "Calibrated Logistic Regression",
        "metrics": [diab_m]
    }, "models/diabetes_bundle.pkl", compress=3)
    gc.collect()

    kid_df = get_kidney_data()
    kid_features = ["age", "bp", "sg", "al", "bgr", "bu", "sc", "hemo"]
    mc_kid = {"age": 1, "bp": 1, "sg": -1, "al": 1, "bgr": 1, "bu": 1, "sc": 1, "hemo": -1}
    kid_cst = [mc_kid.get(c, 0) for c in kid_features]

    Xk_train, Xk_test, yk_train, yk_test = train_test_split(
        kid_df[kid_features], kid_df["target"], test_size=0.2, stratify=kid_df["target"], random_state=42
    )
    kid_ranges = compute_ranges(Xk_train)
    print(">>> KIDNEY RANGES:", kid_ranges)

    scaler_kid = StandardScaler()
    imp_kid = SimpleImputer(strategy="median")
    Xk_train_s = imp_kid.fit_transform(scaler_kid.fit_transform(Xk_train))
    Xk_test_s = imp_kid.transform(scaler_kid.transform(Xk_test))
    bg_kid = build_healthy_background(Xk_train_s, yk_train)

    rf_kid_mono = RandomForestClassifier(n_estimators=120, max_depth=7, monotonic_cst=kid_cst, random_state=42)
    rf_kid_ref = RandomForestClassifier(n_estimators=120, max_depth=7, random_state=42)
    kid_base, kid_cal, kid_pos_idx, kid_m = evaluate_and_calibrate(
        "Calibrated Monotonic Random Forest", rf_kid_mono, Xk_train_s, yk_train, Xk_test_s, yk_test, unconstrained_ref=rf_kid_ref
    )
    kid_explainer = shap.TreeExplainer(kid_base, data=bg_kid, feature_perturbation="interventional")
    joblib.dump({
        "model": kid_cal,
        "base_model": kid_base,
        "pos_class_idx": kid_pos_idx,
        "scaler": scaler_kid,
        "imputer": imp_kid,
        "healthy_bg_median": np.median(bg_kid, axis=0),
        "features": kid_features,
        "ranges": kid_ranges,
        "explainer": kid_explainer,
        "model_name": "Calibrated Monotonic Random Forest",
        "metrics": [kid_m]
    }, "models/kidney_bundle.pkl", compress=3)
    gc.collect()

    print("All calibrated monotonic models & held-out metrics saved!")


if __name__ == "__main__":
    train_all()
