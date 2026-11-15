"""
Early Diabetes Risk Predictor - training & evaluation pipeline (BRFSS 2023).

Protocol (no test-set leakage):
  1. Target: diagnosed diabetes or prediabetes (BRFSS `diabete4` codes 1, 4) vs. no diabetes (3).
     Gestational-only, "don't know" and refused answers are dropped.
  2. Only screening-appropriate predictors are used. Every diabetes-derived column
     (diagnosis age, insulin use, A1C checks, eye/foot exams, ...) is excluded to prevent leakage.
  3. Stratified 80/20 split; the 20% test set is touched once, at the end.
  4. Candidates are tuned with RandomizedSearchCV on a stratified subsample (ROC-AUC, 3-fold),
     then refit on the full training set.
  5. The decision threshold is chosen on out-of-fold predictions (F2, recall-weighted),
     because for screening a missed case costs more than a false alarm.
  6. Held-out evaluation with bootstrap CI, PR-AUC, lift, calibration and SHAP.
"""
import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import loguniform, randint, uniform
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, fbeta_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold, cross_val_predict,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
SEED = 42
ROOT = Path(__file__).parent
POSITIVE_CODES, NEGATIVE_CODES = [1, 4], [3]   # diabetes / prediabetes  vs  no diabetes
TUNE_ROWS = 50_000

RAW_COLUMNS = ["diabete4", "_ageg5yr", "_sex", "_bmi5", "_rfhype6", "_rfchol3", "smoke100",
               "cvdstrk3", "_michd", "_totinda", "_rfdrhv8", "genhlth", "physhlth", "menthlth",
               "diffwalk", "havarth4"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_data():
    raw = pd.read_csv(ROOT / "data" / "BRFSS2023.csv", usecols=RAW_COLUMNS, low_memory=False)
    raw = raw[raw["diabete4"].isin(POSITIVE_CODES + NEGATIVE_CODES)]
    yes_no = lambda s, yes, no: s.map({yes: 1, no: 0})   # anything else (7/9/NaN) -> NaN
    unwell = lambda s: s.where(s.between(1, 30)).fillna(s.where(s == 88).replace(88, 0))
    X = pd.DataFrame({
        "age_group": raw["_ageg5yr"].where(raw["_ageg5yr"].between(1, 13)),   # 1 = 18-24 ... 13 = 80+
        "female": yes_no(raw["_sex"], 2, 1),
        "bmi": raw["_bmi5"] / 100.0,
        "high_bp": yes_no(raw["_rfhype6"], 2, 1),
        "high_chol": yes_no(raw["_rfchol3"], 2, 1),
        "smoked_100": yes_no(raw["smoke100"], 1, 2),
        "stroke": yes_no(raw["cvdstrk3"], 1, 2),
        "heart_disease": yes_no(raw["_michd"], 1, 2),
        "phys_activity": yes_no(raw["_totinda"], 1, 2),
        "heavy_drinker": yes_no(raw["_rfdrhv8"], 2, 1),
        "gen_health": raw["genhlth"].where(raw["genhlth"].between(1, 5)),     # 1 excellent ... 5 poor
        "phys_unwell_days": unwell(raw["physhlth"]),
        "ment_unwell_days": unwell(raw["menthlth"]),
        "diff_walking": yes_no(raw["diffwalk"], 1, 2),
        "arthritis": yes_no(raw["havarth4"], 1, 2),
    })
    y = raw["diabete4"].isin(POSITIVE_CODES).astype(int)
    return X.reset_index(drop=True), y.reset_index(drop=True)


def build_candidates():
    """name -> (pipeline, search space). Tree models handle NaN natively."""
    return {
        "LogisticRegression": (
            Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                      ("sc", StandardScaler()),
                      ("clf", LogisticRegression(max_iter=1000, random_state=SEED))]),
            {"clf__C": loguniform(1e-2, 1e1)},
        ),
        "HistGradientBoosting": (
            Pipeline([("clf", HistGradientBoostingClassifier(random_state=SEED))]),
            {"clf__learning_rate": loguniform(2e-2, 2e-1), "clf__max_iter": randint(100, 400),
             "clf__max_leaf_nodes": randint(8, 48), "clf__min_samples_leaf": randint(20, 200),
             "clf__l2_regularization": loguniform(1e-2, 1e1)},
        ),
        "XGBoost": (
            Pipeline([("clf", XGBClassifier(eval_metric="logloss", random_state=SEED,
                                            n_jobs=1, tree_method="hist"))]),
            {"clf__n_estimators": randint(100, 300), "clf__learning_rate": loguniform(2e-2, 2e-1),
             "clf__max_depth": randint(3, 7), "clf__subsample": uniform(0.6, 0.4),
             "clf__colsample_bytree": uniform(0.6, 0.4), "clf__min_child_weight": randint(1, 20),
             "clf__reg_lambda": loguniform(1e-1, 1e1)},
        ),
    }


def clean_params(d):
    return {k: (float(v) if isinstance(v, (np.floating, float)) else
                int(v) if isinstance(v, np.integer) else v) for k, v in d.items()}


def bootstrap_ci(y, p, metric, n=200):
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        vals.append(metric(y[idx], p[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    X, y = load_data()
    log(f"Loaded {X.shape[0]:,} respondents, {X.shape[1]} features, positive rate {y.mean():.3f}")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    log(f"Train {X_tr.shape}, Test {X_te.shape}")

    tune_idx = X_tr.sample(TUNE_ROWS, random_state=SEED).index
    X_tune, y_tune = X_tr.loc[tune_idx], y_tr.loc[tune_idx]
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)

    # ---- model selection: tune on subsample, refit on full train ----
    results, fitted = {}, {}
    for name, (pipe, space) in build_candidates().items():
        search = RandomizedSearchCV(pipe, space, n_iter=8, scoring="roc_auc", cv=cv,
                                    random_state=SEED, n_jobs=1, refit=False)
        search.fit(X_tune, y_tune)
        model = pipe.set_params(**search.best_params_).fit(X_tr, y_tr)
        results[name] = {"tuning_cv_auc": float(search.best_score_),
                         "best_params": clean_params(search.best_params_)}
        fitted[name] = model
        log(f"{name:22s} tuning CV ROC-AUC = {search.best_score_:.4f}")

    best_name = max(results, key=lambda k: results[k]["tuning_cv_auc"])
    best = fitted[best_name]
    log(f"Selected model: {best_name}")

    # ---- threshold from out-of-fold predictions (train only) ----
    from sklearn.base import clone
    oof = cross_val_predict(clone(best), X_tr, y_tr, cv=StratifiedKFold(3, shuffle=True, random_state=SEED),
                            method="predict_proba")[:, 1]
    grid = np.linspace(0.05, 0.6, 111)
    threshold = float(grid[np.argmax([fbeta_score(y_tr, oof >= t, beta=2) for t in grid])])
    log(f"Screening threshold (max F2 on OOF): {threshold:.3f}")

    # ---- held-out test evaluation ----
    p_te = best.predict_proba(X_te)[:, 1]
    y_np = y_te.to_numpy()

    def report(thr):
        pred = (p_te >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_np, pred).ravel()
        return {"threshold": float(thr), "accuracy": accuracy_score(y_np, pred),
                "precision": precision_score(y_np, pred), "recall_sensitivity": recall_score(y_np, pred),
                "specificity": float(tn / (tn + fp)), "f1": f1_score(y_np, pred),
                "f2": fbeta_score(y_np, pred, beta=2), "tn": int(tn), "fp": int(fp),
                "fn": int(fn), "tp": int(tp)}

    order = np.argsort(-p_te)
    lift = {}
    for frac in (0.10, 0.20):
        top = order[: int(len(order) * frac)]
        lift[f"top_{int(frac * 100)}pct"] = {
            "share_of_all_cases_captured": float(y_np[top].sum() / y_np.sum()),
            "positive_rate_in_group": float(y_np[top].mean()),
            "lift_vs_base_rate": float(y_np[top].mean() / y_np.mean())}

    metrics = {
        "dataset": {"rows": int(len(X)), "features": list(X.columns), "positive_rate": float(y.mean()),
                    "train_rows": int(len(X_tr)), "test_rows": int(len(X_te))},
        "selected_model": best_name, "candidates": results,
        "test": {"roc_auc": roc_auc_score(y_np, p_te),
                 "roc_auc_95ci": bootstrap_ci(y_np, p_te, roc_auc_score),
                 "pr_auc": average_precision_score(y_np, p_te),
                 "pr_auc_baseline": float(y_np.mean()),
                 "brier": brier_score_loss(y_np, p_te),
                 "at_default_0.5": report(0.5), "at_screening_threshold": report(threshold),
                 "lift": lift},
        "all_models_test_auc": {n: float(roc_auc_score(y_np, m.predict_proba(X_te)[:, 1]))
                                for n, m in fitted.items()},
    }
    log("TEST RESULTS\n" + json.dumps(metrics["test"], indent=2))
    log("All models test AUC: " + json.dumps(metrics["all_models_test_auc"]))

    # ---- figures ----
    plt.figure(figsize=(6, 5))
    for n, m in fitted.items():
        pp = m.predict_proba(X_te)[:, 1]
        fpr, tpr, _ = roc_curve(y_np, pp)
        plt.plot(fpr, tpr, lw=2.5 if n == best_name else 1.2, label=f"{n} (AUC {roc_auc_score(y_np, pp):.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("ROC curves (held-out test set)"); plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout(); plt.savefig(ROOT / "reports" / "roc_curves.png", dpi=150); plt.close()

    cm = confusion_matrix(y_np, (p_te >= threshold).astype(int))
    fig, ax = plt.subplots(figsize=(4.8, 4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=12,
                color="white" if v > cm.max() / 2 else "black")
    labels = ["No diabetes", "Diabetes /\nprediabetes"]
    ax.set_xticks([0, 1], labels); ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix @ threshold {threshold:.2f}")
    plt.tight_layout(); plt.savefig(ROOT / "reports" / "confusion_matrix.png", dpi=150); plt.close()

    frac_pos, mean_pred = calibration_curve(y_np, p_te, n_bins=10, strategy="quantile")
    plt.figure(figsize=(5, 5))
    plt.plot(mean_pred, frac_pos, "o-", label=best_name); plt.plot([0, 1], [0, 1], "k--", label="Perfect")
    plt.xlabel("Predicted probability"); plt.ylabel("Observed frequency")
    plt.title("Calibration"); plt.legend(); plt.tight_layout()
    plt.savefig(ROOT / "reports" / "calibration.png", dpi=150); plt.close()

    # ---- SHAP (model-agnostic, probability scale, on the full pipeline) ----
    med = X_tr.median()
    background = X_tr.fillna(med).sample(100, random_state=SEED)
    sample = X_te.fillna(med).sample(1000, random_state=SEED)
    f = lambda d: best.predict_proba(pd.DataFrame(d, columns=X.columns))[:, 1]
    explainer = shap.Explainer(f, shap.maskers.Independent(background), algorithm="permutation")
    sv = explainer(sample, max_evals=2 * X.shape[1] + 1)
    shap.summary_plot(sv, sample, show=False)
    plt.tight_layout(); plt.savefig(ROOT / "reports" / "shap_summary.png", dpi=150, bbox_inches="tight"); plt.close()
    metrics["shap_mean_abs"] = dict(sorted(zip(X.columns, np.abs(sv.values).mean(0).round(4).tolist()),
                                           key=lambda kv: -kv[1]))
    log("SHAP importance: " + json.dumps(metrics["shap_mean_abs"]))

    # ---- persist ----
    joblib.dump({"pipeline": best, "threshold": threshold, "features": list(X.columns),
                 "background": background, "model_name": best_name},
                ROOT / "models" / "diabetes_model.joblib")
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    log("Saved model + reports.")


if __name__ == "__main__":
    main()
