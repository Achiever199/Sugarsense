"""
Out-of-time validation and subgroup fairness audit.

A. Temporal validation (13 shared features). BRFSS asks the blood pressure and cholesterol questions only in
   odd-numbered years, so the 2022 file has neither. Models are trained with the 13 features present in both
   years: train on 2022 and test on 2023 (forward in time), and the reverse, next to the in-year baselines.
B. Fairness audit of the deployed 15-feature model on the held-out 2023 test set, by sex, age band,
   race/ethnicity and income: AUC, sensitivity and specificity at the screening threshold, and calibration.

Inputs : data/BRFSS2023.csv, and data/brfss2022_slim.csv (built from data/LLCP2022.XPT when missing)
Outputs: reports/validation.json, reports/fairness.png
"""
import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

import train

warnings.filterwarnings("ignore")
ROOT = Path(__file__).parent
SEED = 42
KEEP_2022 = ["DIABETE4", "_AGEG5YR", "_SEX", "_BMI5", "SMOKE100", "CVDSTRK3", "_MICHD", "_TOTINDA", "_RFDRHV8",
             "GENHLTH", "PHYSHLTH", "MENTHLTH", "DIFFWALK", "HAVARTH4"]
RACE = {1: "White", 2: "Black", 3: "Asian", 4: "American Indian / Alaska Native", 5: "Hispanic", 6: "Other / multiracial"}
INCOME = {1: "< $15k", 2: "$15-25k", 3: "$25-35k", 4: "$35-50k", 5: "$50-100k", 6: "$100-200k", 7: "$200k+"}
AGE_BANDS = [("18-34", 1, 3), ("35-44", 4, 5), ("45-54", 6, 7), ("55-64", 8, 9), ("65-74", 10, 11), ("75+", 12, 13)]


def log(msg):
    print(msg, flush=True)


def load_2022():
    """Clean BRFSS 2022 exactly like train.load_data (13 features; no BP/cholesterol in this year)."""
    slim = ROOT / "data" / "brfss2022_slim.csv"
    if not slim.exists():
        parts = [c[KEEP_2022].copy() for c in pd.read_sas(ROOT / "data" / "LLCP2022.XPT", format="xport",
                                                           chunksize=40000, encoding="latin-1")]
        df = pd.concat(parts, ignore_index=True)
        df.columns = [c.lower() for c in df.columns]
        df.to_csv(slim, index=False)
    raw = pd.read_csv(slim)
    raw = raw[raw["diabete4"].isin(train.POSITIVE_CODES + train.NEGATIVE_CODES)]
    yes_no = lambda s, yes, no: s.map({yes: 1, no: 0})
    unwell = lambda s: s.where(s.between(1, 30)).fillna(s.where(s == 88).replace(88, 0))
    X = pd.DataFrame({
        "age_group": raw["_ageg5yr"].where(raw["_ageg5yr"].between(1, 13)),
        "female": yes_no(raw["_sex"], 2, 1), "bmi": raw["_bmi5"] / 100.0,
        "smoked_100": yes_no(raw["smoke100"], 1, 2), "stroke": yes_no(raw["cvdstrk3"], 1, 2),
        "heart_disease": yes_no(raw["_michd"], 1, 2), "phys_activity": yes_no(raw["_totinda"], 1, 2),
        "heavy_drinker": yes_no(raw["_rfdrhv8"], 2, 1), "gen_health": raw["genhlth"].where(raw["genhlth"].between(1, 5)),
        "phys_unwell_days": unwell(raw["physhlth"]), "ment_unwell_days": unwell(raw["menthlth"]),
        "diff_walking": yes_no(raw["diffwalk"], 1, 2), "arthritis": yes_no(raw["havarth4"], 1, 2),
    })
    y = raw["diabete4"].isin(train.POSITIVE_CODES).astype(int)
    return X.reset_index(drop=True), y.reset_index(drop=True)


def ci(y, p, metric=roc_auc_score, n=200):
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) == 2:
            vals.append(metric(y[idx], p[idx]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def score(y, p):
    y = np.asarray(y)
    return {"n": int(len(y)), "positive_rate": float(y.mean()), "roc_auc": float(roc_auc_score(y, p)),
            "roc_auc_95ci": ci(y, p), "pr_auc": float(average_precision_score(y, p)), "brier": float(brier_score_loss(y, p))}


def main():
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
    params = {k.replace("clf__", ""): v for k, v in metrics["candidates"]["XGBoost"]["best_params"].items()}
    make = lambda: XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=-1, tree_method="hist", **params)

    # ------------------------------------------------------------------ data
    X23, y23 = train.load_data()
    X22, y22 = load_2022()
    log(f"2023: {len(X23):,} rows, {y23.mean():.3f} positive | 2022: {len(X22):,} rows, {y22.mean():.3f} positive")
    f13 = [c for c in X23.columns if c not in ("high_bp", "high_chol")]
    Xtr23, Xte23, ytr23, yte23 = train_test_split(X23, y23, test_size=0.2, stratify=y23, random_state=SEED)
    Xtr22, Xte22, ytr22, yte22 = train_test_split(X22, y22, test_size=0.2, stratify=y22, random_state=SEED)

    # ------------------------------------------------------------------ A. temporal validation
    m22 = make().fit(Xtr22[f13], ytr22)
    m23 = make().fit(Xtr23[f13], ytr23)
    temporal = {
        "features_used": f13,
        "train2022_test2022_inyear": score(yte22, m22.predict_proba(Xte22[f13])[:, 1]),
        "train2022_test2023_forward": score(yte23, m22.predict_proba(Xte23[f13])[:, 1]),
        "train2023_test2023_inyear": score(yte23, m23.predict_proba(Xte23[f13])[:, 1]),
        "train2023_test2022_backward": score(yte22, m23.predict_proba(Xte22[f13])[:, 1]),
        "deployed_15_feature_test2023": metrics["test"]["roc_auc"],
    }
    for k, v in temporal.items():
        if isinstance(v, dict):
            log(f"  {k:32s} AUC {v['roc_auc']:.4f} {tuple(round(x, 4) for x in v['roc_auc_95ci'])}  PR-AUC {v['pr_auc']:.3f}")

    # ------------------------------------------------------------------ B. fairness audit (deployed model)
    art = joblib.load(ROOT / "models" / "diabetes_model.joblib")
    pipe, thr = art["pipeline"], art["threshold"]
    extra = pd.read_csv(ROOT / "data" / "BRFSS2023.csv", usecols=["diabete4", "_imprace", "_incomg1"], low_memory=False)
    extra = extra[extra["diabete4"].isin(train.POSITIVE_CODES + train.NEGATIVE_CODES)].reset_index(drop=True)
    assert len(extra) == len(X23)
    te = Xte23.index
    p = pipe.predict_proba(Xte23)[:, 1]
    y = yte23.to_numpy()
    flag = p >= thr
    race, inc = extra.loc[te, "_imprace"].to_numpy(), extra.loc[te, "_incomg1"].to_numpy()
    age = Xte23["age_group"].to_numpy()
    groups = {"Sex": {"Female": Xte23["female"].to_numpy() == 1, "Male": Xte23["female"].to_numpy() == 0},
              "Age": {n: (age >= lo) & (age <= hi) for n, lo, hi in AGE_BANDS},
              "Race / ethnicity": {n: race == k for k, n in RACE.items()},
              "Household income": {n: inc == k for k, n in INCOME.items()}}
    fairness = {"threshold": float(thr), "overall": {"roc_auc": float(roc_auc_score(y, p)),
                "sensitivity": float(flag[y == 1].mean()), "specificity": float((~flag)[y == 0].mean())}, "groups": {}}
    for dim, gs in groups.items():
        fairness["groups"][dim] = {}
        for name, mask in gs.items():
            yy, pp, ff = y[mask], p[mask], flag[mask]
            if mask.sum() < 200 or len(np.unique(yy)) < 2:
                continue
            fairness["groups"][dim][name] = {
                "n": int(mask.sum()), "prevalence": float(yy.mean()), "mean_predicted_risk": float(pp.mean()),
                "roc_auc": float(roc_auc_score(yy, pp)), "roc_auc_95ci": ci(yy, pp, n=150),
                "sensitivity": float(ff[yy == 1].mean()), "specificity": float((~ff)[yy == 0].mean()),
                "flagged_share": float(ff.mean())}
        rows = fairness["groups"][dim]
        if rows:
            fairness.setdefault("gaps", {})[dim] = {
                "auc_range": [min(r["roc_auc"] for r in rows.values()), max(r["roc_auc"] for r in rows.values())],
                "sensitivity_range": [min(r["sensitivity"] for r in rows.values()), max(r["sensitivity"] for r in rows.values())],
                "specificity_range": [min(r["specificity"] for r in rows.values()), max(r["specificity"] for r in rows.values())]}
    for dim, rows in fairness["groups"].items():
        log(f"\n{dim}")
        for n, r in rows.items():
            log(f"  {n:34s} n={r['n']:6d} prev={r['prevalence']:.3f} pred={r['mean_predicted_risk']:.3f} "
                f"AUC={r['roc_auc']:.3f} sens={r['sensitivity']:.3f} spec={r['specificity']:.3f}")

    # ------------------------------------------------------------------ figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 8.5), sharey=True)
    labels, vals = [], {"roc_auc": [], "sensitivity": [], "specificity": []}
    ypos, cur, colors, ticks = [], 0, [], []
    pal = {"Sex": "#2f5bff", "Age": "#ff9a3c", "Race / ethnicity": "#ff5fa2", "Household income": "#19c39a"}
    for dim, rows in fairness["groups"].items():
        for n, r in rows.items():
            labels.append(n); ypos.append(cur); colors.append(pal[dim]); cur += 1
            for k in vals:
                vals[k].append(r[k])
        cur += 0.6
    titles = {"roc_auc": "ROC-AUC", "sensitivity": "Sensitivity at screening line", "specificity": "Specificity at screening line"}
    overall = {"roc_auc": fairness["overall"]["roc_auc"], "sensitivity": fairness["overall"]["sensitivity"],
               "specificity": fairness["overall"]["specificity"]}
    for ax, k in zip(axes, vals):
        ax.barh(ypos, vals[k], color=colors, edgecolor="#1a1040", height=0.75)
        ax.axvline(overall[k], color="#1a1040", ls="--", lw=1.2)
        for yv, v in zip(ypos, vals[k]):
            ax.text(v + 0.005, yv, f"{v:.2f}", va="center", fontsize=8)
        ax.set_title(titles[k], fontsize=11); ax.set_xlim(0, 1.05); ax.invert_yaxis()
    axes[0].set_yticks(ypos, labels, fontsize=9)
    fig.suptitle("Subgroup performance of the deployed model (2023 held-out test set; dashed line = overall)", fontsize=12)
    plt.tight_layout(); plt.savefig(ROOT / "reports" / "fairness.png", dpi=140); plt.close()

    (ROOT / "reports" / "validation.json").write_text(json.dumps({"temporal_validation": temporal, "fairness": fairness},
                                                                   indent=2, default=float))
    log("\nSaved reports/validation.json and reports/fairness.png")


if __name__ == "__main__":
    main()
