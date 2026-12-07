"""Repeatability check: rerun Method A with 5 different cross-validation fold seeds,
re-grade all four flag sets, retrain on the cleaned labels, and run McNemar's test
(cleaned model vs noisy baseline on the same test images).

Method B (kNN) has no randomness, so its flags and suggestions are loaded from detect.npz.
Run from src/:   python repeat_seeds.py
Output: results/repeat_seeds.csv (every run) and results/repeat_summary.csv (mean, std)
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

FEAT_DIR, RESULTS_DIR = "features", "results"
os.makedirs(RESULTS_DIR, exist_ok=True)
SEEDS = [42, 0, 1, 2, 3]          # 42 = the seed used in the main results
LR = dict(max_iter=2000, C=1.0, random_state=42)


def load(name):
    return np.load(os.path.join(FEAT_DIR, f"{name}.npy"))


def mcnemar_p(base_ok, new_ok):
    # b: baseline right, new wrong; c: baseline wrong, new right (with continuity correction)
    b = int((base_ok & ~new_ok).sum())
    c = int((~base_ok & new_ok).sum())
    if b + c == 0:
        return 1.0
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    return float(chi2.sf(stat, df=1))


X_tr, X_te = load("X_train"), load("X_test")
y_clean, y_te = load("y_clean"), load("y_test")

rows = []
for version, noisy_file, tag in [("random_label1", "y_noisy", ""), ("worse_label", "y_worse", "_worse")]:
    y = load(noisy_file)
    is_err = y != y_clean
    d = np.load(os.path.join(FEAT_DIR, f"detect{tag}.npz"))
    flag_B, pred_B = d["flag_B"], d["pred_B"]

    # noisy baseline (same for every seed)
    base_clf = LogisticRegression(**LR).fit(X_tr, y)
    base_ok = base_clf.predict(X_te) == y_te
    acc_A = base_ok.mean()
    print(f"\n{version}: baseline accuracy {acc_A:.4f}")

    for seed in SEEDS:
        # Method A with a different fold split
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        prob = cross_val_predict(LogisticRegression(**LR), X_tr, y, cv=skf,
                                 method="predict_proba", n_jobs=-1)
        pred_A, conf_A = prob.argmax(1), prob.max(1)
        class_thresh = np.array([prob[y == j, j].mean() for j in range(10)])
        flag_A = (pred_A != y) & (conf_A >= class_thresh[pred_A])

        groups = {"A": flag_A, "B": flag_B, "both": flag_A & flag_B, "either": flag_A | flag_B}
        for name, f in groups.items():
            caught = f & is_err
            cleaned = y.copy()
            cleaned[f] = pred_B[f]
            clf = LogisticRegression(**LR).fit(X_tr, cleaned)
            new_ok = clf.predict(X_te) == y_te
            rows.append({
                "labels": version, "seed": seed, "method": name,
                "flagged": int(f.sum()),
                "precision": caught.sum() / max(f.sum(), 1),
                "recall": caught.sum() / is_err.sum(),
                "acc_change_pts": 100 * (new_ok.mean() - acc_A),
                "mcnemar_p": mcnemar_p(base_ok, new_ok),
            })
        print(f"  seed {seed} done")

df = pd.DataFrame(rows)
df.to_csv(os.path.join(RESULTS_DIR, "repeat_seeds.csv"), index=False)

summary = df.groupby(["labels", "method"]).agg(
    precision_mean=("precision", "mean"), precision_std=("precision", "std"),
    recall_mean=("recall", "mean"), recall_std=("recall", "std"),
    acc_change_mean=("acc_change_pts", "mean"), acc_change_std=("acc_change_pts", "std"),
    mcnemar_p_max=("mcnemar_p", "max"),
)
summary.to_csv(os.path.join(RESULTS_DIR, "repeat_summary.csv"))
pd.set_option("display.width", 250, "display.max_columns", None)
print("\n", summary.round(4))
print("\nMethod B has no randomness, so its std is 0 by design.")
print("mcnemar_p_max < 0.05 means the accuracy change was significant in every seed.")