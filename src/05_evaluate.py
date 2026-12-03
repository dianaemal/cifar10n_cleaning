import numpy as np
import os
import pandas as pd
import json
from sklearn.linear_model import LogisticRegression



# paths and which label version to use (random_label1 by default, worse_label if set)
ROOT = os.environ.get("PROJECT_DIR", ".")
FEAT_DIR = os.path.join(ROOT, "features")
LABEL_VERSION = os.environ.get("LABEL_VERSION", "random_label1") 
TAG = "" if  LABEL_VERSION == "random_label1" else "_worse"   # suffix so the two versions don't overwrite each other
RESULTS_DIR = os.path.join(ROOT, "results")

# load one .npy file from the features folder
def load(name):
    return np.load(os.path.join(FEAT_DIR, f'{name}.npy'))

# true labels: only used here in step 5 for grading
y_clean = load("y_clean")

# pick the noisy labels that match the label version
if LABEL_VERSION == "random_label1":
    y = load ('y_noisy')
elif LABEL_VERSION == "worse_label":
    y = load('y_worse')

else:
    raise ValueError("Incorrect label name")

# embeddings and test labels, needed for retraining the classifier
X_tr = load('X_train')
X_te = load('X_test')
y_te = load('y_test')

# results from step 4 (flags and suggestions) saved in one file
d = np.load(os.path.join(FEAT_DIR, f"detect{TAG}.npz"))
flag_A = d["flag_A"]
flag_B = d["flag_B"]


is_err = y_clean != y


groups = {
    "A":   flag_A,
    "B":     flag_B,
    "both":   flag_A & flag_B,      # flagged by both methods (cautious)
    "either": flag_A | flag_B,      # flagged by at least one method (aggressive)
}


for name, f in groups.items():
    print(name, f.sum())

# suggested label for each image = majority label of its 10 neighbours
pred_B = d["pred_B"]

# 5. grade each flag set: precision, recall and how good the suggestions are
rows = []
for name, f in groups.items():
    caught = (f & is_err)                  # flagged and actually wrong
    precision = caught.sum() / max(f.sum() , 1)       # share of flags that are real errors
    recall    = caught.sum() / is_err.sum()        # share of real errors that got flagged
    sugg_acc  = (pred_B[caught] == y_clean[caught]).mean()   # on the real errors we caught


    rows.append({"method": name, "flagged": int(f.sum()),
                 "precision": precision, "recall": recall, "suggestion_acc": sugg_acc})

# turn the results into a table, print it and save it
df = pd.DataFrame(rows)
print(df.round(3))
df.to_csv(os.path.join(RESULTS_DIR, f"detection{TAG}.csv"), index=False)


# 6. does cleaning improve accuracy?

# accuracy A (noisy labels) and the oracle (clean labels) from step 3
with open(os.path.join(RESULTS_DIR, f"baseline{TAG}.json")) as fh:
    base = json.load(fh)
acc_A, acc_oracle = base["acc_A"], base["acc_oracle"]

# retrain the same classifier on cleaned labels for each flag set, score on the test set
acc_rows = [{"labels": "noisy (A)", "test_acc": acc_A}]
for name, f in groups.items():
    cleaned = y.copy()                     # copy, so y itself isn't changed
    cleaned[f] = pred_B[f]            # replace flagged labels with suggestions
    clf = LogisticRegression(max_iter=2000, C=1.0, random_state=42).fit(X_tr, cleaned)   # same settings as step 3
    acc_rows.append({"labels": f"cleaned by {name}", "test_acc": clf.score(X_te, y_te)})
acc_rows.append({"labels": "clean (oracle)", "test_acc": acc_oracle})

# how much of the gap between noisy and clean labels each cleaning recovered (negative = made it worse)
acc_df = pd.DataFrame(acc_rows)
acc_df["gap_recovered_%"] = 100 * (acc_df["test_acc"] - acc_A) / (acc_oracle - acc_A)
print(acc_df.round(4))
acc_df.to_csv(os.path.join(RESULTS_DIR, f"accuracy{TAG}.csv"), index=False)

# chart one: precision and recall for each method

import matplotlib
matplotlib.use("Agg")            # save to a file, no window
import matplotlib.pyplot as plt

ax = df.plot.bar(x="method", y=["precision", "recall"], rot=0)
ax.set_ylim(0, 1)                # both scores are between 0 and 1
ax.set_ylabel("score")
ax.set_title(f"Detection quality ({LABEL_VERSION})")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, f"detection{TAG}.png"), dpi=150)
plt.close()


# chart 2: change in test accuracy compared to the noisy labels, in percentage points
# (accuracies are all close together so plotting the change makes differences visible)
acc_df["change_pts"] = 100 * (acc_df["test_acc"] - acc_A)

ax = acc_df.plot.bar(x="labels", y="change_pts", rot=20, legend=False)
ax.axhline(0, color="black", linewidth=0.8)      # the "no cleaning" line
ax.set_ylabel("change in test accuracy (points)")
ax.set_title(f"Effect of cleaning ({LABEL_VERSION})")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, f"accuracy{TAG}.png"), dpi=150)
plt.close()