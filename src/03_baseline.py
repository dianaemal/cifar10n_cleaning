import json
import os
import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = os.environ.get("PROJECT_DIR", ".")
FEAT_DIR = os.path.join(ROOT, "features")
RESULTS_DIR = os.path.join(ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
# look for an environment variable named LABEL_VERSION; if there isn't one, use "random_label1".

LABEL_VERSION = os.environ.get("LABEL_VERSION", "random_label1") 
TAG = "" if  LABEL_VERSION == "random_label1" else "_worse"

def load(name):
    return np.load(os.path.join(FEAT_DIR, f'{name}.npy'))


X_tr = load('X_train')
X_te = load("X_test")
y_noisy, y_worse, y_clean, y_te = load("y_noisy"), load("y_worse"), load("y_clean"), load("y_test")

def train(y, name):
    clsf = LogisticRegression(max_iter=2000, C=1.0,  random_state=42)
    clsf.fit(X_tr, y)
    acc = clsf.score(X_te, y_te)
    print(f"{name} : test acc = {acc:.4f}")
    return acc

if LABEL_VERSION == "random_label1":

    acc_A = train(y_noisy, "Accuracy A (noisy labels)")
elif LABEL_VERSION == "worse_label":
    acc_A = train(y_worse, "Accuracy A (noisy labels)")
else:
    raise ValueError("Incorrect label name")
acc_oracle = train(y_clean, "Oracle (clean labels)")
print(f"Gap that could be recovered by cleaning is: {acc_oracle - acc_A:.4f}")

# save to json
noise = y_noisy if LABEL_VERSION == "random_label1" else y_worse
with open(os.path.join(RESULTS_DIR, f"baseline{TAG}.json"), "w") as f:

    json.dump({"label_version": LABEL_VERSION,
               "noise_rate": float((noise != y_clean).mean()),
               "acc_A": acc_A, "acc_oracle": acc_oracle}, f, indent=2)