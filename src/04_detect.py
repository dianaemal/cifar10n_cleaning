import os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors


ROOT = os.environ.get("PROJECT_DIR", ".")
FEAT_DIR = os.path.join(ROOT, "features")
LABEL_VERSION = os.environ.get("LABEL_VERSION", "random_label1") 
TAG = "" if  LABEL_VERSION == "random_label1" else "_worse"
def load(name):
    return np.load(os.path.join(FEAT_DIR, f'{name}.npy'))
# Part 1: Method A (model disagreement)

X = load("X_train")
if LABEL_VERSION == "random_label1":
    y = load ('y_noisy')
elif LABEL_VERSION == "worse_label":
    y = load('y_worse')

else:
    raise ValueError("Incorrect label name")

N = len(X)

# use 5 fold cross validation
# The 50,000 images are split into 5 groups of 10,000.
# The model trains on groups 2–5 and predicts group 1. Then it trains on groups 1, 3, 4 and 5 and predicts group 2, and so on, 5 times in total.
# In the end, every image has a prediction from a model that never trained on it.
# Stratified means each group gets the same mix of classes, about 10% of each, so no group is unusual.
# shuffle=True, random_state=42 mixes the images randomly before splitting, the same way every run.
# method="predict_proba" returns all 10 probabilities per image, not just the predicted class.
# n_jobs=-1 uses all the CPU cores, so the 5 trainings run in parallel.

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
model = LogisticRegression(max_iter=2000, C=1.0,  random_state=42)

prob = cross_val_predict(model, X, y, cv= skf, method="predict_proba", n_jobs=-1)

pred_A = prob.argmax(1)
conf_A = prob.max(1)

# Per-class threshold (Confident Learning, Northcutt et al. 2021): the average confidence the
# model gives class j on images labeled j. Uses noisy labels only, no clean labels.
# loop over each class and create a list containing the probabilities of that class and then find the mean
# rows: y == j keeps only the images labeled j
# column: j keeps only the probability the model gave to class j

class_thresh_list = []
for j in range(10):
    class_thresh_list.append(prob[y==j, j].mean())

class_thresh = np.array(class_thresh_list)
print(f"per class threshhold for model A: {np.round(class_thresh, 2)}")
# flag an image if the model predicts a different class than its label, and it's at least as confident as it normally is about that predicted class.
flag_A = (pred_A != y) & (conf_A >= class_thresh[pred_A])

print(f"Total flagged images by model A: {flag_A.sum()} images")


# Part 2: Method B (KNN)
# idea: every vector was normalized to length 1, so dot product = cosine similarity: 1 means pointing the same way (very similar) and 0 means unrelated.
#  To find an image's neighbours, we compute its dot product with all 50,000 images and keep the 10 largest.


nbrs = NearestNeighbors(n_neighbors=10, algorithm='auto').fit(X)

dis, indx = nbrs.kneighbors()
# index will contain a (50000, 10) array of nearest image indecies we need to get the labels instead

nbr_labels = y[indx]

class_count_list = []
for i in range(10):
    class_count_list.append((nbr_labels == i).sum(axis = 1))

class_count = np.stack(class_count_list, axis = 1)

pred_B = class_count.argmax(1)
conf_B = class_count.max(1)

flag_B = (pred_B != y) & (conf_B >= 6)

print(f"Total flagged images by model B: {flag_B.sum()} images")

# fraction of neighbors agreeing:
fraction = conf_B / 10
print(f"Flagged by both: {(flag_A & flag_B).sum()}, by either: {(flag_A | flag_B).sum()}")

np.savez(os.path.join(FEAT_DIR, f"detect{TAG}.npz"),
         prob= prob, flag_A= flag_A, flag_B=flag_B, pred_B=pred_B, class_count=class_count, indx=indx)
print(f"Saved features/detect{TAG}.npz")