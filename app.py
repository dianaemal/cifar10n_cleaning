import os, pickle
import numpy as np
import pandas as pd
import streamlit as st

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
DECISIONS = "results/decisions.csv"
os.makedirs("results", exist_ok=True)


@st.cache_data                      # load once, not on every click
def load_images():
    imgs = []
    for i in range(1, 6):
        with open(f"src/data/cifar-10-batches-py/data_batch_{i}", "rb") as f:
            batch = pickle.load(f, encoding="bytes")
        imgs.append(batch[b"data"])
    imgs = np.concatenate(imgs)
    # each row is 3072 numbers: 1024 red, 1024 green, 1024 blue
    return imgs.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)


imgs = load_images()
y = np.load("src/features/y_noisy.npy")
d = np.load("src/features/detect.npz")
flag_A, flag_B, pred_B = d["flag_A"], d["flag_B"], d["pred_B"]
class_count, prob = d["class_count"], d["prob"]          # NEW: neighbour votes and model probabilities

# images to review: flagged by either method, and the suggestion is different from the label
queue = np.where((flag_A | flag_B) & (pred_B != y))[0]
# NEW: most confident suggestions first (most neighbours agreeing)
queue = queue[np.argsort(-class_count[queue, pred_B[queue]], kind="stable")]

# remember which image we're on between clicks
if "pos" not in st.session_state:
    st.session_state.pos = 0


def go(step):
    # move forward or back, without going past the start or end
    st.session_state.pos = max(0, min(st.session_state.pos + step, len(queue) - 1))


def save(decision):
    # add one row to the decisions file, then go to the next image
    i = queue[st.session_state.pos]
    s = pred_B[i]
    row = pd.DataFrame([{"idx": i, "given": CLASSES[y[i]],
                         "suggested": CLASSES[s],
                         "neighbour_votes": int(class_count[i, s]),          # NEW
                         "model_conf": round(float(prob[i, s]), 3),          # NEW
                         "decision": decision}])
    row.to_csv(DECISIONS, mode="a", header=not os.path.exists(DECISIONS), index=False)
    go(1)


st.title("Label review")
pos = st.session_state.pos
i = queue[pos]
s = pred_B[i]                                             # NEW: suggested class
reviewed = len(pd.read_csv(DECISIONS)) if os.path.exists(DECISIONS) else 0
st.write(f"Image {pos + 1} of {len(queue)}  ·  {reviewed} decisions saved")

st.image(imgs[i], width=200)
st.write(f"**Current label:** {CLASSES[y[i]]}")
st.write(f"**Suggested label:** {CLASSES[s]}")

# NEW: how confident the suggestion is, and which method flagged it
flagged_by = "both methods" if (flag_A[i] and flag_B[i]) else ("Method A" if flag_A[i] else "Method B")
st.write(f"**Neighbour agreement:** {class_count[i, s]}/10 neighbours are labeled {CLASSES[s]}")
st.write(f"**Model confidence:** {prob[i, s]:.0%} that it is {CLASSES[s]}")
st.write(f"**Flagged by:** {flagged_by}")

c1, c2, c3, c4 = st.columns(4)
c1.button("Previous", on_click=go, args=(-1,))
c2.button("Next", on_click=go, args=(1,))
c3.button("Accept", on_click=save, args=("accept",))
c4.button("Reject", on_click=save, args=("reject",))