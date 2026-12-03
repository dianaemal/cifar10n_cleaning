import numpy as np, torch, torchvision
import os
import urllib.request


ROOT = os.environ.get("PROJECT_DIR", ".")
DATA_DIR = os.path.join(ROOT, "data")
FEAT_DIR = os.path.join(ROOT, "features")


# download the data into the directory

url = "https://github.com/UCSC-REAL/cifar-10-100n/raw/main/data/CIFAR-10_human.pt"
human_path = os.path.join(DATA_DIR, 'CIFAR-10_human.pt')
if not os.path.exists(human_path):
    print("downloading the dataset...")
    urllib.request.urlretrieve(url, human_path)


# https://www.datascienceweekly.org/tutorials/cifar10-pytorch-load-cifar10-dataset-from-torchvision
train_set = torchvision.datasets.CIFAR10(DATA_DIR, train=True, download=True, transform=None)
test_set = torchvision.datasets.CIFAR10(DATA_DIR, train=False, download=True, transform=None)

# https://github.com/UCSC-REAL/cifar-10-100n
# get the noisy data labels

# noise_file is a dictionary, like a set of labelled drawers as follow:
# ['clean_label', 'aggre_label', 'worse_label', 'random_label1', 'random_label2', 'random_label3']
noise_file = torch.load(human_path, weights_only=False)

# Get all 50,000 true labels at once: return python list so for other operation, convert to np.array
y_clean = np.array(train_set.targets)

# label order check:
assert (np.array(noise_file["clean_label"]) == y_clean).all(), 'Label mismatch'

# check the noise rate of the noisy data:
for i in noise_file:
    if i != 'clean_label':
        print(f'{i:15s} noise rate = {(np.array(noise_file[i]) != y_clean).mean():.4f}')

y_noisy = np.array(noise_file['random_label1'])
y_worse = np.array(noise_file['worse_label'])
np.save(os.path.join(FEAT_DIR, "y_noisy.npy"), y_noisy)
np.save(os.path.join(FEAT_DIR, "y_worse.npy"), y_worse)
np.save(os.path.join(FEAT_DIR, "y_clean.npy"), y_clean)
np.save(os.path.join(FEAT_DIR, "y_test.npy"),  np.array(test_set.targets))