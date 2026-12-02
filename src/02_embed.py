import os
import numpy as np, torch, torchvision
import open_clip
from torch.utils.data import DataLoader
import torch.nn.functional as F

ROOT = os.environ.get("PROJECT_DIR", ".")
DATA_DIR = os.path.join(ROOT, "data")
FEAT_DIR = os.path.join(ROOT, "features")


device = "cuda" if torch.cuda.is_available() else "cpu"
model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai', device=device)
model.eval()  # model in train mode by default

# create an embedding function that will work for both training and testing sets
def embeding(flag = False):
    data = torchvision.datasets.CIFAR10(DATA_DIR, train=flag, download=True, transform=preprocess)
    # bach size: send 256 images to GPU at once
    loader = DataLoader(data, batch_size=256, shuffle=False, num_workers=2)

    all_embeddings = []
     # we arent training so torch doesnt need to rstore the exra info
    with torch.no_grad():
        # images is the batch of images and _ is the label. We ignore the labels; CLIP never sees them.
        for images, _ in loader:
            images = images.to(device)
            # encode_image produces 512 numbers per image, so 256 × 512 per batch.
            f = model.encode_image(images)
            # normalize embedding vectors to length 1
            f = F.normalize(f, dim=-1).float()
            # Move everything from GPU back to CPU
            all_embeddings.append(f.cpu())

        return torch.cat(all_embeddings, dim=0).numpy()


X_train = embeding(True)
np.save(os.path.join(FEAT_DIR, "X_train.npy"), X_train)
X_test = embeding(False)
np.save(os.path.join(FEAT_DIR, "X_test.npy"), X_test)

print(X_train.shape, X_test.shape)