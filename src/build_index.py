import json
from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image
from tqdm import tqdm

# --- Settings ---
IMAGE_DIR = Path("data/Flicker8k_Dataset")
SPLIT_FILE = Path("data/Flickr_8k.testImages.txt")   # official 1,000-image test split
OUT_DIR = Path("embeddings")
BATCH_SIZE = 32

# --- Load the model ---
model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained="laion2b_s34b_b79k"
)
model.eval()

# --- Read the list of images to index ---
filenames = SPLIT_FILE.read_text().split()
print(f"Indexing {len(filenames)} images")

all_vectors = []

# --- Loop over the filenames in chunks of BATCH_SIZE ---
for start in tqdm(range(0, len(filenames), BATCH_SIZE)):
    chunk = filenames[start:start + BATCH_SIZE]
    images = [preprocess(Image.open(IMAGE_DIR / name).convert("RGB")) for name in chunk]
    batch = torch.stack(images)

    with torch.no_grad():
        vectors = model.encode_image(batch)
        vectors = vectors / vectors.norm(dim=-1, keepdim=True)

    all_vectors.append(vectors.cpu().numpy())

# --- Join all batches and save, in the same order as filenames ---
embeddings = np.concatenate(all_vectors)
OUT_DIR.mkdir(exist_ok=True)
np.save(OUT_DIR / "image_embeddings.npy", embeddings)
(OUT_DIR / "filenames.json").write_text(json.dumps(filenames))

print("Saved:", embeddings.shape)