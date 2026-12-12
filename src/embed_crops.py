
# %%
import torch
import numpy as np
from transformers import CLIPModel, CLIPProcessor
from PIL import Image
from tqdm import tqdm
import faiss
import pandas as pd
import yaml
from pathlib import Path

# %%
ROOT = Path(__file__).resolve().parent.parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Device:", DEVICE)

# Load parameters
with open(ROOT / "params.yaml") as f:
    params = yaml.safe_load(f)

BATCH_SIZE = params["clip"]["batch_size"]

# Load CLIP model
CLIP = CLIPModel.from_pretrained(
    "openai/clip-vit-base-patch32"
).to(DEVICE)

PROCESSOR = CLIPProcessor.from_pretrained(
    "openai/clip-vit-base-patch32"
)

# Inference mode
CLIP.eval()

# %%
# Convert crop images into embeddings
df = pd.read_csv(ROOT / "crops_metadata.csv")

print("Total crops:", len(df))

if df.empty:
    raise ValueError("No crops found in crops_metadata.csv")

embeddings = []

for i in tqdm(range(0, len(df), BATCH_SIZE)):

    paths = df["crop"].iloc[i:i + BATCH_SIZE]

    images = [
        Image.open(ROOT / path).convert("RGB")
        for path in paths
    ]

    inputs = PROCESSOR(
        images=images,
        return_tensors="pt",
        padding=True
    ).to(DEVICE)

    with torch.inference_mode():
        features = CLIP.get_image_features(**inputs)

        # Normalize embeddings
        features = torch.nn.functional.normalize(
            features, dim=-1
        )

    embeddings.append(features.cpu().numpy())

# %%
# Combine batches and save embeddings
embeddings = np.vstack(embeddings).astype("float32")

np.save(ROOT / "crop_embeddings.npy", embeddings)

print("Embeddings shape:", embeddings.shape)

# %%
# Create FAISS index for similarity search
dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(dimension)

index.add(embeddings)

faiss.write_index(
    index,
    str(ROOT / "crop_index.faiss")
)

print("Total indexed embeddings:", index.ntotal)
