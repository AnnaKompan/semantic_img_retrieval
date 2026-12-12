
# %%
import torch
from PIL import Image
import numpy as np
import pandas as pd
import cv2
from pathlib import Path
import random
from tqdm import tqdm
from transformers import pipeline
import yaml

# %%
ROOT = Path(__file__).resolve().parent.parent

device = "cuda" if torch.cuda.is_available() else "cpu"

print(device)
print(torch.__version__)
print(np.__version__)
print(cv2.__version__)

# %%
# Load parameters
with open(ROOT / "params.yaml") as f:
    params = yaml.safe_load(f)

SEED = params["dataset"]["seed"]
random.seed(SEED)

COCO_DIR = ROOT / "coco2017" / "val2017"
CROP_DIR = ROOT / "DINO_crops"

CROP_DIR.mkdir(parents=True, exist_ok=True)

IMAGES = sorted(COCO_DIR.glob("*.jpg"))

print("Total images found:", len(IMAGES))

if len(IMAGES) < 500:
    raise ValueError("Not enough images. Check COCO_DIR.")

LABELS = params["detect"]["labels"]

SELECTED_IMAGES = random.sample(IMAGES, 500)

print("Selected images:", len(SELECTED_IMAGES))

DETECTOR = pipeline(
    task="zero-shot-object-detection",
    model="IDEA-Research/grounding-dino-tiny",
    device=0 if torch.cuda.is_available() else -1
)

THRESHOLD = params["detect"]["threshold"]

# %%
# DINO get object bounding boxes
results = []

for img_path in tqdm(SELECTED_IMAGES):

    img = Image.open(img_path).convert("RGB")

    detections = DETECTOR(
        img,
        candidate_labels=LABELS,
        threshold=THRESHOLD
    )

    for i, res in enumerate(detections):

        box = res["box"]

        crop = img.crop((
            box["xmin"],
            box["ymin"],
            box["xmax"],
            box["ymax"]
        ))

        # stem returns filename without extension
        crop_path = CROP_DIR / f"{img_path.stem}_{i}.jpg"

        crop.save(crop_path)

        results.append({
            "image": img_path.relative_to(ROOT).as_posix(),
            "crop": crop_path.relative_to(ROOT).as_posix(),
            "label": res["label"],
            "score": float(res["score"])
        })

print(f"{len(results)} crops saved")

# %%
# Save crop metadata
df = pd.DataFrame(
    results,
    columns=["image", "crop", "label", "score"]
)

df.to_csv(ROOT / "crops_metadata.csv", index=False)

# %%
print("Кропів:", len(df))
print("Зображень з детекцією:", df["image"].nunique())

if df.empty:
    raise ValueError("No detections generated.")

print(df.head())
