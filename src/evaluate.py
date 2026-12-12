# %%
import torch
import numpy as np
from transformers import CLIPModel, CLIPProcessor
from tqdm import tqdm
import faiss
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd
import random
from collections import defaultdict
from PIL import Image
import json
import yaml


# %%
with open("params.yaml") as f:
    params = yaml.safe_load(f)
ROOT = Path(__file__).resolve().parent.parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = params['dataset']['seed']
COCO_DIR = ROOT / "coco2017" / "val2017"
BATCH_SIZE = params["clip"]["batch_size"]

all_images = sorted(COCO_DIR.glob("*.jpg"))

selected_img = random.Random(SEED).sample(all_images, 500)

print(len(selected_img))

# %%
CLIP = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE)
PROCESSOR = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# Inference mode
CLIP.eval()

# %%
df = pd.read_csv(ROOT / "crops_metadata.csv")

embeddings = []

for i in tqdm(range(0, len(selected_img), BATCH_SIZE)):

    paths = selected_img[i:i + BATCH_SIZE]

    images = [
        Image.open(path).convert("RGB")
        for path in paths
    ]

    inputs = PROCESSOR(
        images=images,
        return_tensors="pt",
        padding=True
    ).to(DEVICE)

    with torch.inference_mode():
        features = CLIP.get_image_features(**inputs)

        # Normalize vectors
        features = torch.nn.functional.normalize(features, dim=-1)

    embeddings.append(features.cpu().numpy())

embeddings = np.vstack(embeddings).astype("float32")

print(embeddings.shape)

# %%
np.save(ROOT / "baseline_embeddings.npy", embeddings)

baseline_index = faiss.IndexFlatIP(512)
baseline_index.add(embeddings)

faiss.write_index(baseline_index, str(ROOT / "baseline_index.faiss"))

# %%
'''
Порівнюєи результати пошуку двох методів на однакових текстових запитах:

- baseline_index.faiss - 500 original img
- crop_index.faiss - obj embeddings (Grounding DINO)
'''
baseline_index = faiss.read_index(str(ROOT / "baseline_index.faiss"))
crop_index = faiss.read_index(str(ROOT / "crop_index.faiss"))

print("Baseline:", baseline_index.ntotal)
print("Crops:", crop_index.ntotal)

# %%
def search_images(index, text_embedding, image_paths, k=5):
    scores, indices = index.search(text_embedding, index.ntotal)

    results = []
    seen = set()

    for score, idx in zip(scores[0], indices[0]):
        path = str(image_paths[idx])

        if path not in seen:
            results.append((path, float(score)))
            seen.add(path)

        if len(results) == k:
            break

    return results

# %%
query = "a car"

inputs = PROCESSOR(
    text=[query],
    return_tensors="pt",
    padding=True
).to(DEVICE)

with torch.inference_mode():
    text_features = CLIP.get_text_features(**inputs)
    text_features = torch.nn.functional.normalize(text_features, dim=-1)

text_embedding = text_features.cpu().numpy().astype("float32")

# %%
baseline_results = search_images(
    baseline_index,
    text_embedding,
    selected_img,
    k=5
)

crop_results = search_images(
    crop_index,
    text_embedding,
    df["image"].tolist(),
    k=5
)

print("Baseline:", baseline_results)
print("Crops:", crop_results)

# %%
def show_results(results, title):
    fig, axes = plt.subplots(1, len(results), figsize=(15, 4))

    for i, (path, score) in enumerate(results):
        img = Image.open(ROOT / path).convert("RGB")

        axes[i].imshow(img)
        axes[i].set_title(f"Rank {i+1}\nScore: {score:.3f}")
        axes[i].axis("off")

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.close()


show_results(baseline_results, "Baseline: Full Image + CLIP")
show_results(crop_results, "Proposed: Grounding DINO + CLIP")

# %%
ANNOTATIONS = (
    ROOT / "coco2017" / "annotations" / "instances_val2017.json"
)

# %%
with open(ANNOTATIONS, "r") as f:
    coco = json.load(f)
'''
images: ID + pic name
annotations: objects on pic
categories: id and categories names
'''
print(coco.keys())

# %%
category_to_id = {
    c["name"]: c["id"]
    for c in coco["categories"]
}

image_categories = defaultdict(set)

for ann in coco["annotations"]:
    image_categories[ann["image_id"]].add(ann["category_id"])

selected_ids = {
    int(Path(path).stem)
    for path in selected_img
}

print("обрано зображень:", len(selected_ids))

for label in ["dog", "cat", "car", "person", "bicycle"]:
    category_id = category_to_id[label]

    relevant_ids = {
        img_id for img_id in selected_ids
        if category_id in image_categories[img_id]
    }

    print(f"{label}: {len(relevant_ids)} знайдено")

# %%
'''
retrieved_ids- фотографії, які повернув пошук
relevant_ids — фотографії, що містять потрібний об'єкт за COCO annotations
& — перетин множин: фотографії, які і правильні, і знайдені
'''
def recall_at_k(results, relevant_ids, k):
    retrieved_ids = {
        int(Path(path).stem)
        for path, score in results[:k]
    }

    return len(retrieved_ids & relevant_ids) / len(relevant_ids)

# %%
LABELS = ["dog", "cat", "car", "person", "bicycle"]
K_VALUES = [5, 10]

evaluation_results = []

for label in LABELS:

    # GT
    category_id = category_to_id[label]

    relevant_ids = {
        img_id for img_id in selected_ids
        if category_id in image_categories[img_id]
    }

    # EMBEDDINGS
    inputs = PROCESSOR(
        text=[f"a photo of a {label}"],
        return_tensors="pt",
        padding=True
    ).to(DEVICE)

    with torch.inference_mode():
        features = CLIP.get_text_features(**inputs)
        features = torch.nn.functional.normalize(features, dim=-1)

    text_embedding = features.cpu().numpy().astype("float32")

    # TWO METHODS
    baseline_results = search_images(
        baseline_index, text_embedding, selected_img, k=10
    )

    crop_results = search_images(
        crop_index, text_embedding, df["image"].tolist(), k=10
    )

    for k in K_VALUES:
        evaluation_results.append({
            "category": label,
            "K": k,
            "baseline_recall": recall_at_k(
                baseline_results, relevant_ids, k
            ),
            "crop_recall": recall_at_k(
                crop_results, relevant_ids, k
            )
        })

evaluation_df = pd.DataFrame(evaluation_results)
print(evaluation_df)

# %%
summary = evaluation_df.groupby("K")[
    ["baseline_recall", "crop_recall"]
].mean()

print(summary)

evaluation_df.to_csv(ROOT / "evaluation_results.csv", index=False)

# %%
pd.DataFrame({
    "image": [
        path.relative_to(ROOT).as_posix()
        for path in selected_img
    ]
}).to_csv(ROOT / "baseline_images.csv", index=False)

# %%
def precision_at_k(results, relevant_ids, k):
    retrieved_ids = {
        int(Path(path).stem)
        for path, score in results[:k]
    }

    correct = len(retrieved_ids & relevant_ids)

    return correct / k

# %%
precision_results = []

for label in LABELS:
    category_id = category_to_id[label]

    relevant_ids = {
        img_id for img_id in selected_ids
        if category_id in image_categories[img_id]
    }

    inputs = PROCESSOR(
        text=[f"a photo of a {label}"],
        return_tensors="pt",
        padding=True
    ).to(DEVICE)

    with torch.inference_mode():
        features = CLIP.get_text_features(**inputs)
        features = torch.nn.functional.normalize(features, dim=-1)

    text_embedding = features.cpu().numpy().astype("float32")

    baseline_results = search_images(
        baseline_index, text_embedding, selected_img, k=10
    )

    crop_results = search_images(
        crop_index, text_embedding, df["image"].tolist(), k=10
    )

    for k in [5, 10]:
        precision_results.append({
            "category": label,
            "K": k,
            "baseline_precision": precision_at_k(
                baseline_results, relevant_ids, k
            ),
            "crop_precision": precision_at_k(
                crop_results, relevant_ids, k
            )
        })

precision_df = pd.DataFrame(precision_results)
print(precision_df)

# %%
final_df = evaluation_df.merge(
    precision_df,
    on=["category", "K"]
)

print(final_df)

summary = final_df.groupby("K")[
    [
        "baseline_recall",
        "crop_recall",
        "baseline_precision",
        "crop_precision"
    ]
].mean()

print(summary)

final_df.to_csv(ROOT / "evaluation_results.csv", index=False)

# %%
results_5 = final_df[final_df["K"] == 5]

fig, axes = plt.subplots(1, 2, figsize=(13, 4))

results_5.plot(
    x="category",
    y=["baseline_precision", "crop_precision"],
    kind="bar",
    ax=axes[0],
    title="Precision@5"
)

results_5.plot(
    x="category",
    y=["baseline_recall", "crop_recall"],
    kind="bar",
    ax=axes[1],
    title="Recall@5"
)

for ax in axes:
    ax.set_xlabel("Object category")
    ax.set_ylabel("Score")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(["Baseline CLIP", "DINO + CLIP"])

plt.tight_layout()
plt.savefig(ROOT / "retrieval_comparison.png", dpi=300)
plt.close()

# %%
metrics = {
    f"{metric}@{k}": float(summary.loc[k, metric])
    for k in summary.index
    for metric in summary.columns
}

with open(ROOT / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)


