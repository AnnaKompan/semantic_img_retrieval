
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import torch
import faiss

torch.set_num_threads(1)
faiss.omp_set_num_threads(1)

from PIL import Image
from transformers import CLIPModel, CLIPProcessor


# 1. Configuration
BASE_DIR = Path(__file__).resolve().parent
DEVICE = "cpu"

MODEL_NAME = "openai/clip-vit-base-patch32"

st.set_page_config(
    page_title="Semantic Image Retrieval",
    page_icon="🔎",
    layout="wide"
)


# 2. Load pretrained CLIP and saved FAISS indexes
@st.cache_resource
def load_models():
    model = CLIPModel.from_pretrained(MODEL_NAME).to(DEVICE)
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    model.eval()

    baseline_index = faiss.read_index(
        str(BASE_DIR / "baseline_index.faiss")
    )
    crop_index = faiss.read_index(
        str(BASE_DIR / "crop_index.faiss")
    )

    return model, processor, baseline_index, crop_index


@st.cache_data
def load_metadata():
    baseline_df = pd.read_csv(BASE_DIR / "baseline_images.csv")
    crop_df = pd.read_csv(BASE_DIR / "crops_metadata.csv")
    return baseline_df, crop_df


# 3. Text -> CLIP embedding
def encode_text(query, model, processor):

    inputs = processor(
        text=[query],
        return_tensors="pt",
        padding=True,
        truncation=True
    ).to(DEVICE)

    with torch.inference_mode():
        features = model.get_text_features(**inputs)
        features = torch.nn.functional.normalize(features, dim=-1)

    return features.cpu().numpy().astype("float32")


# 4. FAISS search -> unique original images
def search_images(index, embedding, image_paths, k=5):

    scores, indices = index.search(
        embedding,
        index.ntotal
    )

    results = []
    seen = set()

    for score, idx in zip(scores[0], indices[0]):

        if idx < 0:
            continue

        path = str(image_paths[idx]).replace("\\", "/")

        if path in seen:
            continue

        seen.add(path)
        results.append((path, float(score)))

        if len(results) >= k:
            break

    return results


# 5. Display retrieved images
def display_results(results):

    if not results:
        st.info("No images found.")
        return

    columns = st.columns(5)

    for i, (path, score) in enumerate(results):
        with columns[i % 5]:
            image_path = (
                BASE_DIR / "coco2017" / "val2017"
                / Path(path.replace("\\", "/")).name
            )

            if image_path.exists():
                st.image(
                    Image.open(image_path).convert("RGB"),
                    caption=f"Rank {i+1} | Score: {score:.3f}",
                    use_container_width=True
                )
            else:
                st.warning(f"Missing image: {image_path.name}")


# 6. Interface
st.title("Semantic Image Retrieval")
st.write("Compare full-image CLIP retrieval with object-based retrieval.")

query = st.text_input(
    "Describe what you want to find:",
    value="a dog"
)

k = st.slider("Number of results", 1, 10, 5)

model, processor, baseline_index, crop_index = load_models()
baseline_df, crop_df = load_metadata()

if st.button("Search", type="primary"):

    if not query.strip():
        st.warning("Please enter a search query.")
    else:
        embedding = encode_text(query, model, processor)

        baseline_results = search_images(
            baseline_index,
            embedding,
            baseline_df["image"].tolist(),
            k=k
        )

        crop_results = search_images(
            crop_index,
            embedding,
            crop_df["image"].tolist(),
            k=k
        )

        st.subheader("Baseline: CLIP on Full Images")
        display_results(baseline_results)

        st.divider()

        st.subheader("Proposed: Grounding DINO + CLIP")
        display_results(crop_results)
