import faiss
import numpy as np
import pickle
import torch
from PIL import Image
from transformers import BlipProcessor, BlipForImageTextRetrieval

from detection import detect_and_crop
from embedding import get_clip_embedding
from config import (
    INDEX_SAVE_PATH, GALLERY_METADATA_PATH,
    TOP_K, DEVICE, BLIP2_MODEL, ALPHA
)

# ──────────────────────────────────────────────
# Load FAISS index + gallery metadata (once)
# ──────────────────────────────────────────────
print("Loading FAISS index...")
index = faiss.read_index(INDEX_SAVE_PATH)

print("Loading gallery metadata...")
with open(GALLERY_METADATA_PATH, "rb") as f:
    gallery_metadata = pickle.load(f)   # list of (img_name, item_id, caption)

# ──────────────────────────────────────────────
# Load BLIP ITM model for re-ranking (once)
# Uses a dedicated ITM model — much smaller and
# faster than BLIP-2, designed exactly for this task
# ──────────────────────────────────────────────
ITM_MODEL = "Salesforce/blip-itm-base-coco"   # ~500MB, fast on CPU
print(f"Loading BLIP ITM re-ranking model ({ITM_MODEL})...")
itm_processor = BlipProcessor.from_pretrained(ITM_MODEL)
itm_model     = BlipForImageTextRetrieval.from_pretrained(ITM_MODEL).to(DEVICE)
itm_model.eval()
print("Models ready.\n")


# ──────────────────────────────────────────────
# ITM scoring helper
# ──────────────────────────────────────────────
def blip_itm_score(query_image: Image.Image, caption: str) -> float:
    """
    Compute BLIP ITM score for a (query image, caption) pair.
    Returns probability [0, 1] that image and text match.
    Higher = better semantic match.
    """
    inputs = itm_processor(
        images=query_image,
        text=caption,
        return_tensors="pt",
        truncation=True,
        max_length=64,
    ).to(DEVICE)

    with torch.no_grad():
        score = itm_model(**inputs, use_itm_head=True).itm_score

    # itm_score shape: (1, 2) — [no_match_prob, match_prob]
    match_prob = torch.nn.functional.softmax(score, dim=1)[0][1].item()
    return match_prob


# ──────────────────────────────────────────────
# Main search function
# ──────────────────────────────────────────────
def search(
    query_image_path: str,
    k: int = TOP_K,
    rerank_pool: int = None,
    use_reranking: bool = True,
) -> list[tuple[str, str, str, float]]:
    """
    Retrieve top-k similar products for a query image.

    Pipeline:
      1. YOLO crop the query image
      2. Generate fused CLIP embedding (image + auto-caption)
      3. ANN search in FAISS index → top rerank_pool candidates
      4. BLIP ITM re-rank candidates by image-caption compatibility
      5. Return top-k after re-ranking

    Args:
        query_image_path : path to the query image file
        k                : number of final results to return
        rerank_pool      : how many FAISS candidates to re-rank
                           (defaults to 3×k; larger = better but slower)
        use_reranking    : set False to skip ITM step (faster, lower quality)

    Returns:
        List of (img_name, item_id, caption, score) tuples, best first.
    """
    if rerank_pool is None:
        rerank_pool = max(k * 3, 30)

    # ── Step 1: crop query ─────────────────────
    cropped_query: Image.Image = detect_and_crop(query_image_path)

    # ── Step 2: embed query ────────────────────
    from captioning import generate_caption
    query_caption = generate_caption(cropped_query)

    query_emb = (
        get_clip_embedding(cropped_query, query_caption)
        .reshape(1, -1)
        .astype(np.float32)
    )

    # ── Step 3: ANN search ─────────────────────
    scores, indices = index.search(query_emb, rerank_pool)

    candidates = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        img_name, item_id, caption = gallery_metadata[idx]
        candidates.append({
            "img_name"  : img_name,
            "item_id"   : item_id,
            "caption"   : caption,
            "clip_score": float(score),
        })

    # ── Step 4: BLIP ITM re-ranking ───────────
    if use_reranking and len(candidates) > 0:
        for cand in candidates:
            cand["itm_score"] = blip_itm_score(cropped_query, cand["caption"])

        candidates.sort(key=lambda x: x["itm_score"], reverse=True)

        results = [
            (c["img_name"], c["item_id"], c["caption"], c["itm_score"])
            for c in candidates[:k]
        ]
    else:
        results = [
            (c["img_name"], c["item_id"], c["caption"], c["clip_score"])
            for c in candidates[:k]
        ]

    return results