"""
evaluation.py
─────────────
Computes Recall@K, NDCG@K, and mAP@K for K ∈ {5, 10, 15}
over the DeepFashion In-Shop query / gallery split.

Ground truth: two images are a correct match iff they share the same item_id.
"""

import os
import math
import numpy as np
from tqdm import tqdm

from dataset_utils import load_eval_partition, get_image_path
from retrieval import search

# ── How many queries to evaluate (set None for all) ──────────────
MAX_QUERIES = 100   # increase for final results, None = full set
K_LIST      = [5, 10, 15]


# ──────────────────────────────────────────────────────────────────
# Build a lookup: item_id → set of gallery image names
# (used to compute total relevant count per query)
# ──────────────────────────────────────────────────────────────────
def build_gallery_item_index(gallery):
    """Returns dict: item_id -> list of gallery image names."""
    item_index = {}
    for img_name, item_id in gallery:
        item_index.setdefault(item_id, []).append(img_name)
    return item_index


# ──────────────────────────────────────────────────────────────────
# Metric functions
# ──────────────────────────────────────────────────────────────────
def recall_at_k(retrieved, ground_truth_item_id, k):
    """
    Recall@K = 1 if at least one relevant item is in top-K, else 0.
    (Binary: was ANY correct item found?)
    """
    top_k_ids = [item_id for _, item_id, _, _ in retrieved[:k]]
    return 1.0 if ground_truth_item_id in top_k_ids else 0.0


def average_precision_at_k(retrieved, ground_truth_item_id, k, total_relevant):
    """
    AP@K = (sum of precision@i for each relevant hit in top-K) / min(K, total_relevant)

    total_relevant: total number of relevant items in the full gallery
                    (not just in top-K) — this is the correct AP denominator.
    """
    if total_relevant == 0:
        return 0.0

    relevant_found = 0
    precision_sum  = 0.0

    for i, (_, item_id, _, _) in enumerate(retrieved[:k], start=1):
        if item_id == ground_truth_item_id:
            relevant_found += 1
            precision_sum  += relevant_found / i   # precision at position i

    # Normalise by min(K, total_relevant) as per standard AP@K definition
    return precision_sum / min(k, total_relevant)


def ndcg_at_k(retrieved, ground_truth_item_id, k):
    """
    NDCG@K using binary relevance (1 = same item_id, 0 = different).

    DCG  = sum_{i=1}^{K}  rel_i / log2(i + 1)
    IDCG = DCG of ideal ranking (all relevant items at the top)
    NDCG = DCG / IDCG
    """
    # Build relevance list for top-K retrieved items
    relevance = [
        1.0 if item_id == ground_truth_item_id else 0.0
        for _, item_id, _, _ in retrieved[:k]
    ]

    # Pad to length k if fewer than k results returned
    while len(relevance) < k:
        relevance.append(0.0)

    # Compute DCG
    dcg = sum(
        rel / math.log2(i + 2)          # i+2 because i is 0-indexed, log2(pos+1)
        for i, rel in enumerate(relevance)
    )

    if dcg == 0.0:
        return 0.0

    # Compute IDCG — ideal: put all 1s first
    ideal = sorted(relevance, reverse=True)
    idcg  = sum(
        rel / math.log2(i + 2)
        for i, rel in enumerate(ideal)
    )

    return dcg / idcg if idcg > 0 else 0.0


# ──────────────────────────────────────────────────────────────────
# Main evaluation loop
# ──────────────────────────────────────────────────────────────────
def evaluate_all_queries(k_list=K_LIST, max_queries=MAX_QUERIES):
    _, queries, gallery = load_eval_partition()

    # Limit queries if needed
    if max_queries is not None and max_queries < len(queries):
        queries = queries[:max_queries]

    print(f"Evaluating {len(queries)} queries | gallery size: {len(gallery)}")
    print(f"K values: {k_list}\n")

    # Build item → gallery images index for AP denominator
    gallery_item_index = build_gallery_item_index(gallery)

    # Storage
    results = {k: {"recall": [], "ndcg": [], "ap": []} for k in k_list}
    skipped = 0

    for query_name, query_item_id in tqdm(queries, desc="Evaluating"):
        query_path = get_image_path(query_name)

        # Skip if image file doesn't exist
        if not os.path.exists(query_path):
            skipped += 1
            continue

        # Retrieve max(K) results so we can evaluate all K values in one call
        retrieved = search(query_path, k=max(k_list), use_reranking=True)

        # Total relevant items in gallery for this query
        total_relevant = len(gallery_item_index.get(query_item_id, []))

        for k in k_list:
            results[k]["recall"].append(
                recall_at_k(retrieved, query_item_id, k)
            )
            results[k]["ndcg"].append(
                ndcg_at_k(retrieved, query_item_id, k)
            )
            results[k]["ap"].append(
                average_precision_at_k(retrieved, query_item_id, k, total_relevant)
            )

    if skipped > 0:
        print(f"\nWarning: skipped {skipped} queries (image files not found)")

    # ── Print results table ───────────────────────────────────────
    print("\n" + "=" * 62)
    print(f"{'K':<5} {'Recall@K':>12} {'NDCG@K':>12} {'mAP@K':>12}")
    print("-" * 62)
    for k in k_list:
        recall = np.mean(results[k]["recall"])
        ndcg   = np.mean(results[k]["ndcg"])
        mapk   = np.mean(results[k]["ap"])
        print(f"K={k:<3} {recall:>12.4f} {ndcg:>12.4f} {mapk:>12.4f}")
    print("=" * 62)

    # Return results dict for further use if needed
    return {
        k: {
            "Recall@K": float(np.mean(results[k]["recall"])),
            "NDCG@K"  : float(np.mean(results[k]["ndcg"])),
            "mAP@K"   : float(np.mean(results[k]["ap"])),
        }
        for k in k_list
    }


if __name__ == "__main__":
    evaluate_all_queries()