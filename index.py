import faiss
import numpy as np
import pickle
from tqdm import tqdm
from dataset_utils import load_eval_partition, get_image_path
from detection import detect_and_crop
from captioning import generate_caption
from embedding import get_clip_embedding
from config import INDEX_SAVE_PATH, GALLERY_EMBEDDINGS_PATH, GALLERY_METADATA_PATH

# ========== SET THIS FOR TESTING ==========
LIMIT = 100          # Number of gallery images to process (None = all)
# ==========================================

def build_gallery_index():
    _, _, gallery = load_eval_partition()
    if LIMIT:
        gallery = gallery[:LIMIT]
    print(f"Building index for {len(gallery)} gallery images...")
    
    embeddings = []
    metadata = []  # list of (image_name, item_id, caption)
    
    for img_name, item_id in tqdm(gallery):
        img_path = get_image_path(img_name)
        cropped = detect_and_crop(img_path)
        caption = generate_caption(cropped)
        emb = get_clip_embedding(cropped, caption)
        embeddings.append(emb)
        metadata.append((img_name, item_id, caption))
    
    embeddings = np.array(embeddings).astype(np.float32)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # Inner product (cosine on normalized vectors)
    index.add(embeddings)
    
    faiss.write_index(index, INDEX_SAVE_PATH)
    np.save(GALLERY_EMBEDDINGS_PATH, embeddings)
    with open(GALLERY_METADATA_PATH, 'wb') as f:
        pickle.dump(metadata, f)
    
    print(f"Index saved to {INDEX_SAVE_PATH}")
    print(f"Embeddings saved to {GALLERY_EMBEDDINGS_PATH}")
    print(f"Metadata saved to {GALLERY_METADATA_PATH}")

if __name__ == "__main__":
    build_gallery_index()