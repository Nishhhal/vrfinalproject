import os

# ========== DATASET PATHS ==========
DATASET_ROOT = r"C:\Users\mnish\OneDrive\Desktop\vrfinalproject"

# ========== FILE PATHS ==========
IMG_DIR             = os.path.join(DATASET_ROOT, "img")
EVAL_PARTITION_FILE = os.path.join(DATASET_ROOT, "list_eval_partition.txt")

# ========== INDEX FILES ==========
INDEX_SAVE_PATH         = os.path.join(DATASET_ROOT, "gallery_index.faiss")
GALLERY_METADATA_PATH   = os.path.join(DATASET_ROOT, "gallery_metadata.pkl")
GALLERY_EMBEDDINGS_PATH = os.path.join(DATASET_ROOT, "gallery_embeddings.npy")

# ========== DEVICE ==========
DEVICE = "cpu"   # MX450 only has 2GB VRAM — not enough for BLIP

# ========== MODELS ==========
YOLO_MODEL = "yolov8n.pt"

#Fine-tuned CLIP from Kaggle
CLIP_MODEL = os.path.join(
    DATASET_ROOT, "fine_tuned_clip", "kaggle", "working", "fine_tuned_clip"
)

#A#B
#CLIP_MODEL = "openai/clip-vit-base-patch32"


# BLIP-1 captioning model (~900MB, fast on CPU)
BLIP2_MODEL = "Salesforce/blip-image-captioning-base"

# ========== RETRIEVAL ==========


#A
#ALPHA = 1.0

#B#C
ALPHA = 0.7
TOP_K = 10




# ========== FINE-TUNING ==========
BATCH_SIZE    = 32
EPOCHS        = 5
LEARNING_RATE = 1e-6
TEMPERATURE   = 0.07