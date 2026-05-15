import os
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import CLIPModel, CLIPProcessor
from PIL import Image
from tqdm import tqdm
from ultralytics import YOLO as _YOLO

# ──────────────────────────────────────────────
# Kaggle Dataset Paths
# ──────────────────────────────────────────────

IS_KAGGLE = os.path.exists("/kaggle/input")

if IS_KAGGLE:

    DATASET_ROOT = "/kaggle/input/datasets/demigod69/dress-shop"

    IMG_DIR = os.path.join(DATASET_ROOT, "img/img")

    EVAL_PARTITION_FILE = os.path.join(
        DATASET_ROOT,
        "list_eval_partition.txt"
    )

    OUTPUT_DIR = "/kaggle/working"

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    BATCH_SIZE = 32

else:

    from config import (
        IMG_DIR,
        EVAL_PARTITION_FILE,
        DEVICE,
        BATCH_SIZE,
        LEARNING_RATE,
        EPOCHS,
        TEMPERATURE
    )

    OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

# ──────────────────────────────────────────────
# Hyperparameters
# ──────────────────────────────────────────────

EPOCHS = 5
LEARNING_RATE = 1e-6
TEMPERATURE = 0.07
MAX_SAMPLES = 5000

print(f"Environment : {'Kaggle' if IS_KAGGLE else 'Laptop'}")
print(f"Device      : {DEVICE}")
print(f"Dataset root: {DATASET_ROOT if IS_KAGGLE else 'from config.py'}")
print(f"Output dir  : {OUTPUT_DIR}")

# ──────────────────────────────────────────────
# Dataset utilities
# ──────────────────────────────────────────────

def load_eval_partition():

    with open(EVAL_PARTITION_FILE, "r") as f:
        lines = f.read().strip().splitlines()

    data = []

    for line in lines[2:]:

        parts = line.strip().split()

        if len(parts) >= 3:

            img_name, item_id, status = (
                parts[0],
                parts[1],
                parts[2]
            )

            data.append((img_name, item_id, status))

    train = [(n, p) for n, p, s in data if s == "train"]

    query = [(n, p) for n, p, s in data if s == "query"]

    gallery = [(n, p) for n, p, s in data if s == "gallery"]

    return train, query, gallery


def get_image_path(img_name: str) -> str:

    relative = (
        img_name[4:]
        if img_name.startswith("img/")
        else img_name
    )

    return os.path.join(IMG_DIR, relative)

# ──────────────────────────────────────────────
# YOLO Detection
# ──────────────────────────────────────────────

_yolo = _YOLO("yolov8n.pt")
_yolo.to(DEVICE)

def detect_and_crop(
    image_path: str,
    conf_thresh: float = 0.3
):

    img = Image.open(image_path).convert("RGB")

    results = _yolo(
        img,
        conf=conf_thresh,
        verbose=False
    )

    boxes = results[0].boxes

    if boxes is None or len(boxes) == 0:
        return img

    max_area = 0
    best_box = None

    for box in boxes:

        x1, y1, x2, y2 = box.xyxy[0].tolist()

        area = (x2 - x1) * (y2 - y1)

        if area > max_area:

            max_area = area

            best_box = (
                int(x1),
                int(y1),
                int(x2),
                int(y2)
            )

    return img.crop(best_box) if best_box else img

# ──────────────────────────────────────────────
# Freeze CLIP
# ──────────────────────────────────────────────

def freeze_clip_except_last_n_blocks(
    model: CLIPModel,
    n: int = 4
):

    for param in model.parameters():
        param.requires_grad = False

    vision_blocks = model.vision_model.encoder.layers

    total_blocks = len(vision_blocks)

    print(
        f"Vision encoder: {total_blocks} blocks — "
        f"unfreezing last {n}."
    )

    for block in vision_blocks[-n:]:

        for param in block.parameters():
            param.requires_grad = True

    for param in model.visual_projection.parameters():
        param.requires_grad = True

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    total = sum(
        p.numel()
        for p in model.parameters()
    )

    print(
        f"Trainable: {trainable:,} / {total:,} "
        f"({100 * trainable / total:.1f}%)"
    )

# ──────────────────────────────────────────────
# Contrastive Dataset
# ──────────────────────────────────────────────

class ContrastiveDataset(Dataset):

    def __init__(self, train_pairs):

        self.samples = train_pairs

        self.item_to_indices = {}

        for idx, (_, item_id) in enumerate(self.samples):

            self.item_to_indices.setdefault(
                item_id,
                []
            ).append(idx)

        self.samples = [
            s for s in self.samples
            if len(self.item_to_indices[s[1]]) > 1
        ]

        self.item_to_indices = {}

        for idx, (_, item_id) in enumerate(self.samples):

            self.item_to_indices.setdefault(
                item_id,
                []
            ).append(idx)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):

        img_path, item_id = self.samples[idx]

        image = detect_and_crop(img_path)

        candidates = self.item_to_indices[item_id]

        pos_idx = idx

        while pos_idx == idx:
            pos_idx = random.choice(candidates)

        pos_img_path, _ = self.samples[pos_idx]

        pos_image = detect_and_crop(pos_img_path)

        return image, pos_image


def collate_fn(batch):

    return (
        [b[0] for b in batch],
        [b[1] for b in batch]
    )

# ──────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────

def train_clip():

    print("\n" + "=" * 60)

    print("Loading training data...")

    train, _, _ = load_eval_partition()

    if MAX_SAMPLES and len(train) > MAX_SAMPLES:
        train = train[:MAX_SAMPLES]

    print(f"Using {len(train)} training pairs.")

    train_samples = [
        (get_image_path(name), pid)
        for name, pid in train
    ]

    dataset = ContrastiveDataset(train_samples)

    print(
        f"Dataset after filtering singletons: "
        f"{len(dataset)}"
    )

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=(DEVICE == "cuda"),
    )

    print("\nLoading CLIP model...")

    model = CLIPModel.from_pretrained(
        "openai/clip-vit-base-patch32"
    ).to(DEVICE)

    processor = CLIPProcessor.from_pretrained(
        "openai/clip-vit-base-patch32"
    )

    freeze_clip_except_last_n_blocks(model, n=4)

    optimizer = optim.AdamW(
        filter(
            lambda p: p.requires_grad,
            model.parameters()
        ),
        lr=LEARNING_RATE,
        weight_decay=1e-4,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS
    )

    loss_fn = nn.CrossEntropyLoss()

    print("\nStarting training...\n" + "=" * 60)

    best_loss = float("inf")

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0.0
        total_batches = 0

        progress_bar = tqdm(
            dataloader,
            desc=f"Epoch {epoch+1}/{EPOCHS}"
        )

        for batch_images, batch_pos_images in progress_bar:

            inputs = processor(
                images=batch_images,
                return_tensors="pt",
                padding=True,
            ).to(DEVICE)

            pos_inputs = processor(
                images=batch_pos_images,
                return_tensors="pt",
                padding=True,
            ).to(DEVICE)

            vision_outputs = model.vision_model(**inputs)

            pos_vision_outputs = model.vision_model(**pos_inputs)

            img_feats = model.visual_projection(
                vision_outputs.pooler_output
            )

            pos_feats = model.visual_projection(
                pos_vision_outputs.pooler_output
            )

            img_feats = (
                img_feats /
                img_feats.norm(dim=-1, keepdim=True)
            )

            pos_feats = (
                pos_feats /
                pos_feats.norm(dim=-1, keepdim=True)
            )

            logits_i2p = (
                img_feats @ pos_feats.T
            ) / TEMPERATURE

            logits_p2i = logits_i2p.T

            labels = torch.arange(
                len(batch_images),
                device=DEVICE
            )

            loss = 0.5 * (
                loss_fn(logits_i2p, labels)
                +
                loss_fn(logits_p2i, labels)
            )

            optimizer.zero_grad()

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            total_loss += loss.item()
            total_batches += 1

            progress_bar.set_postfix(
                loss=f"{loss.item():.4f}"
            )

        scheduler.step()

        avg_loss = total_loss / total_batches

        print(
            f"\nEpoch {epoch+1}/{EPOCHS} "
            f"— avg loss: {avg_loss:.4f}"
        )

        ckpt_dir = os.path.join(
            OUTPUT_DIR,
            f"fine_tuned_clip_epoch{epoch+1}"
        )

        os.makedirs(ckpt_dir, exist_ok=True)

        model.save_pretrained(ckpt_dir)

        processor.save_pretrained(ckpt_dir)

        print(f"Checkpoint saved → {ckpt_dir}/")

        if avg_loss < best_loss:

            best_loss = avg_loss

            best_dir = os.path.join(
                OUTPUT_DIR,
                "fine_tuned_clip"
            )

            os.makedirs(best_dir, exist_ok=True)

            model.save_pretrained(best_dir)

            processor.save_pretrained(best_dir)

            print(
                f"✓ Best model updated "
                f"(loss={best_loss:.4f})"
            )

    print("\n" + "=" * 60)

    print(
        f"Training complete. "
        f"Best avg loss: {best_loss:.4f}"
    )

# ──────────────────────────────────────────────
# Entry Point
# ──────────────────────────────────────────────

if __name__ == "__main__":
    train_clip()