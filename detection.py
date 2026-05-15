from ultralytics import YOLO
from PIL import Image
import numpy as np
from config import YOLO_MODEL, DEVICE

# Load YOLO once
model = YOLO(YOLO_MODEL)
model.to(DEVICE)

def detect_and_crop(image_path, conf_thresh=0.3):
    """
    Returns cropped PIL Image of the largest detected clothing item.
    If no detection, returns original image.
    """
    img = Image.open(image_path).convert("RGB")
    results = model(img, conf=conf_thresh, verbose=False)
    detections = results[0].boxes
    if detections is None or len(detections) == 0:
        return img  # fallback
    # Get the largest bounding box (by area)
    max_area = 0
    best_box = None
    for box in detections:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        area = (x2 - x1) * (y2 - y1)
        if area > max_area:
            max_area = area
            best_box = (int(x1), int(y1), int(x2), int(y2))
    if best_box:
        cropped = img.crop(best_box)
        return cropped
    return img