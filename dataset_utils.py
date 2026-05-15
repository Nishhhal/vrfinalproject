import os
from config import EVAL_PARTITION_FILE, IMG_DIR

def load_eval_partition():
    """
    Returns three lists: train_images, query_images, gallery_images
    Each element is a tuple (image_name, item_id)
    """
    with open(EVAL_PARTITION_FILE, 'r') as f:
        lines = f.read().strip().splitlines()
    num_images = int(lines[0].strip())
    # lines[1] is header, skip
    data = []
    for line in lines[2:]:
        parts = line.strip().split()
        if len(parts) >= 3:
            img_name, item_id, status = parts[0], parts[1], parts[2]
            data.append((img_name, item_id, status))
    train = [(name, pid) for name, pid, s in data if s == 'train']
    query = [(name, pid) for name, pid, s in data if s == 'query']
    gallery = [(name, pid) for name, pid, s in data if s == 'gallery']
    return train, query, gallery

def get_image_path(img_name):
    """
    img_name is like 'img/WOMEN/Blouses_Shirts/id_00000001/02_1_front.jpg'
    We strip the leading 'img/' and join with IMG_DIR.
    """
    if img_name.startswith('img/'):
        relative = img_name[4:]
    else:
        relative = img_name
    return os.path.join(IMG_DIR, relative)