from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import torch
from config import BLIP2_MODEL, DEVICE

# Load BLIP captioning model once
processor = BlipProcessor.from_pretrained(BLIP2_MODEL)
model     = BlipForConditionalGeneration.from_pretrained(BLIP2_MODEL).to(DEVICE)
model.eval()

def generate_caption(image: Image.Image, max_new_tokens: int = 50) -> str:
    """Generate a product description using BLIP."""
    inputs = processor(images=image, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
    caption = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return caption.strip()