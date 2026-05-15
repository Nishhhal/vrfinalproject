from PIL import Image
import torch
from transformers import CLIPProcessor, CLIPModel
from config import CLIP_MODEL, DEVICE, ALPHA

clip_model = CLIPModel.from_pretrained(CLIP_MODEL).to(DEVICE)

clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL)

def get_clip_embedding(image: Image.Image, text: str, alpha=ALPHA):
    """
    Returns fused normalized embedding: v = alpha * image_emb + (1-alpha) * text_emb
    """
    # Process image and text
    img_inputs = clip_processor(images=image, return_tensors="pt").to(DEVICE)
    text_inputs = clip_processor(text=text, return_tensors="pt", truncation=True).to(DEVICE)
    
    with torch.no_grad():
        # Get vision outputs and project to shared embedding space
        vision_outputs = clip_model.vision_model(**img_inputs)
        img_emb = vision_outputs.pooler_output  # shape (1, vision_dim)
        img_emb = clip_model.visual_projection(img_emb)  # project to shared dim
        
        # Get text outputs and project
        text_outputs = clip_model.text_model(**text_inputs)
        txt_emb = text_outputs.pooler_output  # shape (1, text_dim)
        txt_emb = clip_model.text_projection(txt_emb)  # project to shared dim
    
    # L2 normalize
    img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
    txt_emb = txt_emb / txt_emb.norm(dim=-1, keepdim=True)
    
    # Fuse
    fused = alpha * img_emb + (1 - alpha) * txt_emb
    fused = fused / fused.norm(dim=-1, keepdim=True)
    
    return fused.cpu().numpy().flatten()