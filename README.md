# vrfinalproject
this is M nishal, anshul v and rishik's last project in colllege. Was done on kaggle because laptops arent powerful in general and kaggle provides strong GPUs. Lets Hope TA ayush helps us get good grades.



Multimodal Fashion Product Retrieval

This project implements an end-to-end multimodal fashion product retrieval system using YOLOv8, BLIP, Fine-Tuned CLIP, and FAISS.

Features
Clothing detection using YOLOv8
Semantic caption generation using BLIP
Multimodal embeddings using CLIP
Contrastive fine-tuning for fashion-domain retrieval
Efficient similarity search using FAISS
Interactive Streamlit application
Ablation study and evaluation metrics
Technologies Used
Python
PyTorch
Transformers
YOLOv8
FAISS
Streamlit
Evaluation Metrics
Recall@K
NDCG@K
mAP@K
Best Results
Metric	Value
Recall@10	0.9700
NDCG@10	0.8156
mAP@10	0.6365
Ablation Study
Case	Configuration
A	Vision-only CLIP
B	Frozen CLIP + BLIP
C	Fine-tuned CLIP + BLIP
Authors
Nishal M
Anshul V
Rishik
