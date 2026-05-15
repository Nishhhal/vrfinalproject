import time
from retrieval import search

query_image = "/kaggle/input/datasets/demigod69/dress-shop/img/img/WOMEN/Blouses_Shirts/id_00000001/02_1_front.jpg"
print("Running search...")
start = time.time()
results = search(query_image, k=5)
elapsed = time.time() - start

print(f"\nSearch took: {elapsed:.1f} seconds")
print(f"\nTop 5 results:")
for i, (img_name, item_id, caption, score) in enumerate(results, 1):
    print(f"{i}. {img_name} | item: {item_id} | score: {score:.4f}")
    print(f"   Caption: {caption}")
    