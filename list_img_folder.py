import os

img_dir = r"C:\Users\mnish\OneDrive\Desktop\visual_search_engine\img"
if os.path.exists(img_dir):
    print("Subfolders in img/:")
    for item in os.listdir(img_dir)[:10]:   # show first 10
        print(f"  {item}")
else:
    print(f"img folder not found at {img_dir}")