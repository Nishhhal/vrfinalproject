import streamlit as st
from PIL import Image
import tempfile

st.set_page_config(page_title="Visual Product Search", layout="wide")
st.title("🛍️ Visual Product Search Engine")
st.write("Upload a clothing image, and we'll find similar products from the DeepFashion catalog.")

# Lazy imports – models load only when search is triggered
@st.cache_resource
def load_models():
    from retrieval import search
    from detection import detect_and_crop
    from captioning import generate_caption
    return search, detect_and_crop, generate_caption

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    col1, col2 = st.columns(2)
    with col1:
        st.image(uploaded_file, caption="Uploaded Image", width=300)
    
    # Load models (cached after first load)
    search, detect_and_crop, generate_caption = load_models()
    cropped = detect_and_crop(tmp_path)
    with col2:
        st.image(cropped, caption="Detected Clothing (Cropped)", width=300)
    
    if st.button("✅ Confirm Crop & Search"):
        with st.spinner("Generating caption and searching..."):
            caption = generate_caption(cropped)
            st.write(f"**Generated caption:** {caption}")
            results = search(tmp_path, k=10)  # or use TOP_K from config
        st.subheader("Top-10 Similar Products")
        for i, (img_name, item_id, cap, score) in enumerate(results, 1):
            st.markdown(f"**{i}. {img_name}** (item ID: {item_id}) – similarity: `{score:.4f}`")
            st.caption(f"Caption: {cap}")
            st.divider()