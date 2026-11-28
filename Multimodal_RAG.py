import streamlit as st
from PIL import Image
import numpy as np
import faiss
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Multimodal RAG System")
st.title("🎨 Multimodal RAG - Image + Text Search")
st.write("AWS Bedrock Style | FAISS + TF-IDF Embeddings")

# Sample Data
texts = [
    "A red sports car on road",
    "A cute cat sitting on sofa",
    "Beautiful mountains with snow",
    "A delicious burger with fries",
    "A laptop on office desk",
    "A dog playing in park"
]

# TF-IDF - Bina Torch ke chalega!
vectorizer = TfidfVectorizer()
embeddings = vectorizer.fit_transform(texts).toarray().astype('float32')

# FAISS Index
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

st.subheader("🔍 Search karo")
query = st.text_input("Kuch likho - jaise 'cat' ya 'car'", "cat")

if st.button("Search"):
    q_vec = vectorizer.transform([query]).toarray().astype('float32')
    D, I = index.search(q_vec, 3)
    st.write("### Results:")
    for idx in I[0]:
        st.success(f"✅ {texts[idx]}")

st.subheader("📷 Image Upload")
uploaded = st.file_uploader("Image upload karo", type=['jpg','png','jpeg'])
if uploaded:
    img = Image.open(uploaded)
    st.image(img, width=300)
    st.info("Image mil gayi! Iska text description FAISS me search ho sakta hai.")

st.subheader("📄 Saara Data")
for t in texts:
    st.write(f"- {t}")