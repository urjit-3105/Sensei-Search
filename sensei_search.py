import streamlit as st
import numpy as np
from sentence_transformers import SentenceTransformer
from PyPDF2 import PdfReader
from sklearn.metrics.pairwise import cosine_similarity
import re

# SenseiSearch: High-Performance Semantic Search Architect
# Self-Correction Protocol: 
# 1. Memory Management: Retaining only processed chunks and embeddings in session state.
# 2. PDF Robustness: Catching encoding and read errors via redundant exception handling.

st.set_page_config(page_title="SenseiSearch | Semantic Search", page_icon="🔍", layout="wide")

st.markdown("""
    <style>
    .main { background-color: #0e1117; color: #ffffff; }
    .stHeader { font-family: 'Inter', sans-serif; font-weight: 700; color: #00d4ff; }
    .confidence-badge { 
        background: linear-gradient(90deg, #00d4ff 0%, #0027ff 100%);
        padding: 4px 10px; border-radius: 12px; font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    """Load the semantic model; cached for single instance across user sessions."""
    return SentenceTransformer('all-MiniLM-L6-v2')

def extract_text_from_pdf(file):
    """
    Data Ingestion Phase: Extract text from PDF streams.
    Implements self-correction for encoding errors and memory bloat.
    """
    text = ""
    try:
        reader = PdfReader(file)
        # Limit extraction to prevent memory overhead for massive documents
        max_pages = 500
        for i, page in enumerate(reader.pages):
            if i > max_pages: 
                st.warning(f"File too large. Only the first {max_pages} pages were processed.")
                break
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    except Exception as e:
        st.error(f"Self-Correction Protocol: PDF Extraction Failure. Reason: {str(e)}")
        return None
    return text

def chunk_text(text, chunk_size=500, overlap=50):
    """Split text into overlapping semantic buckets."""
    # Simple regex based split for basic sentence/block boundary preservation
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
    return chunks

@st.cache_data
def get_embeddings(texts):
    """Embedding Generation Phase: Cached results for rapid re-querying."""
    model = load_model()
    return model.encode(texts)

def main():
    st.title("🏯 SenseiSearch")
    st.subheader("Architect-Grade Semantic Retrieval")

    with st.sidebar:
        st.header("1. Data Ingestion")
        uploaded_files = st.file_uploader("Upload Documents (PDF/TXT)", type=["pdf", "txt"], accept_multiple_files=True)
        
        if st.button("Clear Cache"):
            st.cache_resource.clear()
            st.cache_data.clear()
            st.success("Cache Cleared.")

    # State initialization for processed data
    if "processed_chunks" not in st.session_state:
        st.session_state.processed_chunks = []
    if "embeddings" not in st.session_state:
        st.session_state.embeddings = None

    # Processing trigger
    if uploaded_files:
        all_text = ""
        with st.status("Ingesting and Embedding documents...", expanded=True) as status:
            for uploaded_file in uploaded_files:
                if uploaded_file.name.endswith(".pdf"):
                    content = extract_text_from_pdf(uploaded_file)
                else:
                    content = uploaded_file.read().decode("utf-8", errors="ignore")
                
                if content:
                    all_text += content + "\n"
            
            if all_text:
                chunks = chunk_text(all_text)
                st.session_state.processed_chunks = chunks
                st.session_state.embeddings = get_embeddings(chunks)
                status.update(label="Architecting successful. Embeddings ready.", state="complete")

    st.header("2. Semantic Retrieval")
    query = st.text_input("Deep Search Query", placeholder="e.g., What is the system's performance architecture?")

    if query and st.session_state.embeddings is not None:
        model = load_model()
        query_embedding = model.encode([query])
        
        # Phase 3: Similarity Retrieval
        # Calculate Cosine Similarity
        similarities = cosine_similarity(query_embedding, st.session_state.embeddings).flatten()
        
        # Rank and filter top 5 results
        top_indices = similarities.argsort()[-5:][::-1]
        
        st.write("### Top Semantic Matches")
        for idx in top_indices:
            score = similarities[idx]
            # Convert 0-1 to 0-100% confidence
            confidence = round(score * 100, 2)
            
            # Filter low relevance matches
            if confidence > 10:
                with st.container():
                    st.markdown(f"**Confidence Score:** `<span class='confidence-badge'>{confidence}%</span>`", unsafe_allow_html=True)
                    st.info(st.session_state.processed_chunks[idx])
                    st.divider()
            else:
                st.write("*Low relevance results omitted.*")
    elif query:
        st.warning("Please upload documents first to enable semantic search.")

if __name__ == "__main__":
    main()
