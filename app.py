import streamlit as st
import numpy as np
from utils import (
    extract_text_from_pdf,
    extract_text_from_url,
    chunk_text,
    get_embeddings,
    FaissIndexWrapper,
    build_prompt,
    call_local_llm
)

st.set_page_config(page_title="Local RAG Summarizer", layout="wide")
st.title("AI-Driven Document Summarizer (Local RAG with Ollama)")

if "faiss_index" not in st.session_state:
    st.session_state["faiss_index"] = None

with st.sidebar:
    st.header("Data Ingestion")

    ingest_mode = st.radio(
        "Select Input Method",
        ["Upload PDF", "URL", "Paste Text"]
    )

    if ingest_mode == "Upload PDF":
        pdf = st.file_uploader("Upload PDF", type=["pdf"])
        if pdf:
            st.session_state["raw_text"] = extract_text_from_pdf(pdf)
            st.success("PDF extracted successfully!")

    elif ingest_mode == "URL":
        url = st.text_input("Enter URL")
        if st.button("Fetch URL"):
            st.session_state["raw_text"] = extract_text_from_url(url)
            st.success("URL content extracted!")

    else:
        text = st.text_area("Paste your text here")
        if st.button("Load Text"):
            st.session_state["raw_text"] = text
            st.success("Text loaded!")

    st.header("Chunk Settings")
    chunk_size = st.number_input("Chunk Size", 200, 3000, 1000)
    overlap = st.number_input("Overlap", 0, 500, 200)

    if st.button("Build Index"):
        if "raw_text" not in st.session_state:
            st.error("Load data first!")
        else:
            chunks = chunk_text(st.session_state["raw_text"], chunk_size, overlap)

            texts = [c["text"] for c in chunks]
            embeddings = get_embeddings(texts)
            vectors = np.array(embeddings).astype("float32")

            index = FaissIndexWrapper(vectors.shape[1])
            metas = [{"chunk_id": i, "text": chunks[i]["text"]} for i in range(len(chunks))]

            index.add(vectors, metas)
            st.session_state["faiss_index"] = index
            st.success(f"Index built with {len(chunks)} chunks!")

st.header("Ask Your Question")

if st.session_state["faiss_index"] is None:
    st.warning("Build the index first.")
else:
    query = st.text_input("Enter your question:")
    top_k = st.slider("Top-K Retrieved Chunks", 1, 10, 5)

    if st.button("Run RAG Query"):
        q_embed = get_embeddings([query])[0]
        q_vec = np.array([q_embed]).astype("float32")

        results = st.session_state["faiss_index"].query(q_vec, top_k)
        retrieved_chunks = [r[0] for r in results]

        prompt = build_prompt(retrieved_chunks, query)
        output = call_local_llm(prompt)

        st.subheader("Generated Answer")
        st.write(output)

        st.subheader("Retrieved Chunks")
        for chunk in retrieved_chunks:
            with st.expander(f"Chunk {chunk['chunk_id']}"):
                st.write(chunk["text"])
