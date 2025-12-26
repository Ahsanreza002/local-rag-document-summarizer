import os
import subprocess
import numpy as np
from PyPDF2 import PdfReader
import requests
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
import faiss
from dotenv import load_dotenv

# --------------------------
# Load Environment Variables
# --------------------------
load_dotenv()
LOCAL_LLM_MODEL = os.getenv("LOCAL_LLM_MODEL", "phi3")

# --------------------------
# Load Local Embedding Model
# --------------------------
local_embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# --------------------------
# PDF Extraction
# --------------------------
def extract_text_from_pdf(file_stream):
    reader = PdfReader(file_stream)
    text = ""
    for page in reader.pages:
        try:
            text += page.extract_text() + "\n"
        except:
            continue
    return text

# --------------------------
# URL Extraction
# --------------------------
def extract_text_from_url(url):
    response = requests.get(url, timeout=10)
    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "header", "footer", "nav"]):
        tag.extract()
    return soup.get_text(separator="\n").strip()

# --------------------------
# Clean & Chunk Text
# --------------------------
def clean_text(text):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)

def chunk_text(text, chunk_size=1000, overlap=200):
    text = clean_text(text)
    length = len(text)

    if length <= chunk_size:
        return [{"id": 0, "text": text}]

    chunks = []
    start = 0
    cid = 0

    while start < length:
        end = start + chunk_size
        chunks.append({"id": cid, "text": text[start:end]})
        start = end - overlap
        cid += 1

    return chunks

# --------------------------
# Local Embeddings
# --------------------------
def get_embeddings(texts):
    return local_embedder.encode(texts, convert_to_numpy=True)

# --------------------------
# FAISS Vector Store
# --------------------------
class FaissIndexWrapper:
    def __init__(self, dim):
        self.index = faiss.IndexFlatL2(dim)
        self.metadatas = []

    def add(self, vectors, metas):
        self.index.add(vectors)
        self.metadatas.extend(metas)

    def query(self, vector, top_k=5):
        D, I = self.index.search(vector, top_k)
        results = []
        for idx, score in zip(I[0], D[0]):
            if 0 <= idx < len(self.metadatas):
                results.append((self.metadatas[idx], score))
        return results

# --------------------------
# RAG Prompt Builder
# --------------------------
def build_prompt(chunks, query):
    context = "\n\n---\n\n".join([c["text"] for c in chunks])
    return f"""
Use the following document context to answer the question.

CONTEXT:
{context}

QUESTION:
{query}

Return:
1. Key Points
2. Insights
3. Summary
"""

# --------------------------
# ✅ Local LLM via OLLAMA
# --------------------------
def call_local_llm(prompt):
    try:
        result = subprocess.run(
            ["ollama", "run", LOCAL_LLM_MODEL],
            input=prompt,
            text=True,
            capture_output=True,
            encoding="utf-8"
        )
        return result.stdout.strip()
    except Exception as e:
        return f"Local LLM Error: {str(e)}"
