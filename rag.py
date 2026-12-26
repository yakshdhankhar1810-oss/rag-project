from pypdf import PdfReader


def load_pdf(path):
    """PDF padhta hai aur har page ka text + page number return karta hai."""
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        text = " ".join(text.split())
        if text:
            pages.append({"page": i + 1, "text": text})
    return pages


def chunk_pages(pages, chunk_size=300, overlap=50):
    """Har page ko chhote chunks me todta hai. Har chunk me page number rehta hai."""
    chunks = []
    for p in pages:
        words = p["text"].split()
        start = 0
        while start < len(words):
            end = start + chunk_size
            chunks.append({"page": p["page"], "text": " ".join(words[start:end])})
            if end >= len(words):
                break
            start = end - overlap
    return chunks


# ---------- Step 4: Embeddings + FAISS ----------
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")


def build_index(chunks):
    """Har chunk ko embedding me badalta hai aur FAISS index banata hai."""
    texts = [c["text"] for c in chunks]
    vectors = model.encode(texts, show_progress_bar=True)
    vectors = np.array(vectors).astype("float32")
    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)
    return index


def search(query, index, chunks, k=3):
    """Sawaal ke sabse matching k chunks return karta hai."""
    q = model.encode([query]).astype("float32")
    distances, ids = index.search(q, k)
    return [chunks[i] for i in ids[0] if i != -1]


# ---------- Step 5: LLM se answer ----------
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()
def _setting(name):
    """Pehle environment/.env se padho, phir Streamlit secrets se."""
    value = os.getenv(name)
    if value:
        return value
    try:
        import streamlit as st
        return st.secrets.get(name)
    except Exception:
        return None


client = genai.Client(api_key=_setting("GEMINI_API_KEY") or _setting("GOOGLE_API_KEY"))
MODEL_NAME = _setting("GEMINI_MODEL") or "gemini-3.5-flash"


def answer(query, index, chunks, k=4):
    """Finds the best matching chunks and asks the LLM to answer from them only."""
    hits = search(query, index, chunks, k)
    context = "\n\n".join(f"[Page {h['page']}]\n{h['text']}" for h in hits)

    prompt = f"""You are a helpful study assistant.
Answer the question using ONLY the context below.
Always reply in English, even if the question is written in another language.
If the context does not contain the answer, reply with exactly one word: NOT_FOUND
(nothing else, no explanation).
If it does, explain clearly and simply, step by step when useful.

Context:
{context}

Question: {query}
"""
    response = client.models.generate_content(model=MODEL_NAME, contents=prompt)
    text = (response.text or "").strip()
    if "NOT_FOUND" in text:
        return "I couldn't find this in the document.", []
    pages_used = sorted({h["page"] for h in hits})
    return text, pages_used
