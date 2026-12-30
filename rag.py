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


import time
from google.genai import errors

# If the main model keeps failing, try these models in order.
FALLBACK_MODELS = ["gemini-3.5-flash-lite"]
# HTTP status codes that are usually temporary (rate limit / server busy).
RETRY_CODES = {429, 500, 503, 504}


def generate_with_retry(prompt, retries=3):
    """Call Gemini. Retry on temporary errors, then fall back to another model."""
    models = [MODEL_NAME] + [m for m in FALLBACK_MODELS if m != MODEL_NAME]
    last_error = None
    for model_name in models:
        for attempt in range(retries):
            try:
                return client.models.generate_content(model=model_name, contents=prompt)
            except errors.APIError as e:
                last_error = e
                if getattr(e, "code", None) not in RETRY_CODES:
                    raise  # a real error (bad key, bad request): do not retry
                time.sleep(2 ** attempt)  # wait 1s, 2s, 4s
    raise last_error


# Minimum similarity score a chunk needs to be sent to the LLM.
# Tune this using the output of calibrate.py.
MIN_SCORE = 0.28


def answer_detailed(query, index, chunks, k=4, min_score=None):
    """Answer a question and also return the source chunks that were used."""
    if min_score is None:
        min_score = MIN_SCORE

    not_found = "I couldn't find this in the document."
    scored = search_scored(query, index, chunks, k)
    hits = [(chunk, score) for chunk, score in scored if score >= min_score]

    # No chunk is similar enough: skip the LLM call completely.
    if not hits:
        return {"text": not_found, "pages": [], "sources": []}

    context = "\n\n".join(f"[Page {c['page']}]\n{c['text']}" for c, _ in hits)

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
    response = generate_with_retry(prompt)
    text = (response.text or "").strip()
    if "NOT_FOUND" in text:
        return {"text": not_found, "pages": [], "sources": []}

    sources = [
        {"page": c["page"], "score": round(s, 2), "text": c["text"]}
        for c, s in hits
    ]
    pages = sorted({s["page"] for s in sources})
    return {"text": text, "pages": pages, "sources": sources}


def answer(query, index, chunks, k=4, min_score=None):
    """Backward-compatible wrapper: returns (text, pages)."""
    result = answer_detailed(query, index, chunks, k, min_score)
    return result["text"], result["pages"]


def search_scored(query, index, chunks, k=4):
    """Return the top-k matching chunks together with a similarity score (0 to 1)."""
    q = model.encode([query]).astype("float32")
    distances, ids = index.search(q, k)
    results = []
    for dist, i in zip(distances[0], ids[0]):
        if i == -1:
            continue
        # FAISS returns squared L2 distance. For normalized vectors,
        # cosine similarity = 1 - (squared distance / 2).
        score = 1 - float(dist) / 2
        results.append((chunks[i], score))
    return results
