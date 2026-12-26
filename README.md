# Chat with your PDF (RAG)

**Live demo:** https://rag-project-jpwkc6sdb4uw6cgaozvdu7.streamlit.app/

Upload a PDF and ask questions about it. The app finds the most relevant
parts of the document and uses an LLM to answer, with source page numbers.
If the answer is not in the document, it says so instead of guessing.

![screenshot](screenshot.png)

## How it works
1. Extract text from the PDF (pypdf)
2. Split it into overlapping chunks
3. Convert chunks to embeddings (sentence-transformers) and store them in FAISS
4. For each question, retrieve the top matching chunks
5. Send the chunks and the question to Gemini and show the answer with source pages

## Tech stack
Python, pypdf, sentence-transformers, FAISS, Gemini API, Streamlit

## Run locally
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt

Create a `.env` file:

    GEMINI_API_KEY=your_key
    GEMINI_MODEL=your_gemini_model_name

Then run:

    streamlit run app.py

## Future improvements
- Similarity threshold so unrelated chunks are never sent to the LLM
- Multiple PDFs and chat history memory
- Hybrid search (keyword + embeddings)
- Evaluation on a small test set of questions
