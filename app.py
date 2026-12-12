import tempfile
import streamlit as st
from rag import load_pdf, chunk_pages, build_index, answer

st.set_page_config(page_title="Chat with your PDF", page_icon="📄")
st.title("📄 Chat with your PDF")
st.caption("Upload a PDF and ask questions about it.")

uploaded = st.file_uploader("Upload a PDF", type="pdf")

if uploaded is not None:
    if st.session_state.get("file_name") != uploaded.name:
        with st.spinner("Reading the PDF..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded.getbuffer())
                path = tmp.name
            pages = load_pdf(path)
            if not pages:
                st.error("No text found in this PDF (it may be scanned). Please try another PDF.")
                st.stop()
            chunks = chunk_pages(pages)
            index = build_index(chunks)
            st.session_state.file_name = uploaded.name
            st.session_state.chunks = chunks
            st.session_state.index = index
            st.session_state.history = []
        st.success(f"Ready! {len(pages)} pages, {len(chunks)} chunks.")

    for msg in st.session_state.history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    q = st.chat_input("Ask a question about your PDF...")
    if q:
        st.session_state.history.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.write(q)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    text, pages_used = answer(q, st.session_state.index, st.session_state.chunks)
                    reply = text + (f"\n\n**Source pages:** {pages_used}" if pages_used else "")
                except Exception as e:
                    reply = f"Something went wrong: {e}"
            st.write(reply)
        st.session_state.history.append({"role": "assistant", "content": reply})
else:
    st.info("Upload a PDF above to get started.")
