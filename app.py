import tempfile
import streamlit as st
from rag import load_pdf, chunk_pages, build_index, answer_detailed

st.set_page_config(page_title="Chat with your PDF", page_icon="📄")
st.title("📄 Chat with your PDF")
st.caption("Upload a PDF and ask questions about it.")


def show_sources(sources):
    """Show the passages used for an answer inside a collapsible section."""
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)} passages)"):
        for s in sources:
            st.markdown(f"**Page {s['page']}** · similarity {s['score']}")
            st.code(s["text"], language="text", wrap_lines=True)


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
            show_sources(msg.get("sources"))

    q = st.chat_input("Ask a question about your PDF...")
    if q:
        st.session_state.history.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.write(q)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    result = answer_detailed(q, st.session_state.index, st.session_state.chunks)
                    reply = result["text"]
                    if result["pages"]:
                        reply += f"\n\n**Source pages:** {result['pages']}"
                    sources = result["sources"]
                except Exception as e:
                    reply = f"Something went wrong: {e}"
                    sources = []
            st.write(reply)
            show_sources(sources)
        st.session_state.history.append(
            {"role": "assistant", "content": reply, "sources": sources}
        )
else:
    st.info("Upload a PDF above to get started.")
