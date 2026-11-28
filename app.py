import streamlit as st
import rag

st.set_page_config(page_title="Chat with your PDFs", page_icon="📚")
st.title("📚 Chat with your PDFs")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Documents")
    files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    if st.button("Index documents", disabled=not files):
        with st.spinner("Reading, chunking and embedding..."):
            total = 0
            for f in files:
                total += rag.ingest_pdf(f, f.name)
        st.success(f"Indexed {total} chunks from {len(files)} file(s).")

    st.caption(f"Chunks in database: {rag.count_chunks()}")

    if st.button("Clear database"):
        rag.reset_collection()
        st.session_state.messages = []
        st.rerun()

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("Sources"):
                for s in m["sources"]:
                    st.markdown(
                        f"**{s['source']}, page {s['page']}** · relevance {s.get('score', 0):.2f}"
                    )
                    st.caption(s["text"][:400] + "...")

if question := st.chat_input("Ask something about your documents"):
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
    ]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                reply, sources = rag.answer(question, history)
            except Exception as e:
                reply, sources = f"Error: {e}", []
        st.markdown(reply)
        if sources:
            with st.expander("Sources"):
                for s in sources:
                    st.markdown(
                        f"**{s['source']}, page {s['page']}** · relevance {s.get('score', 0):.2f}"
                    )
                    st.caption(s["text"][:400] + "...")

    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "sources": sources}
    )