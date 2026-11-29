import os

import streamlit as st

import rag

st.set_page_config(page_title="Chat with your PDFs", page_icon="📚")
st.title("📚 Chat with your PDFs")

DEFAULT_MODELS = {
    "ollama": "llama3.2:1b",
    "anthropic": "claude-sonnet-5-5",
    "openai": "gpt-4o-mini",
}
PROVIDERS = list(DEFAULT_MODELS)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "flash" not in st.session_state:
    st.session_state.flash = None
if "init_provider" not in st.session_state:
    st.session_state.init_provider = os.getenv("LLM_PROVIDER", "ollama").lower()


def show_sources(sources):
    with st.expander("Sources"):
        for s in sources:
            st.markdown(
                f"**{s['source']}, page {s['page']}** · relevance {s.get('score', 0):.2f}"
            )
            st.caption(s["text"][:400] + "...")


def chat_as_markdown(messages):
    lines = ["# Chat export", ""]
    for m in messages:
        who = "You" if m["role"] == "user" else "Assistant"
        lines.append(f"**{who}:** {m['content']}")
        for s in m.get("sources") or []:
            lines.append(f"- source: {s['source']}, page {s['page']}")
        lines.append("")
    return "\n".join(lines)


with st.sidebar:
    # ----- Upload and index -----
    st.header("Documents")
    files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    use_ocr = st.checkbox(
        "OCR scanned pages",
        value=True,
        help="Reads text from image-only pages. Slower, needs Tesseract installed.",
    )
    if st.button("Index documents", disabled=not files):
        total_chunks = total_ocr = 0
        ocr_problem = None
        bar = st.progress(0.0, text="Starting...")
        for n, f in enumerate(files):

            def update(done, total, n=n, name=f.name):
                frac = (n + done / total) / len(files)
                bar.progress(frac, text=f"{name}: page {done}/{total}")

            result = rag.ingest_pdf(f, f.name, ocr=use_ocr, progress=update)
            total_chunks += result["chunks"]
            total_ocr += result["ocr_pages"]
            ocr_problem = ocr_problem or result["ocr_error"]
        bar.empty()

        msg = f"Indexed {total_chunks} chunks from {len(files)} file(s)."
        if total_ocr:
            msg += f" OCR was used on {total_ocr} scanned page(s)."
        if ocr_problem:
            msg += (
                " Some pages looked scanned but OCR could not run "
                f"({ocr_problem[:120]}). See the README for Tesseract setup."
            )
        kind = "warning" if ocr_problem else "success"
        if total_chunks == 0:
            kind = "error"
            msg = "No text found. Is this a scanned PDF? Turn on OCR and install Tesseract."
        st.session_state.flash = (kind, msg)
        st.rerun()

    if st.session_state.flash:
        kind, msg = st.session_state.flash
        getattr(st, kind)(msg)
        st.session_state.flash = None

    # ----- Indexed files: delete and filter -----
    docs = rag.list_documents()
    selected = []
    if docs:
        st.subheader("Indexed files")
        for name, n in docs.items():
            c1, c2 = st.columns([4, 1])
            c1.markdown(f"📄 **{name}**  \n{n} chunks")
            if c2.button("🗑", key=f"del_{name}", help=f"Delete {name}"):
                rag.delete_document(name)
                st.rerun()
        selected = st.multiselect("Search only in (empty = all files)", list(docs))
    else:
        st.caption("No documents indexed yet.")

    # ----- Settings -----
    st.header("Settings")
    hybrid = st.checkbox("Hybrid search (BM25 + vector)", value=True)

    with st.expander("Language model"):
        start = st.session_state.init_provider
        provider = st.selectbox(
            "Provider",
            PROVIDERS,
            index=PROVIDERS.index(start) if start in PROVIDERS else 0,
        )
        model = st.text_input(
            "Model", value=DEFAULT_MODELS[provider], key=f"model_{provider}"
        )
        os.environ["LLM_PROVIDER"] = provider
        os.environ["LLM_MODEL"] = model

        if provider != "ollama":
            env_name = f"{provider.upper()}_API_KEY"
            typed = st.text_input(
                f"{provider.title()} API key",
                type="password",
                key=f"key_{provider}",
                help="Kept in memory for this session only. Not saved to disk.",
            )
            if typed:
                os.environ[env_name] = typed
            if not os.getenv(env_name):
                st.warning(f"Enter your key, or set {env_name} in .env")

    # ----- Chat tools -----
    st.header("Chat")
    if st.session_state.messages:
        st.download_button(
            "Download chat (.md)",
            data=chat_as_markdown(st.session_state.messages),
            file_name="chat.md",
            mime="text/markdown",
        )
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

    if st.button("Clear database"):
        rag.reset_collection()
        st.session_state.messages = []
        st.rerun()

# ----- Chat history -----
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            show_sources(m["sources"])

# ----- New question -----
if question := st.chat_input("Ask something about your documents"):
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
    ]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching your documents..."):
                stream, sources = rag.answer_stream(
                    question, history, hybrid, selected or None
                )
            reply = st.write_stream(stream)
        except Exception as e:
            reply, sources = f"Error: {e}", []
            st.markdown(reply)
        if sources:
            show_sources(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "sources": sources}
    )