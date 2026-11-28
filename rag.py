import os
import chromadb
import requests
from dotenv import load_dotenv
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer, CrossEncoder

load_dotenv()

CHROMA_DIR = "chroma_db"
COLLECTION = "docs"
EMBED_MODEL = "all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 4

_embedder = None
_reranker = None


def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


def get_reranker():
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANK_MODEL)
    return _reranker


def _client():
    return chromadb.PersistentClient(path=CHROMA_DIR)


def get_collection():
    return _client().get_or_create_collection(
        COLLECTION, metadata={"hnsw:space": "cosine"}
    )


def reset_collection():
    try:
        _client().delete_collection(COLLECTION)
    except Exception:
        pass


def load_pdf(file):
    reader = PdfReader(file)
    return [
        {"page": i + 1, "text": page.extract_text() or ""}
        for i, page in enumerate(reader.pages)
    ]


def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            space = text.rfind(" ", start, end)
            if space > start + size // 2:
                end = space
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


def ingest_pdf(file, filename):
    pages = load_pdf(file)
    ids, docs, metas = [], [], []
    for p in pages:
        for i, chunk in enumerate(chunk_text(p["text"])):
            ids.append(f"{filename}-p{p['page']}-c{i}")
            docs.append(chunk)
            metas.append({"source": filename, "page": p["page"]})
    if not docs:
        return 0

    embeddings = get_embedder().encode(docs, show_progress_bar=False).tolist()
    col = get_collection()
    for s in range(0, len(docs), 500):
        col.upsert(
            ids=ids[s:s + 500],
            documents=docs[s:s + 500],
            metadatas=metas[s:s + 500],
            embeddings=embeddings[s:s + 500],
        )
    return len(docs)


def count_chunks():
    return get_collection().count()


def retrieve(query, k=TOP_K):
    col = get_collection()
    if col.count() == 0:
        return []
    q_emb = get_embedder().encode([query]).tolist()
    res = col.query(query_embeddings=q_emb, n_results=min(FETCH_K, col.count()))
    hits = [
        {"text": d, "source": m["source"], "page": m["page"], "distance": dist}
        for d, m, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0]
        )
    ]
    # Rerank: score each (question, chunk) pair, keep the best k
    scores = get_reranker().predict([(query, h["text"]) for h in hits])
    for h, s in zip(hits, scores):
        h["score"] = float(s)
    hits.sort(key=lambda h: h["score"], reverse=True)
    return hits[:k]


def call_llm(system, messages, max_tokens=1000):
    provider = os.getenv("LLM_PROVIDER", "anthropic").lower()
    model = os.getenv("LLM_MODEL")

    if provider == "anthropic":
        import anthropic
        client = anthropic.Anthropic()
        r = client.messages.create(
            model=model or "claude-sonnet-5-5",
            max_tokens=max_tokens,
            system=system,
            messages=messages,
        )
        return r.content[0].text

    if provider == "openai":
        from openai import OpenAI
        client = OpenAI()
        r = client.chat.completions.create(
            model=model or "gpt-4o-mini",
            messages=[{"role": "system", "content": system}] + messages,
            max_tokens=max_tokens,
        )
        return r.choices[0].message.content

    if provider == "ollama":
        url = os.getenv("OLLAMA_URL", "http://localhost:11434")
        r = requests.post(
            f"{url}/api/chat",
            json={
                "model": model or "llama3.2",
                "messages": [{"role": "system", "content": system}] + messages,
                "stream": False,
            },
            timeout=300,
        )
        r.raise_for_status()
        return r.json()["message"]["content"]

    raise ValueError(f"Unknown LLM_PROVIDER: {provider}")


def condense_question(question, history):
    if not history:
        return question
    convo = "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
    system = (
        "Rewrite the user's latest question as a standalone question, using the "
        "conversation for context. Return ONLY the rewritten question."
    )
    prompt = f"Conversation:\n{convo}\n\nLatest question: {question}"
    return call_llm(system, [{"role": "user", "content": prompt}], 200).strip()


SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions using ONLY the provided "
    "context. If the answer is not in the context, say \"I couldn't find that in "
    "the documents.\" Do not make things up. Mention the source file and page "
    "number when you use a fact."
)


def answer(question, history=None):
    standalone = condense_question(question, history or [])
    hits = retrieve(standalone)
    if not hits:
        return "No documents are indexed yet. Upload a PDF first.", []

    context = "\n\n".join(
        f"[Source: {h['source']}, page {h['page']}]\n{h['text']}" for h in hits
    )
    user_msg = f"Context:\n{context}\n\nQuestion: {standalone}"
    return call_llm(SYSTEM_PROMPT, [{"role": "user", "content": user_msg}]), hits