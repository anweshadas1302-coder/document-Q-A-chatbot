import json
import os
import re

import chromadb
import requests
from dotenv import load_dotenv
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

load_dotenv()

CHROMA_DIR = "chroma_db"
COLLECTION = "docs"
EMBED_MODEL = "all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 4
FETCH_K = 12
RRF_K = 60

_embedder = None
_reranker = None
_bm25_cache = None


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
    global _bm25_cache
    _bm25_cache = None
    try:
        _client().delete_collection(COLLECTION)
    except Exception:
        pass


# ---------- Load and chunk ----------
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


# ---------- Embed and store ----------
def ingest_pdf(file, filename):
    global _bm25_cache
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
    _bm25_cache = None  # force the keyword index to rebuild
    return len(docs)


def count_chunks():
    return get_collection().count()


# ---------- Keyword index (BM25) ----------
def tokenize(text):
    return re.findall(r"\w+", text.lower())


def get_bm25():
    global _bm25_cache
    if _bm25_cache is None:
        data = get_collection().get(include=["documents", "metadatas"])
        bm25 = BM25Okapi([tokenize(d) for d in data["documents"]])
        _bm25_cache = (bm25, data["ids"], data["documents"], data["metadatas"])
    return _bm25_cache


# ---------- Retrieve: vector + BM25 -> fuse -> rerank ----------
def retrieve(query, k=TOP_K, hybrid=True):
    col = get_collection()
    n = col.count()
    if n == 0:
        return []

    pool = {}   # id -> chunk info
    fused = {}  # id -> fusion score

    # 1) Vector search
    q_emb = get_embedder().encode([query]).tolist()
    res = col.query(query_embeddings=q_emb, n_results=min(FETCH_K, n))
    for rank, (id_, d, m) in enumerate(
        zip(res["ids"][0], res["documents"][0], res["metadatas"][0])
    ):
        pool[id_] = {"text": d, "source": m["source"], "page": m["page"]}
        fused[id_] = fused.get(id_, 0) + 1 / (RRF_K + rank + 1)

    # 2) Keyword search (BM25), merged with Reciprocal Rank Fusion
    if hybrid:
        bm25, ids, docs, metas = get_bm25()
        scores = bm25.get_scores(tokenize(query))
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        for rank, i in enumerate(top[:FETCH_K]):
            if scores[i] <= 0:
                continue
            pool[ids[i]] = {
                "text": docs[i],
                "source": metas[i]["source"],
                "page": metas[i]["page"],
            }
            fused[ids[i]] = fused.get(ids[i], 0) + 1 / (RRF_K + rank + 1)

    candidates = sorted(fused, key=fused.get, reverse=True)[:FETCH_K]
    hits = [dict(pool[i]) for i in candidates]

    # 3) Rerank with a cross-encoder
    scores = get_reranker().predict([(query, h["text"]) for h in hits])
    for h, s in zip(hits, scores):
        h["score"] = float(s)
    hits.sort(key=lambda h: h["score"], reverse=True)
    return hits[:k]


# ---------- LLM (normal) ----------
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


# ---------- LLM (streaming) ----------
def stream_llm(system, messages, max_tokens=1000):
    provider = os.getenv("LLM_PROVIDER", "anthropic").lower()
    model = os.getenv("LLM_MODEL")

    if provider == "anthropic":
        import anthropic
        client = anthropic.Anthropic()
        with client.messages.stream(
            model=model or "claude-sonnet-5-5",
            max_tokens=max_tokens,
            system=system,
            messages=messages,
        ) as stream:
            for text in stream.text_stream:
                yield text

    elif provider == "openai":
        from openai import OpenAI
        client = OpenAI()
        stream = client.chat.completions.create(
            model=model or "gpt-4o-mini",
            messages=[{"role": "system", "content": system}] + messages,
            max_tokens=max_tokens,
            stream=True,
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    elif provider == "ollama":
        url = os.getenv("OLLAMA_URL", "http://localhost:11434")
        with requests.post(
            f"{url}/api/chat",
            json={
                "model": model or "llama3.2",
                "messages": [{"role": "system", "content": system}] + messages,
                "stream": True,
            },
            stream=True,
            timeout=300,
        ) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                data = json.loads(line)
                if data.get("message", {}).get("content"):
                    yield data["message"]["content"]
                if data.get("done"):
                    break

    else:
        raise ValueError(f"Unknown LLM_PROVIDER: {provider}")


# ---------- Rewrite follow-up questions ----------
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


def _build_prompt(question, history, hybrid):
    standalone = condense_question(question, history or [])
    hits = retrieve(standalone, hybrid=hybrid)
    if not hits:
        return None, []
    context = "\n\n".join(
        f"[Source: {h['source']}, page {h['page']}]\n{h['text']}" for h in hits
    )
    return f"Context:\n{context}\n\nQuestion: {standalone}", hits


# ---------- Full pipeline (normal, used by evaluate.py) ----------
def answer(question, history=None, hybrid=True):
    user_msg, hits = _build_prompt(question, history, hybrid)
    if not hits:
        return "No documents are indexed yet. Upload a PDF first.", []
    reply = call_llm(SYSTEM_PROMPT, [{"role": "user", "content": user_msg}])
    return reply, hits


# ---------- Full pipeline (streaming, used by the app) ----------
def answer_stream(question, history=None, hybrid=True):
    """Returns (text_generator, source_chunks)."""
    user_msg, hits = _build_prompt(question, history, hybrid)
    if not hits:
        def empty():
            yield "No documents are indexed yet. Upload a PDF first."
        return empty(), []
    gen = stream_llm(SYSTEM_PROMPT, [{"role": "user", "content": user_msg}])
    return gen, hits