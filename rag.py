import json
import os
import re
import shutil
import subprocess
import time

import chromadb
import requests
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from ocr import extract_pages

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


# ---------- Chunking ----------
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
def ingest_pdf(file, filename, ocr=True, progress=None):
    """
    Index one PDF. Returns a dict:
      {"chunks": int, "ocr_pages": int, "ocr_error": str or None}
    """
    global _bm25_cache
    data = file.getvalue() if hasattr(file, "getvalue") else file.read()
    pages, ocr_pages, ocr_error = extract_pages(data, ocr, progress)

    ids, docs, metas = [], [], []
    for p in pages:
        for i, chunk in enumerate(chunk_text(p["text"])):
            ids.append(f"{filename}-p{p['page']}-c{i}")
            docs.append(chunk)
            metas.append({"source": filename, "page": p["page"]})

    result = {"chunks": len(docs), "ocr_pages": ocr_pages, "ocr_error": ocr_error}
    if not docs:
        return result

    embeddings = get_embedder().encode(docs, show_progress_bar=False).tolist()
    col = get_collection()
    for s in range(0, len(docs), 500):
        col.upsert(
            ids=ids[s:s + 500],
            documents=docs[s:s + 500],
            metadatas=metas[s:s + 500],
            embeddings=embeddings[s:s + 500],
        )
    _bm25_cache = None
    return result


def count_chunks():
    return get_collection().count()


# ---------- Manage documents ----------
def list_documents():
    """Return {filename: number_of_chunks} for everything indexed."""
    data = get_collection().get(include=["metadatas"])
    counts = {}
    for m in data["metadatas"]:
        counts[m["source"]] = counts.get(m["source"], 0) + 1
    return counts


def delete_document(source):
    """Remove every chunk that came from one file."""
    global _bm25_cache
    get_collection().delete(where={"source": source})
    _bm25_cache = None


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
def retrieve(query, k=TOP_K, hybrid=True, sources=None):
    """sources: optional list of filenames to search in. None means all files."""
    col = get_collection()

    where = None
    if sources:
        sources = list(sources)
        where = (
            {"source": sources[0]}
            if len(sources) == 1
            else {"source": {"$in": sources}}
        )
        n = len(col.get(where=where, include=[])["ids"])
    else:
        n = col.count()
    if n == 0:
        return []

    pool = {}
    fused = {}

    q_emb = get_embedder().encode([query]).tolist()
    res = col.query(query_embeddings=q_emb, n_results=min(FETCH_K, n), where=where)
    for rank, (id_, d, m) in enumerate(
        zip(res["ids"][0], res["documents"][0], res["metadatas"][0])
    ):
        pool[id_] = {"text": d, "source": m["source"], "page": m["page"]}
        fused[id_] = fused.get(id_, 0) + 1 / (RRF_K + rank + 1)

    if hybrid:
        bm25, ids, docs, metas = get_bm25()
        scores = bm25.get_scores(tokenize(query))
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        rank = 0
        for i in top:
            if rank >= FETCH_K or scores[i] <= 0:
                break
            if sources and metas[i]["source"] not in sources:
                continue
            pool[ids[i]] = {
                "text": docs[i],
                "source": metas[i]["source"],
                "page": metas[i]["page"],
            }
            fused[ids[i]] = fused.get(ids[i], 0) + 1 / (RRF_K + rank + 1)
            rank += 1

    candidates = sorted(fused, key=fused.get, reverse=True)[:FETCH_K]
    hits = [dict(pool[i]) for i in candidates]

    scores = get_reranker().predict([(query, h["text"]) for h in hits])
    for h, s in zip(hits, scores):
        h["score"] = float(s)
    hits.sort(key=lambda h: h["score"], reverse=True)
    return hits[:k]


# ---------- Ollama: check, auto-start, settings ----------
def ollama_url():
    return os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")


def ollama_model():
    return os.getenv("LLM_MODEL") or "llama3.2:1b"


def _ollama_up():
    try:
        return requests.get(ollama_url(), timeout=2).status_code == 200
    except requests.RequestException:
        return False


def ensure_ollama(wait_seconds=60):
    """Make sure the Ollama server is running. Start it if it is not."""
    if _ollama_up():
        return

    exe = shutil.which("ollama")
    if exe is None:
        raise RuntimeError(
            "Ollama is not installed or not on PATH. "
            "Install it from https://ollama.com and restart the app."
        )

    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    subprocess.Popen(
        [exe, "serve"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=flags,
    )

    for _ in range(wait_seconds):
        time.sleep(1)
        if _ollama_up():
            return

    raise RuntimeError(
        "Ollama did not start in time. Close other apps to free memory, "
        "then open a terminal and run: ollama serve"
    )


def _ollama_payload(system, messages, stream):
    return {
        "model": ollama_model(),
        "messages": [{"role": "system", "content": system}] + messages,
        "stream": stream,
        "options": {"num_ctx": 2048},
        "keep_alive": "10m",
    }


def _check_ollama_response(r):
    if r.status_code == 404:
        raise RuntimeError(
            f"Model '{ollama_model()}' is not downloaded. "
            f"Run: ollama pull {ollama_model()}"
        )
    r.raise_for_status()


def _require_key(env_name):
    if not os.getenv(env_name):
        raise RuntimeError(
            f"No API key found. Enter your key in the sidebar under "
            f"'Language model', or set {env_name} in your .env file."
        )


# ---------- LLM (normal) ----------
def call_llm(system, messages, max_tokens=1000):
    provider = os.getenv("LLM_PROVIDER", "anthropic").lower()
    model = os.getenv("LLM_MODEL")

    if provider == "anthropic":
        _require_key("ANTHROPIC_API_KEY")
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
        _require_key("OPENAI_API_KEY")
        from openai import OpenAI
        client = OpenAI()
        r = client.chat.completions.create(
            model=model or "gpt-4o-mini",
            messages=[{"role": "system", "content": system}] + messages,
            max_tokens=max_tokens,
        )
        return r.choices[0].message.content

    if provider == "ollama":
        ensure_ollama()
        try:
            r = requests.post(
                f"{ollama_url()}/api/chat",
                json=_ollama_payload(system, messages, False),
                timeout=600,
            )
        except requests.RequestException:
            raise RuntimeError(
                "Lost connection to Ollama. It may have run out of memory. "
                "Close other apps and try again."
            )
        _check_ollama_response(r)
        return r.json()["message"]["content"]

    raise ValueError(f"Unknown LLM_PROVIDER: {provider}")


# ---------- LLM (streaming) ----------
def stream_llm(system, messages, max_tokens=1000):
    provider = os.getenv("LLM_PROVIDER", "anthropic").lower()
    model = os.getenv("LLM_MODEL")

    if provider == "anthropic":
        _require_key("ANTHROPIC_API_KEY")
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
        _require_key("OPENAI_API_KEY")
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
        ensure_ollama()
        try:
            with requests.post(
                f"{ollama_url()}/api/chat",
                json=_ollama_payload(system, messages, True),
                stream=True,
                timeout=600,
            ) as r:
                _check_ollama_response(r)
                for line in r.iter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    if data.get("message", {}).get("content"):
                        yield data["message"]["content"]
                    if data.get("done"):
                        break
        except requests.RequestException:
            raise RuntimeError(
                "Lost connection to Ollama. It may have run out of memory. "
                "Close other apps and try again."
            )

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


def _build_prompt(question, history, hybrid, sources):
    standalone = condense_question(question, history or [])
    hits = retrieve(standalone, hybrid=hybrid, sources=sources)
    if not hits:
        return None, []
    context = "\n\n".join(
        f"[Source: {h['source']}, page {h['page']}]\n{h['text']}" for h in hits
    )
    return f"Context:\n{context}\n\nQuestion: {standalone}", hits


# ---------- Full pipeline (normal, used by evaluate.py) ----------
def answer(question, history=None, hybrid=True, sources=None):
    user_msg, hits = _build_prompt(question, history, hybrid, sources)
    if not hits:
        return "No documents are indexed yet. Upload a PDF first.", []
    reply = call_llm(SYSTEM_PROMPT, [{"role": "user", "content": user_msg}])
    return reply, hits


# ---------- Full pipeline (streaming, used by the app) ----------
def answer_stream(question, history=None, hybrid=True, sources=None):
    """Returns (text_generator, source_chunks)."""
    user_msg, hits = _build_prompt(question, history, hybrid, sources)
    if not hits:
        def empty():
            yield "No documents are indexed yet. Upload a PDF first."
        return empty(), []
    gen = stream_llm(SYSTEM_PROMPT, [{"role": "user", "content": user_msg}])
    return gen, hits