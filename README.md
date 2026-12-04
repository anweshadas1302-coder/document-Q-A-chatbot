# 📚 Document Q&A Chatbot

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![ChromaDB](https://img.shields.io/badge/Vector%20DB-ChromaDB-orange)
![LLM](https://img.shields.io/badge/LLM-Ollama%20%7C%20Claude%20%7C%20OpenAI-green)

A Retrieval-Augmented Generation (RAG) app that lets you upload PDFs and chat with them. Answers are grounded in your documents and cite the **file and page** they came from. It runs fully offline with a local model, or with a cloud model if you prefer.

![App screenshot](docs/screenshot.png)

---

## ✨ Features

| | Feature | Details |
|---|---|---|
| 🔎 | **Hybrid search** | Combines semantic (vector) search with BM25 keyword search using Reciprocal Rank Fusion |
| 🎯 | **Cross-encoder reranking** | Retrieves 12 candidates, then re-scores them to keep the best 4 |
| 🧾 | **Source citations** | Every answer shows the file, page and relevance score of each supporting chunk |
| 🖼️ | **OCR for scanned PDFs** | Pages with no selectable text are read with Tesseract automatically |
| 💬 | **Follow-up questions** | Queries are rewritten using chat history, so "explain that more" works |
| ⚡ | **Streaming answers** | Responses appear word by word |
| 🗂️ | **Document management** | See indexed files, delete any file, or restrict a search to chosen files |
| 🔄 | **Switchable LLM** | Ollama (local, free), Anthropic Claude or OpenAI, selectable in the sidebar |
| 📥 | **Chat export** | Download the conversation with its sources as Markdown |
| 📊 | **Evaluation script** | Measures retrieval accuracy for vector only, vector + reranker and hybrid + reranker |

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A[PDF upload] --> B[Text extraction]
    B -->|scanned page| C[Tesseract OCR]
    B --> D[Chunking<br/>800 chars, 150 overlap]
    C --> D
    D --> E[Embeddings<br/>all-MiniLM-L6-v2]
    E --> F[(ChromaDB)]

    Q[User question] --> R[Query rewriting<br/>uses chat history]
    R --> V[Vector search]
    R --> K[BM25 keyword search]
    F --> V
    F --> K
    V --> M[Reciprocal Rank Fusion]
    K --> M
    M --> X[Cross-encoder reranker<br/>top 4 chunks]
    X --> L[LLM<br/>Ollama / Claude / OpenAI]
    L --> S[Streamed answer<br/>with sources]
```

---

## 🧰 Tech stack

| Layer | Technology |
|---|---|
| UI | Streamlit |
| PDF parsing | pypdf, PyMuPDF |
| OCR | Tesseract via pytesseract |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| Vector database | ChromaDB (persistent, cosine similarity) |
| Keyword search | rank-bm25 |
| Reranker | sentence-transformers CrossEncoder (`ms-marco-MiniLM-L-6-v2`) |
| LLM | Ollama (default `llama3.2:1b`), Anthropic, or OpenAI |

---

## 🚀 Getting started

### 1. Clone and install

```bash
git clone https://github.com/anweshadas1302-coder/document-Q-A-chatbot.git
cd document-Q-A-chatbot

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

### 2. Choose a language model

Copy the example settings file and edit it:

```bash
copy .env.example .env         # Windows
# cp .env.example .env         # macOS / Linux
```

**Option A: Local and free (Ollama)**

1. Install [Ollama](https://ollama.com) and pull a model: `ollama pull llama3.2:1b`
2. Set `LLM_PROVIDER=ollama` in `.env`

The app starts the Ollama server for you if it isn't already running.

**Option B: Cloud model**

Set `LLM_PROVIDER=anthropic` (or `openai`) and add the matching API key to `.env`. You can also switch providers and paste a key from the app's sidebar.

### 3. (Optional) Install Tesseract for scanned PDFs

Download the installer from the [UB Mannheim Tesseract builds](https://github.com/UB-Mannheim/tesseract/wiki) on Windows, or run `sudo apt install tesseract-ocr` on Linux or `brew install tesseract` on macOS.

If it isn't found automatically, point to it in `.env`:

```
TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe
```

### 4. Run

```bash
streamlit run app.py
```

Open http://localhost:8501, upload a PDF in the sidebar, click **Index documents**, and start asking questions.

---

## ⚙️ Configuration

Settings go in `.env` (see `.env.example`).

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `anthropic` | `ollama`, `anthropic` or `openai` |
| `LLM_MODEL` | provider default | Model name, e.g. `llama3.2:1b`, `claude-sonnet-5-5`, `gpt-4o-mini` |
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | none | Needed for the matching cloud provider |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama server address |
| `TESSERACT_CMD` | auto-detected | Full path to `tesseract.exe` |
| `OCR_LANG` | `eng` | Tesseract language code |

Retrieval settings (chunk size, top-k and so on) are constants at the top of `rag.py`.

---

## 📊 Evaluation

`evaluate.py` measures whether the retriever finds the correct page for a set of test questions. It needs no LLM, so it runs in seconds.

```bash
python evaluate.py              # retrieval accuracy
python evaluate.py --answers    # also checks LLM answers (slower)
```

Test questions live in `eval_questions.json`. Results are saved to `results.md`.

<!-- Run `python evaluate.py`, then paste the table from results.md below.
     Replace this comment and the placeholder table with your real numbers. -->

| Setup | Right page in top 1 | Right page in top 4 | Correct answers | Avg time per question |
|---|---|---|---|---|
| Vector only | – | – | – | – |
| Vector + reranker | – | – | – | – |
| Hybrid + reranker | – | – | – | – |

*Evaluated on N questions from one document. Small test sets are directional, not proof.*

---

## 📁 Project structure

```
document-Q-A-chatbot/
├── app.py               # Streamlit interface
├── rag.py               # Chunking, embeddings, hybrid retrieval, reranking, LLM calls
├── ocr.py               # PDF text extraction with OCR fallback
├── evaluate.py          # Retrieval evaluation across three setups
├── inspect_chunks.py    # Preview indexed chunks by page
├── eval_questions.json  # Test questions for evaluation
├── requirements.txt
└── .env.example
```

---

## 🧠 How it works

1. **Ingest.** Each page is read as text. Pages with almost no text are treated as scans and passed through OCR. Text is split into overlapping 800-character chunks, embedded, and stored in ChromaDB with its file name and page number.
2. **Rewrite.** For follow-up questions, the LLM turns the question into a standalone one using recent chat history.
3. **Retrieve.** The question is searched two ways, by meaning (vector) and by exact words (BM25). The two ranked lists are merged with Reciprocal Rank Fusion.
4. **Rerank.** A cross-encoder reads the question and each of the 12 candidates together and keeps the 4 best.
5. **Generate.** The LLM is told to answer only from those chunks and to say so when the answer isn't there. The answer streams back with its sources.

---

## ⚠️ Limitations

- Answer quality depends on the model. Small local models (such as the 1B default) are noticeably weaker than cloud models.
- OCR accuracy depends on scan quality. Handwriting and low-resolution scans read poorly.
- Only PDFs are supported so far, and tables or figures are not interpreted.
- Questions about a whole document ("summarize this") work less well than specific questions, because only a few chunks are retrieved.

---

## 🗺️ Roadmap

- [ ] Support DOCX, TXT and web pages
- [ ] Inline numbered citations in answers
- [ ] Automated tests and CI
- [ ] REST API and Docker image
- [ ] Hosted demo

---

## 🙌 Acknowledgements

Built with [Streamlit](https://streamlit.io), [ChromaDB](https://www.trychroma.com), [sentence-transformers](https://www.sbert.net), [Ollama](https://ollama.com) and [Tesseract](https://github.com/tesseract-ocr/tesseract).
