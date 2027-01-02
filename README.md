# RAG Assistant

Ask questions about your own Word and PDF documents and get answers with the passages they came from.
The models run locally with [Ollama](https://ollama.com/), and your documents are stored and processed on
your own machine in the default setup.

The interface is in Bulgarian or English (Bulgarian by default). Answers are requested in the language of the
question, whichever interface language you choose.

---

## Features

- **Private accounts:** each user has their own documents, chats and settings.
- **DOCX and PDF upload:** files are checked, split into passages and indexed. Scanned
  pages are read by the local vision model, which takes up to a minute per page.
- **Grounded answers:** the model is instructed to answer only from the retrieved passages, and to say when
  the answer isn't there.
- **Visible sources:** see which passages were retrieved for each answer.
- **Search scope:** search all documents or just the ones you pick.
- **Multiple chats:** streamed answers, follow-up questions, stop and regenerate. Chats are saved, can be
  renamed or deleted, and each has its own search scope.
- **Hybrid search (optional):** combines search by meaning with search by the words of the question, which helps with
  names, numbers and rare terms.
- **Settings:** passages per question, hybrid search, question splitting, second search, reranking, the system prompt and the answer model, which can be
  installed from the app.
- **Statistics:** your usage and the latest evaluation scores.
- **Look:** light and dark theme, Bulgarian and English interface.
- **Evaluation:** MLflow benchmarks on an English and a Bulgarian question set.

---

## How it works

```mermaid
flowchart LR
    UI["React web app"] -->|HTTP + JWT| API["FastAPI backend"]
    API -->|original files| MinIO[("MinIO")]
    API -->|users, chunks, vectors, chat| DB[("PostgreSQL + pgvector")]
    API -->|answers| Ollama["Ollama<br/>qwen3.5:9b"]
```

**When you upload a document**, the backend checks it, extracts its text, splits it into passages at headings
and topic changes, creates an embedding for each passage, and stores the passages and the original file. Each
passage starts with its document title and section, and repeats a little of the passage before it.

**When you ask a question**, it turns a follow-up into a standalone question if needed, finds the 8 most similar
passages among your documents, lets a reranker pick the 4 that best answer the question, and streams an answer
based on them. With hybrid search on, it also runs a keyword search and merges both result lists before the
reranker. You can change the number of passages, hybrid search, the reranker and the model in Settings.

| Layer | Technology |
|---|---|
| Frontend | React 19, TypeScript, Vite |
| Backend | FastAPI, LlamaIndex |
| Search and data | PostgreSQL with pgvector |
| File storage | MinIO |
| Models | `intfloat/multilingual-e5-large` (embeddings) and `BAAI/bge-reranker-v2-m3` (reranking) from Hugging Face, `qwen3.5:9b` in Ollama (answers) |
| Evaluation | MLflow, Ragas (to generate the Bulgarian questions) |

---

## Quick start

You need Python (developed with 3.15.2), Node.js (`^20.19.0` or `>=22.12.0`), Docker and Ollama.

### 1. Models and services

```bash
ollama pull qwen3.5:9b
```

The embedding model and the reranker (about 2.2 GB each) are downloaded from Hugging Face the first time
they are used.

Create the PostgreSQL and MinIO containers using the
[commands in the backend guide](backend/README.md#prerequisites). MinIO needs a license file.

### 2. Backend

From the repository root:

```bash
cd backend
```

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate
```

On Windows, use `.venv\Scripts\Activate.ps1` instead of the command above.

```bash
pip install -r requirements.txt
```

```bash
python scripts/migrate.py
```

```bash
uvicorn app.main:app --reload --port 8000
```

To stay logged in after the backend restarts, [set `RAG_JWT_SECRET`](backend/README.md#3-configure-authentication)
first.

### 3. Frontend

In a second terminal, from the repository root:

```bash
cd frontend
```

```bash
npm install
```

```bash
npm run dev
```

Open <http://localhost:5173> (or the address Vite prints), create an account, upload a document and ask a
question. The API's interactive documentation is at <http://localhost:8000/docs>.

---

## Evaluation

The project measures answer **correctness**, **faithfulness**, **relevancy** and **context precision**, and
checks whether the expected files were retrieved. Each full run is logged to MLflow with its settings and a
question-by-question CSV.

- **English:** a reviewed subset of
  [`rag-datasets/rag-mini-wikipedia`](https://huggingface.co/datasets/rag-datasets/rag-mini-wikipedia).
- **Bulgarian:** 92 questions generated with Ragas, then reviewed, over 25 documents: literature essays plus
  Bulgarian Wikipedia articles, 10 of which are distractors about similar authors. The documents and questions
  aren't included in this repository.

Latest results (December 2026, one run each, judged by `gemma4:12b`):

| Bulgarian, 92 questions | Correctness | Faithfulness | Context precision |
|---|---|---|---|
| Before: no overlap, top 3 by vector search | 0.61 | 0.88 | 0.60 |
| Overlap and title headers in chunks | 0.88 | 0.88 | 0.84 |
| Plus reranker, best 4 of 8 | 0.96 | 0.95 | 0.94 |

The English set was already near the maximum (correctness 0.98 to 1.00) and barely changed. With 92 questions,
differences under about 5 points are within the noise.

The answers are written by `qwen3.5:9b` and graded by a different model, `gemma4:12b` (Ollama). The grades
come from an LLM judge, so treat the scores with caution. They aren't an independent measure of quality. See the [evaluation guide](backend/README.md#evaluation-with-mlflow).

---

## Repository layout

```text
.
├── backend/     # FastAPI API, database migrations, scripts and evaluation
└── frontend/    # React web app
```

- [Backend guide](backend/README.md): setup, API reference, ingestion and evaluation
- [Frontend guide](frontend/README.md): features, configuration and structure

---

## Status and limitations

This is set up for **local development**, not for deployment as it is:

- Database and storage passwords are default values written in the code.
- The API accepts requests from any origin.
- Any logged-in user can download a model onto the server, and sees the same evaluation results.
- Answers can be wrong or incomplete. Check important ones against the sources.

---

## License

[GNU GPLv3 or later](backend/LICENSE)
