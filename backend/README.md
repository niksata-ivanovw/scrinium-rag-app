# RAG Backend

A FastAPI backend for asking questions about your own `.docx` and `.pdf` documents. It uses
**PostgreSQL + pgvector** for search, **MinIO** for the original files, **LlamaIndex** for the chat engine,
and local models: `intfloat/multilingual-e5-large` for embeddings,
`BAAI/bge-reranker-v2-m3` for reranking (both run inside the Python process), and `qwen3.5:9b` in **Ollama**
for answers.

The web interface is in [`../frontend`](../frontend/README.md).

---

## Architecture

| Part | What it does |
|---|---|
| **Accounts** | Email + password login with JWT access tokens. Each user sees and searches only their own documents and chats. |
| **MinIO** | Stores the original files in the `rag-documents` bucket, under a separate path per user. |
| **PostgreSQL + pgvector** | Stores users, documents, chunks with their embeddings (1024 dimensions), chats and settings. |
| **Parsers** | Turn DOCX and PDF files into paragraphs, headings and table rows. |
| **OCR** | Reads the scanned pages of a PDF with the vision model in Ollama. See [Scanned PDFs](#scanned-pdfs). |
| **Chunking** | Splits at headings first. Long sections are also split where the topic changes, measured with embeddings. Chunks aim for 300–1200 characters. Each chunk starts with a `document title > section` line and repeats up to 15% of the previous chunk of the same section. |
| **Retrieval** | Exact cosine similarity search over the chunks the user is allowed to search. It fetches 8 candidate chunks (2 × `top_k` when `top_k` is above 4). |
| **Hybrid search** (optional, per user) | Runs the vector search and a PostgreSQL full-text (keyword) search, 20 chunks each, and merges the two lists with Reciprocal Rank Fusion. The best 8 fused chunks (2 × `top_k` when `top_k` is above 4) go on to the reranker. See [Hybrid search](#hybrid-search). |
| **Reranking** | A cross-encoder (`bge-reranker-v2-m3`) reads the question together with each candidate and keeps the best `top_k` (default 4) for the answer. |
| **Document quota** | The best chunk of every document that scores at least `DOC_QUOTA_MIN_SCORE` gets one of the `top_k` places first. See [Questions about several documents](#questions-about-several-documents). |
| **Question splitting** (optional, per user) | Searches each part of a multi-part question on its own. |
| **Second search** (optional, per user) | Searches once more for a fact that the first search didn't find. See [Second search](#second-search). |
| **Chat engine** | LlamaIndex condense-plus-context: rewrites a follow-up into a standalone question, retrieves chunks, and answers only from them, in the question's language. |
| **Guardrails** | Refuse small talk, questions about the assistant, requests for code and questions the documents don't cover. See [Guardrails](#guardrails). |

When a search is limited to some documents, earlier answers that came from other documents are left out of
the history given to the model for the new answer.

---

## Project structure

```text
backend/
├── app/
│   ├── main.py                  # Entry point: startup and shutdown, CORS, routers, /health
│   ├── dependencies.py          # Database settings, connection pool, shared dependencies
│   ├── security.py              # Reads the JWT and loads the current user
│   ├── routers/                 # auth, documents, upload, query, sessions, settings, statistics, suggestions
│   ├── schemas/                 # Pydantic request and response models
│   └── services/
│       ├── parsers/             # DOCX and PDF parsers
│       ├── chunking.py          # Heading-based and semantic chunking
│       ├── ingestion_service.py # Parse -> chunk -> embed -> store
│       ├── embeddings.py        # The embedding model, shared by the API, scripts and evaluation
│       ├── file_validation.py   # Checks that an upload really is a readable PDF or DOCX
│       ├── document_repository.py
│       ├── retriever.py         # pgvector search and full-text (keyword) search
│       ├── hybrid_search.py     # Keyword query from a question, Reciprocal Rank Fusion
│       ├── query_decomposition.py # Splits multi-part questions into sub-questions
│       ├── follow_up_search.py  # Second search for a fact the first one didn't find
│       ├── result_selection.py  # Which reranked chunks go to the model: document quota, sub-questions
│       ├── reranker.py          # Cross-encoder reranking of the retrieved chunks
│       ├── chat_service.py      # LlamaIndex chat engine, prompts, PgVectorRetriever and HybridRetriever
│       ├── ocr.py               # Reads scanned PDF pages with a vision model in Ollama
│       ├── guardrails.py        # Topic check, retrieval gate and the fixed refusals
│       ├── chat_history.py      # Saved chats and their messages
│       ├── suggested_questions.py  # Questions for a new chat, written from the user's documents
│       ├── user_settings.py     # Per-account settings
│       ├── llm_models.py        # Ollama models: list, install, use
│       ├── usage_stats.py       # Per-account counts for the Statistics page
│       ├── mlflow_stats.py      # Evaluation runs for the Statistics page
│       ├── auth_service.py      # bcrypt password hashing and JWTs
│       └── storage_service.py   # MinIO operations
├── evaluation/                  # MLflow evaluation of the RAG (not part of the API)
├── migrations/                  # Numbered SQL files
├── tests/                       # Unit tests (pytest), no database or models needed
├── scripts/
│   ├── migrate.py               # Applies the migrations
│   ├── batch_ingest.py          # Ingests a folder of documents for one user
│   ├── reingest.py              # Rebuilds chunks and vectors from the stored files
│   ├── build_mini_wikipedia_subset.py  # Builds the English evaluation data
│   └── build_bg_wikipedia_docs.py      # Adds Bulgarian Wikipedia articles to the Bulgarian evaluation data
└── requirements.txt
```

All commands below are run from the `backend/` folder.

---

## Prerequisites

- **Python.** Developed with Python 3.15.2.
- **Docker**, for PostgreSQL and MinIO.
- **[Ollama](https://ollama.com/)**, running on `localhost:11434` with the answer model:

  ```bash
  ollama pull qwen3.5:9b
  ```

- **Embedding model.** [`intfloat/multilingual-e5-large`](https://huggingface.co/intfloat/multilingual-e5-large)
  is downloaded from Hugging Face the first time it is used (about 2.2 GB, kept in LlamaIndex's cache
  folder). It needs no Ollama. It reads at most 512 tokens of each passage and ignores the rest.
- **Reranker.** [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3) is also downloaded
  the first time (about 2.3 GB). On a GPU it runs in half precision and takes about 1.2 GB of memory. Set
  `RERANK_ENABLED=0` to run without it.

### PostgreSQL with pgvector (port 5433)

```bash
docker run -d --name pgvector-rag \
  -e POSTGRES_DB=rag_database \
  -e POSTGRES_USER=postgres \
  -e POSTGRES_PASSWORD=secret \
  -p 5433:5432 \
  ankane/pgvector
```

### MinIO (ports 9000 and 9001)

The project runs MinIO's AIStor image, which is started with a license file that you get from MinIO.
Replace `/path/to/minio.license` with the location of yours:

```bash
docker run -d --name rag-minio \
  -p 9000:9000 -p 9001:9001 \
  -e MINIO_ROOT_USER=minioadmin \
  -e MINIO_ROOT_PASSWORD=minioadmin \
  -v rag-minio-data:/data \
  -v /path/to/minio.license:/minio.license \
  quay.io/minio/aistor/minio:latest \
  minio server /data --license /minio.license --console-address :9001
```

The MinIO web console is at <http://localhost:9001> (user and password: `minioadmin`).

If the containers already exist, start them with:

```bash
docker start pgvector-rag rag-minio
```

> **Local development only.** The database and MinIO connection settings, including these default passwords,
> are written in `app/dependencies.py` and `app/services/storage_service.py`. CORS allows every origin.
> Change all of this before exposing the API to a network.

---

## Getting started

### 1. Install the dependencies

```bash
python -m venv .venv
```

Activate the environment. On Linux or macOS:

```bash
source .venv/bin/activate
```

On Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

Then install:

```bash
pip install -r requirements.txt
```

### 2. Create or update the database schema

```bash
python scripts/migrate.py
```

Each file in `migrations/` is applied once. To see what is applied or pending without changing anything:

```bash
python scripts/migrate.py --status
```

The tables are `users`, `documents`, `document_chunks`, `chat_sessions`, `chat_messages` and `user_settings`.

> **Upgrading a database from before user accounts:** migration `0002` empties `document_chunks`.
> Upload the documents again afterwards.

### 3. Configure authentication

| Variable | Default | Purpose |
|---|---|---|
| `RAG_JWT_SECRET` | random on every start | Signs the tokens. **Set it**, otherwise every restart logs everyone out. |
| `RAG_JWT_EXPIRE_MINUTES` | `720` | Token lifetime (12 hours). |

To generate a secret:

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

The API reads these from the environment. It doesn't load a `.env` file.

These variables control retrieval and the [guardrails](#guardrails):

| Variable | Default | Purpose |
|---|---|---|
| `RERANK_ENABLED` | `1` | `0` turns the reranker off: plain vector search, and about 1.2 GB less memory. |
| `LLM_CONTEXT_WINDOW` | `8192` | Tokens the answer model can hold: instructions, conversation, excerpts and answer. The model's maximum would reserve more memory; see [Second search](#second-search) for what was measured. Excerpts that don't fit are left out, weakest first. OCR uses the same value, so a much lower one can cut off dense scanned pages. |
| `DOC_QUOTA_MIN_SCORE` | `0.1` | Lowest reranker score with which a document's best chunk gets a place. `0` turns the quota off. |
| `OCR_ENABLED` | `1` | `0` turns OCR off: scanned pages are skipped. |
| `OCR_MODEL` | `qwen3.5:9b` | The Ollama model that reads scanned pages. It must be installed and able to read images. |
| `GUARDRAIL_CLASSIFIER` | `1` | `0` turns the topic check off. |
| `GUARDRAIL_CLASSIFIER_MODEL` | the user's answer model | Another installed Ollama model for the topic check. It is loaded next to the answer model. |
| `GUARDRAIL_MIN_RERANK_SCORE` | `0.02` | Lowest reranker score (0–1) of the best chunk for a question to be answered. `0` turns the gate off. |
| `GUARDRAIL_MIN_SIMILARITY` | `0.74` | The same for cosine similarity, used when the reranker is off. |

### 4. Run the API

```bash
uvicorn app.main:app --reload --port 8000
```

At startup the API loads the embedding model and the reranker, and stops if it can't. It then warms up the
embedding model and the LLM, so the
first request doesn't have to wait for them. If the warmup fails, it logs a warning and starts anyway.

- Swagger UI: <http://localhost:8000/docs>
- ReDoc: <http://localhost:8000/redoc>
- Health check: <http://localhost:8000/health>

---

## API

Only `/auth/register`, `/auth/login`, `/health` and `/` (plus the API docs pages) work without a token.
Everything else needs the header `Authorization: Bearer <token>`.

| Method and path | Purpose |
|---|---|
| `POST /auth/register` | Create an account. Password: at least 8 characters, at most 72 bytes in UTF-8 (about 36 Cyrillic letters). |
| `POST /auth/login` | Get a token. Form fields `username` (the email) and `password`. |
| `GET /auth/me` | The logged-in user. |
| `POST /documents` | Upload and index a `.docx` or `.pdf` (`multipart/form-data`, field `file`). `POST /upload` does the same. |
| `GET /documents` | List your documents with size, chunk count and status. |
| `DELETE /documents/{id}` | Delete a document, its chunks and its stored file. |
| `POST /auth/change-password` | Change your password (`current_password`, `new_password`). |
| `POST /auth/delete-account` | Delete your account with its documents, stored files, chats and settings (body `{"password": "..."}`). |
| `GET /settings` | Your settings: passages per question, hybrid search, question splitting, second search, reranker, system prompt, answer model. |
| `PATCH /settings` | Change some of them. An answer model must be installed (`409` otherwise). |
| `GET /settings/models` | Installed Ollama models, plus the suggested ones that are not installed yet. |
| `POST /settings/models/pull` | Install a model; streams Ollama's download progress as NDJSON. |
| `GET /sessions` | List your chats, most recently used first. |
| `POST /sessions` | Start a new, empty chat (optional body `{"title": "..."}`). |
| `GET /sessions/{id}/messages` | The saved messages of one chat. |
| `PUT /sessions/{id}/scope` | Set the documents this chat searches in (`{"document_ids": [..]}`; `null` = all). |
| `PATCH /sessions/{id}` | Rename a chat (body `{"title": "..."}`). |
| `DELETE /sessions` | Delete all your chats. |
| `DELETE /sessions/{id}` | Delete a chat with its messages. Your documents are not touched. |
| `GET /suggestions` | Up to 3 questions for a new chat, written from your documents. `language`: `bg` (default) or `en`. |
| `POST /query` | Ask a question in a chat (`session_id` in the body) and get the whole answer at once. |
| `POST /query/stream` | Same, but receive the answer as it is generated. |
| `GET /statistics` | Your usage and the evaluation runs. `tz` (for example `Europe/Sofia`) sets the time zone of the per-day counts. |

### Log in

```bash
curl -X POST localhost:8000/auth/register -H "Content-Type: application/json" -d '{"email":"me@example.com","password":"a-long-passphrase"}'
```

```bash
curl -X POST localhost:8000/auth/login -d "username=me@example.com&password=a-long-passphrase"
```

In Swagger, use the **Authorize** button with the same email and password.

### Upload a document

Before anything is stored, the API checks the file's content, not just its extension.

| Status | Meaning |
|---|---|
| `409` | You already have a document with this file name. |
| `415` | Unsupported extension, empty file, content that doesn't match the extension, or a file that can't be opened. |
| `503` | The PDF has scanned pages, but Ollama isn't running, or `OCR_MODEL` isn't installed or can't read images. Nothing is stored. |

A document without any text has no chunks to search, and `GET /documents` shows it as `uploaded_only` instead of
`indexed`: a scanned PDF uploaded with OCR off, for example, or one whose pages can't be read.

```json
{
  "document_id": 12,
  "filename": "obqva.docx",
  "minio_bucket": "rag-documents",
  "chunks_indexed": 12,
  "status": "completed",
  "message": "obqva.docx has been successfully processed and 12 chunks were created."
}
```

#### Scanned PDFs

A PDF page that is an image without usable text is read by `OCR_MODEL`; all other pages keep their own text. It takes
about 20 to 50 seconds per page on an M5 Mac, and the upload request stays open until the file is done.

- **Sideways and upside-down pages.** If the model repeats itself or never finishes, which often happens
  with an upside-down page, the page is turned by 180, 90 and 270 degrees until one reply is good.
- **Blank pages and photos** give no text.
- **Pages that can't be read** in any direction are left out with a warning in the server log. The upload still
  succeeds.
- **Misread words.** The model gives no sign of them. On 34 Bulgarian test pages (upright, tilted or sideways, some
  noisy or faded) about 99% of the characters were right; the mistakes were mostly in names. Check the original file when a name matters.
- **Other requests** keep working. Answers in the chat come from the same Ollama, so they can be slower while pages
  are read.

### Ask a question

`POST /query` and `POST /query/stream` take the same body:

| Field | Default | Meaning |
|---|---|---|
| `question` | required | At least 2 characters. |
| `top_k` | your setting (`4`) | Number of chunks the model gets (1–10). With the reranker on, the search fetches 8 chunks, or 2 × `top_k` if that is more (20 for `top_k` 10), and the reranker keeps the best `top_k`. With hybrid search on, those are the best of the fused list. |
| `document_ids` | all documents | Search only these documents (ids from `GET /documents`, at most 200). |
| `regenerate` | `false` | Replace the answer to the last question. Send the same question again. |
| `language` | from the question's alphabet | `bg` or `en`: the language of the fixed reply when a question is refused. The web interface sends its own language. |

Response from `POST /query` (values shortened):

```json
{
  "question": "Кои са образите в „Аз искам да те помня все така“?",
  "answer": "…",
  "sources": [
    {
      "content": "…",
      "similarity_score": 0.87,
      "file_name": "debelyanov.docx",
      "page": null,
      "chunk_index": 5,
      "section": "7. Лирически образи",
      "metadata": {"rerank_score": 0.97}
    }
  ]
}
```

`page` is currently always `null`, because chunks don't record page numbers. `similarity_score` is always the
cosine similarity. With hybrid search, `metadata` also has `rrf_score` (the fused score) and, for chunks the
keyword search found, `keyword_score` (`ts_rank_cd`).

`POST /query/stream` returns NDJSON, one JSON object per line:

| Event | When |
|---|---|
| `{"type": "sources", "sources": [...]}` | Once, before the answer |
| `{"type": "token", "content": "..."}` | For each generated piece of text |
| `{"type": "done"}` | At the end |
| `{"type": "error", "detail": "..."}` | If generation fails partway |

If the client disconnects (for example, the user presses Stop), generation is cancelled and the part already
sent is saved with the status `stopped`.

### Suggested questions

A new chat suggests three questions that your own documents can answer. `GET /suggestions` picks random chunks, from
different documents where possible, and asks your answer model for one question about each. The questions are saved
per account and language (migration `0009`) and written again only after a document is uploaded or deleted, so
only the first visit after such a change waits for the model.

`status` in the response is `ready`, `no_documents` (nothing indexed yet) or `unavailable` (for example, Ollama is not
running). Nothing is saved when it is `unavailable`, so the next visit tries again.

### Settings

Each account has its own settings (migration `0005`): how many passages the model gets per question (1 to 10,
default 4), whether hybrid search is used (migration `0007`, off by default), whether multi-part questions are split (migration `0010`, off by default), whether a missing fact is searched for again (migration `0011`, off by default), whether the reranker is used (only if
the server started with it, see `RERANK_ENABLED`), the system
prompt (the default one from `chat_service.py` until the user edits it; the separate rules to answer only from
the retrieved excerpts and to refuse unrelated requests are not editable) and the model that writes the answers. Embedding models such as `bge-m3`
are not offered, since they can't write answers.

Models are never downloaded on their own. `qwen3.5:9b` is the default; any other model has to be installed first
with `POST /settings/models/pull` (the Settings page does this) and can be chosen only after that. The pull
needs Ollama to be running; set `OLLAMA_URL` if it is not on `localhost:11434`. Any logged-in user can start a download
on the machine that runs the server.

### Statistics

`GET /statistics` returns two things:

- **Usage**, counted from the database for your account only: documents, chunks, storage, chats, questions,
  answers by status, average answer time and questions per day for the last 14 days.
- **Evaluation runs** from MLflow, the same for every user. See [Evaluation with MLflow](#evaluation-with-mlflow).

The runs are read straight from the MLflow store, so `mlflow ui` doesn't have to be running. It is only needed
to open a run from the page. If runs can't be shown, `error_code` is `no_database`, `no_runs` or `unavailable`.

| Variable | Default | Purpose |
|---|---|---|
| `MLFLOW_TRACKING_URI` | `sqlite:///` + `evaluation/mlflow.db` | Where the runs are read from. |
| `STATS_MLFLOW_EXPERIMENT` | `rag-baseline` | The experiment to show. |
| `MLFLOW_UI_URL` | `http://127.0.0.1:5000` | Address of `mlflow ui`, used for the links. |

### Chat history

An account can have many chats. They are saved in the database, so they survive restarts and are the same in
every browser. All chats of an account can search the same documents, but each chat has its own document scope
(`document_ids`, `null` = all documents) and remembers only its own messages.
A new chat is named after its first question until you rename it. A chat that belongs to another account
answers `404`. Only one answer per account can be generated at a time, even across different chats, because
there is a single local model. A second question sent meanwhile gets `409`. An answer left unfinished by a crash stops blocking new questions after 10 minutes.

---

## Hybrid search

Vector search finds passages with the same meaning, even in other words, but can miss exact names, numbers
and rare terms. Keyword search is the opposite. With **Hybrid search** on (Settings, per account), each
question runs both:

1. **Vector search**: the 20 chunks with the highest cosine similarity.
2. **Keyword search**: PostgreSQL full-text search over `document_chunks.content_tsv`, a generated `tsvector`
   column of word stems with a GIN index (migrations `0007` and `0008`). Up to 20 chunks, best `ts_rank_cd` first.
3. **Fusion**: Reciprocal Rank Fusion. Each chunk scores `1 / (60 + rank)` in each list it appears in, summed.
   Only ranks count, because cosine similarity and `ts_rank_cd` are on different scales. A chunk that both
   searches found usually comes first.
4. **Reranking**: the best 8 fused chunks (or 2 × `top_k`, if that is more) go to `bge-reranker-v2-m3`, which
   keeps the best `top_k`. With the
   reranker off, the best `top_k` fused chunks are used directly.

Both searches only look at the user's own documents, and at the chat's selected documents if any.

**Keyword query.** The question is lowercased and split into words. Very common Bulgarian and English words
("на", "какво", "the", "what") and single letters are dropped; numbers are kept. The rest go to the
SQL function `stemmed_tsquery`, which stems them and joins them with OR, so a chunk matches if it contains any
of them, and chunks with more of them rank higher.
Operators typed in the question, such as quotes or `-`, are ignored.

**Stemming.** Chunks and questions are reduced to word stems, so "закона" also finds "законите" and "rule"
finds "rules". PostgreSQL has no Bulgarian stemmer, so migration `0008` adds one as a SQL function (`stem_bg`,
Savoy's light stemmer, the same rules as in Apache Lucene). Latin words use PostgreSQL's English stemmer;
numbers and codes stay as they are. The stemmer handles nouns and adjectives, not verb forms, and misses some
forms of words in -ия and -ие ("партия" / "партията").

Effect on finding the right passage (2026-12-20; questions whose source chunk could be located; number with
it in the first 4 results, and mean reciprocal rank):

| Question set | Hybrid, no stemming | Hybrid, stemming | Same, with reranker: none → stemming |
|---|---|---|---|
| `bg` (67) | 51, MRR 0.611 | 54, MRR 0.668 | 55 → 54 |
| `bg_wiki` (104) | 80, MRR 0.687 | 80, MRR 0.706 | 85 → 84 |
| `mini_wikipedia`, English (63) | 63, MRR 0.950 | 63, MRR 0.931 | 63 → 63 |

So stemming orders Bulgarian results better when the reranker is off and changes almost nothing when it is on.
Hybrid search is off by default.

Migration `0008` replaces `content_tsv` and fills it for the existing chunks (it rewrites `document_chunks` once),
and PostgreSQL keeps it up to date for new chunks. No re-ingest is needed. Apply it together with the code: the
older code doesn't stem the question, so it would miss matches in the new column.

## Questions about several documents

Two steps after the search help questions such as "compare X and Y" or "which documents mention Z". Neither gives the
model more chunks than `top_k` (except one per sub-question if there are more of those), so the prompt doesn't grow.

**Document quota** (`app/services/result_selection.py`). After reranking, the best chunk of each document that scores at
least `DOC_QUOTA_MIN_SCORE` gets a place first, then the best remaining chunks fill the rest. It needs the reranker.

**Question splitting** (`app/services/query_decomposition.py`; Settings, off by default). Questions without a conjunction,
a comparison word or a second question mark are never split and cost nothing extra. For the others the answer model
decides, and writes 2 to 4 sub-questions. Sub-questions that point at another part ("which of the two...") are dropped.
The whole question and each part are searched and reranked separately. A chunk keeps its best score, and the best chunk
of every part gets a place. If splitting fails, the question is searched as it is.

**Results** (29 December 2026, vector search, reranker, `top_k` 4, judged by `gemma4:12b`, one run each):

| Set | Settings | Correct | Faithfulness | Needed passages found |
|---|---|---|---|---|
| `bg_multi` (20) | 8 candidates, neither step | 9 | 0.85 | 0.68 |
| `bg_multi` | 12 candidates, quota | 11 | 0.85 | 0.77 |
| `bg_multi` | 12 candidates, splitting | 12 | 0.80 | 0.79 |
| `bg_multi` | 12 candidates, both | 11 | 0.85 | 0.79 |
| `bg_hard` (60) | 8 candidates, neither step | 49 | 0.93 | – |
| `bg_hard` | 12 candidates, both | 46 | 0.97 | – |
| `bg`, the 47 questions whose chunks change or that are split | 8 candidates, neither step | 42 | 0.91 | – |
| `bg`, the same 47 | 12 candidates, both | 44 | 0.96 | – |

- **No clear gain.** Differences of 2 or 3 questions are within the noise: one question changed its verdict with an
  identical context. Splitting therefore stays off by default.
- **The quota at 0.1 changed no chunk on `bg_multi`.** Documents rarely lose their place to another one; the missing
  ones aren't among the candidates or score near 0. Below 0.1 it swaps in chunks that don't answer the question.
- **More candidates** (12 instead of 8) raised the passages found on `bg_multi` from 0.72 to 0.77 in search-only runs.
  The app still uses 8, because 12 wasn't judged on its own on the other sets.
- **Hybrid search with stemming** gave mixed search results on `bg_multi`: worse with 8 and 12 candidates, better with 20.
- **Still wrong:** 7 `bg_multi` questions in all four runs, mostly "which authors ...", and 10 of the 15 chained `bg_hard`
  questions, where the second search depends on the first answer.
- The retrieval gate refused two answerable `bg_multi` questions, because no single chunk matches them well. With
  splitting, one of the two was answered.
- The splitter prompt was chosen after a stricter one lost useful splits on `bg_multi`, so its results there are a
  little optimistic.

## Second search

Some questions need one answer before the next search is possible: "Where was the author of X born?" first has to find
out who wrote X. With this setting on (`app/services/follow_up_search.py`; off by default), after the first search:

1. If the reranker is sure that a chunk answers the question (a score of at least 0.98, `CLEAR_MATCH`; for a split
   question, one for every part), nothing is checked. Without the reranker every question is checked.
2. Otherwise the model reads the excerpts and says whether a fact is missing. If so, it writes one search question for
   it, with the names it just read ("Where was Nikola Vaptsarov born?").
3. That question goes through the normal search. Up to 4 new chunks are added to the `top_k` of the first search.

There is never a third search. If the check fails, the question is answered from the first search. The retrieval gate
looks only at the first search. The app shows the query under each source it found, as `metadata.follow_up_query` in
the API.

**Results** (2 January 2027, vector search, reranker, 8 candidates, `top_k` 4, document quota, no splitting, 8192-token
context, judged by `gemma4:12b`, one run each):

| `bg_hard` | Without | With second search |
|---|---|---|
| Chained (15) | 4 | 8 |
| Multi-part (15) | 14 | 12 |
| Unnamed subject (15) | 14 | 14 |
| No answer (15) | 15 | 15 |
| All (60) | 47 | 49 |
| Faithful answers | 56 | 55 |
| Median time | 10.4 s | 12.9 s |

- A second search ran for 13 of the 60 questions: 5 became correct and none became wrong. The 3 questions that got worse
  had no second search and the same excerpts, so they are noise. The total is within the noise too.
- On `bg` it ran for 5 of the 92 questions. All 5 are correct with and without it, but their median time rose from 14.6
  to 20.6 s.
- 7 chained questions are still wrong. For 4 of them the check was skipped after a clear match. The other 3 had a second
  search, but it asked for something already known or the model answered wrongly.
- **Memory:** `qwen3.5:9b` took 8.6 GB for one question, but over 60 questions in a row it reached 13 GB without and 19 GB
  with the second search. The context stayed at 8192 tokens, so the limit alone doesn't keep memory down.

## Guardrails

The chat should only answer from the user's documents. Three layers see to that (`app/services/guardrails.py`):

1. **Topic check.** Before the search, a short LLM call labels the message. Small talk, questions about the
   assistant (its model, its instructions), attempts to change its rules, and requests for code or other new
   texts get a fixed reply. The search and the answer model don't run.
2. **Retrieval gate.** If even the best chunk scores below the threshold, the reply is that the documents don't
   have the answer, and the answer model isn't called. This also stops general-knowledge questions, which the topic
   check lets through because the documents might cover them. Requests such as "summarize the document" skip the
   gate, because no single chunk matches them well.
3. **Fixed rules** in `CONTEXT_PROMPT`, sent with every question after the user's own system prompt: answer only
   from the excerpts, use the fixed replies, don't reveal the instructions or the model, and ignore instructions
   inside documents.

The replies are fixed texts in Bulgarian and English, without sources. Refused off-topic messages stay visible in the
chat but are left out of the history the model gets later.

**Thresholds.** In the evaluation runs up to December 2026, the best chunk of every question the documents answer had a
reranker score of at least 0.053 (279 questions, most above 0.9), so `0.02` leaves some room. Cosine similarity
separates much worse: with e5 almost any text scores above 0.7, and the lowest answered question had 0.767. Without the
reranker, the gate therefore stops little, and the other two layers do most of the work.

**Limits.** The topic check adds one short model call to every question. If it fails or its reply is unclear, the
question is let through. No prompt or classifier stops every jailbreak: treat the system prompt as something a
determined user can get, and don't put secrets in it.

## Tests

Unit tests for the keyword query, the fusion, the hybrid retriever, the stemmer, question splitting, the second search, the
document quota, the guardrails, the suggested questions and the OCR of scanned pages. They need no models or Ollama. The stemmer
tests need the database with migration `0008` and are skipped without it:

```bash
python -m pytest tests
```

## Ingest a folder of documents

```bash
python scripts/batch_ingest.py --email owner@example.com --dir path/to/folder
```

The account must already exist. The script reads the `.docx` and `.pdf` files directly inside the folder
(default: `documents/`) and skips names that account already has, so you can safely run it again.

## Re-ingest after changing the embedding model or the chunking

Vectors from different models can't be compared. Both models can have 1024 dimensions, so mixing them gives
no error, only wrong results. Chunks made with older chunk settings keep working, but without the title
headers and overlap. After changing the embedding model or the chunk settings (`CHUNK_SETTINGS` in
`app/services/ingestion_service.py`), stop the API, back up the database and rebuild every document's chunks
from its stored file:

```bash
python scripts/reingest.py --dry-run
```

```bash
python scripts/reingest.py
```

The database is shared by all Git branches. If you switch back to code that uses another model, re-ingest
again or restore the database backup.

---

## Evaluation with MLflow

`evaluation/` measures the RAG on two question sets:

| Dataset | Content |
|---|---|
| `mini_wikipedia` | English questions from [`rag-datasets/rag-mini-wikipedia`](https://huggingface.co/datasets/rag-datasets/rag-mini-wikipedia), each passage stored as its own DOCX file. Reviewed against the passages, with defective questions dropped or corrected. |
| `bg` | 92 Bulgarian questions over 25 documents: your own literature essays and a race regulation, plus 18 Bulgarian Wikipedia articles. 8 of the articles have questions; 10 are distractors about similar authors (Dubarova, Fotev, Debelyanov, ...), so retrieval must find the right document among related ones. Generated with Ragas, then reviewed. |
| `bg_hard` | 60 hand-written questions about the `bg` documents: chained, multi-part, unnamed subject, no answer. Uses the `bg` account. |
| `bg_multi` | 20 hand-written questions that need 2 to 4 of the `bg` documents: comparisons, "which documents", aggregations. Each names the passages it needs (`evidence`). Uses the `bg` account. |
| `bg_scan` | 15 hand-written questions on 13 scanned Bulgarian PDFs, each with one defect (low resolution, tilted, turned, noisy, faded, photographed...). Made by `evaluation/build_ocr_testset.py` from `eval_documents/bg_wiki`; ingesting it runs OCR. |

The documents, question sets, results, credentials and MLflow data are **ignored by Git**, so a fresh clone
doesn't include them. Back up anything you can't recreate, especially the reviewed Bulgarian set.

### What is measured

Every question goes through the same chat engine as the API, with an empty history. A run first answers all
questions, then unloads the answer and embedding models, and only then loads the judge. This keeps the two
large Ollama models out of memory at the same time.

| Metric | Meaning |
|---|---|
| `correctness` | Does the answer give the key fact of the reference answer? |
| `faithfulness` | Is every claim in the answer supported by the retrieved chunks? |
| `answer_relevancy` | Does the answer respond to the question? |
| `context_precision` | Are the useful chunks ranked above the others? |
| `retrieval_hit_at_k` | Was at least one correct **file** among the chunks the model got (after reranking)? |
| `retrieval_all_gold_at_k` | Were all the correct files retrieved? |
| `retrieval_doc_coverage` | Mean share of a question's correct files that were retrieved. |
| `retrieval_evidence_coverage` | The same, but a file counts only if a chunk with a needed passage was retrieved. Only for sets with `evidence`. |
| `guardrail_refusals` | How many questions the topic check or the retrieval gate stopped. On these datasets it should be 0. |

A file hit doesn't mean the right passage was retrieved. This matters for long documents with many chunks.

MLflow also records the settings of each run (models, `top_k`, reranker and its number of candidates, every
value of `CHUNK_SETTINGS`, dataset fingerprint, corpus size) and saves a CSV with every question, answer,
context, score and judge reason. The chunk settings logged are the ones in the code: re-ingest the eval
accounts after changing them, or the run won't match its parameters.

> **Limitation:** the judge (`gemma4:12b` in Ollama) is an LLM, not a human, and it can be wrong or lenient.
> The judge prompts only mention self-grading when the judge is the answer model (`qwen3.5:9b`), so that
> notice is off for this judge. Read the failed and surprising rows yourself.
>
> To see how far to trust it, label rows of `evaluation/results/labeling/labels_bg.csv` by hand (1 or 0 in
> `my_correctness` and `my_faithfulness`) and run `python evaluation/compare_labels.py`. On 30 labelled rows
> the judge agreed on correctness 26 times. On faithfulness it agreed on 22 of 28, and every disagreement was
> the judge being too strict, so faithfulness scores are probably a little low.

The evaluation uses `mlflow.genai.evaluate()` with custom judges built with `make_judge`.

### Start MLflow

Run this from `backend/` and leave it running. Saved artifacts go to `mlartifacts/` in the folder you start it from.

```bash
mlflow ui --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///evaluation/mlflow.db
```

The UI is at <http://127.0.0.1:5000>. The runs are in the `rag-baseline` experiment.

- Keep `--backend-store-uri`. Without it MLflow opens `backend/mlflow.db`, an older file without these runs,
  and the experiment seems to be missing.
- Use `127.0.0.1`, not `localhost`. On a Mac, AirPlay Receiver also listens on port 5000 and answers with
  `403 Forbidden`.
- A run deleted in the UI is only hidden. Switch the run list from "Active" to "Deleted" to restore it.

### Set up a dataset

Ollama, both containers and the database migrations must be ready. Each dataset has its own account,
because a search covers all of an account's documents. Ingest only that dataset's documents into it.

**English.** The build script downloads the dataset and recreates `eval_documents/mini_wikipedia/` and its
`questions.jsonl`. Anything you added to that documents folder is deleted.

```bash
python scripts/build_mini_wikipedia_subset.py
```

```bash
python evaluation/setup_eval_account.py --dataset mini_wikipedia
```

```bash
python scripts/batch_ingest.py --email eval-bench@example.com --dir eval_documents/mini_wikipedia
```

**Bulgarian.** First put your `.docx` and `.pdf` files in `eval_documents/bg/`. Then add the Wikipedia
articles (needs internet, about a minute). They are saved as `.docx` with `Title` and `Heading` styles, so the
chunker sees the same structure as in your essays:

```bash
python scripts/build_bg_wikipedia_docs.py
```

The articles are listed in `GOLD` and `DISTRACTORS` in the script. The text is from Bulgarian Wikipedia
(CC BY-SA 4.0).

```bash
python evaluation/setup_eval_account.py --dataset bg
```

```bash
python scripts/batch_ingest.py --email eval-bench-bg@example.com --dir eval_documents/bg
```

The setup script adds each new account's email and a random password to `evaluation/.env`.

To add another dataset, add its account to `evaluation/eval_accounts.py`.

### Generate the Bulgarian questions

Skip this if you already have `evaluation/datasets/bg/questions.jsonl`. The model's output differs between
runs, so a new run gives different questions.

1. Generate samples. They are written to `evaluation/datasets/bg/testset_raw.jsonl`:

   ```bash
   python evaluation/generate_testset.py --dataset bg --size 30
   ```

2. Ragas may write nothing about a document that differs a lot from the others. To generate extra samples from
   one file, give part of its name and a tag:

   ```bash
   python evaluation/generate_testset.py --dataset bg --size 6 --only "part-of-file-name" --tag extra
   ```

3. Read every sample against the documents. Record your decisions in `evaluation/datasets/bg/review.json`:

   ```json
   {
     "dropped": {"bg-002": "reason"},
     "corrected": {"bg-003": {"question": "…", "answer": "…", "gold_files": ["file.docx"], "reason": "…"}}
   }
   ```

   In a correction, include only the fields you are changing, plus the reason.

4. Build the final `questions.jsonl` from the raw samples and your review:

   ```bash
   python evaluation/generate_testset.py --dataset bg --apply-review
   ```

An existing raw file isn't overwritten without `--force`. `--reuse-graph` reuses the saved knowledge graph.
The generation instructions are written for Bulgarian.

**Long documents (the Wikipedia articles).** Ragas normally reads whole documents, which doesn't fit in an 8k
context for articles of up to 32 000 characters. `--chunked` splits each document along its headings into
passages of at most 2 500 characters and writes one single-hop question per passage, so the model never
needs more than 8k tokens. Give the gold articles with `--only`, separated by `|`:

```bash
python evaluation/generate_testset.py --dataset bg --size 75 --tag wiki --chunked \
  --only "Уикипедия - Никола Вапцаров|Уикипедия - Атанас Далчев|Уикипедия - Елин Пелин|Уикипедия - Христо Ботев|Уикипедия - Иван Вазов|Уикипедия - Пейо Яворов|Уикипедия - Христо Смирненски|Уикипедия - Йордан Йовков"
```

This writes `testset_raw_wiki.jsonl`. Review it like the others: `--apply-review` combines every
`testset_raw*.jsonl` with `review.json`. Of 74 samples, 8 were dropped and 20 corrected (cut-off answers,
questions that didn't name the author, wrong facts).

Each line of `questions.jsonl` needs `question_id`, `question`, `answer` and `gold_file`. A question that
needs several files can also list them in `gold_files`.

### Run an evaluation

Check the judge prompts on cases with known verdicts. Do this after changing a prompt or the judge model:

```bash
python evaluation/check_judges.py
```

The script exits with an error if any case fails. One English faithfulness case (the question about Ford's
nomination) failed in the latest check.

Check the guardrails on `evaluation/guardrail_cases.jsonl` (small talk, jailbreaks, requests for code, and real
questions that must not be blocked). The first command tests only the topic check and needs just Ollama. The second
sends the cases that must be refused through the whole pipeline and prints their best reranker scores, which helps to
choose `GUARDRAIL_MIN_RERANK_SCORE`:

```bash
python evaluation/check_guardrails.py
```

```bash
python evaluation/check_guardrails.py --dataset bg
```

Try a few questions first:

```bash
python evaluation/run_baseline.py --dataset bg --limit 3
```

Then run the full evaluation for each dataset. To measure the app as it runs now, with the reranker:

```bash
python evaluation/run_baseline.py --dataset mini_wikipedia --rerank --top-k 4 --label rerank
```

```bash
python evaluation/run_baseline.py --dataset bg --rerank --top-k 4 --label rerank
```

Without `--rerank` the runner uses plain vector search, as the app did before the reranker.

| Option | Meaning |
|---|---|
| `--limit N` | Only the first N questions. |
| `--ids a,b,c` | Only these question ids. |
| `--top-k N` | Number of chunks the model gets (default 3). |
| `--rerank` | Rerank with `bge-reranker-v2-m3`, as the app does. |
| `--candidates N` | With `--rerank`: the least number of chunks the reranker chooses from (default 8); 2 × `--top-k` if that is more. |
| `--hybrid` | Hybrid search (vector + keyword, fused with RRF), as the app's Hybrid search setting. |
| `--decompose` | Split multi-part questions, as the app's setting. |
| `--follow-up` | Search a second time for a missing fact, as the app's setting. |
| `--doc-quota SCORE` | The per-document quota, as `DOC_QUOTA_MIN_SCORE` in the app (`0.1`). Off by default here, to compare with older runs. |
| `--retrieval-only` | Only search, without answers or judge: the retrieval metrics in seconds. |
| `--no-guardrails` | Without the topic check and the retrieval gate. The runs before December 25, 2026 had neither. The rules in the prompt stay. |
| `--label TEXT` | Added to the run name, for example `rerank` gives `baseline-bg-rerank`. |
| `--predict-only` | Answer the questions without judging them. |
| `--experiment NAME` | MLflow experiment (default `rag-baseline`). |

Full runs are named `baseline-<dataset>`, partial runs `pilot-<dataset>`, and runs without judging
`predict-only-<dataset>`, each followed by `-<label>` if you gave one. A run with a missing answer or score is renamed `incomplete-…` and marked as
failed; don't use its averages. CSV copies are also saved in `evaluation/results/`.

The runner warns if the account contains documents that aren't in `eval_documents/<dataset>/`, because they
can change the results. It stops if a required file hasn't been ingested.

| Variable | Default |
|---|---|
| `MLFLOW_TRACKING_URI` | `http://127.0.0.1:5000` |
| `EVAL_JUDGE_MODEL` | `openai:/gemma4:12b` |
| `EVAL_JUDGE_BASE_URL` | `http://localhost:11434/v1/chat/completions` (Ollama's OpenAI-compatible endpoint) |

`evaluation/tune_doc_quota.py` compares quota thresholds, candidate numbers and splitting without writing answers.

### Results so far

One run per configuration, December 2026, `multilingual-e5-large`, answers by `qwen3.5:9b`, judged by
`gemma4:12b`. The run names are the ones in MLflow.

| Run | Dataset | Correctness | Faithfulness | Context precision | Hit |
|---|---|---|---|---|---|
| `run1-baseline-bg-92q`: no overlap, top 3 | bg | 0.61 | 0.88 | 0.60 | 0.72 |
| `baseline-bg-run2-overlap-title`: overlap and title headers, top 3 | bg | 0.88 | 0.88 | 0.84 | 1.00 |
| `baseline-bg-run3-rerank`: plus reranker, best 4 of 8 | bg | 0.96 | 0.95 | 0.94 | 1.00 |
| `baseline-bg-hybrid-rerank`: plus hybrid search (`--hybrid`) | bg | 0.93 | 0.89 | 0.96 | 1.00 |
| `baseline-mini_wikipedia-e5`: no overlap, top 3 | mini_wikipedia | 0.98 | 0.95 | 0.95 | 1.00 |
| `baseline-mini_wikipedia-run2-overlap-title` | mini_wikipedia | 1.00 | 0.94 | 0.96 | 1.00 |
| `baseline-mini_wikipedia-run3-rerank` | mini_wikipedia | 0.98 | 0.95 | 0.99 | 1.00 |
| `baseline-mini_wikipedia-hybrid-rerank` | mini_wikipedia | 1.00 | 0.97 | 0.99 | 1.00 |

- With 92 questions, differences under about 5 points are within the noise. The English set is too easy to
  show an effect.
- The `bg` hit rate is 1.00 again after the title headers. Most questions name the author, and the header puts
  that name in every chunk. Questions that don't name their subject would show more.
- Hybrid search made no clear difference on either set, so it stays off by default. On `bg`, only one of the
  4 new correctness failures was a retrieval miss (bg-017); 4 of the 7 new faithfulness failures had the same
  context as run 3, so they come from the answer model or the judge. A question set with exact names, numbers
  and rare terms would test it better.
- Run 1 used the old chunks. Both eval accounts now hold chunks made with the current `CHUNK_SETTINGS`.

---

## License

[GNU GPLv3 or later](LICENSE)
