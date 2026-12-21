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
| **Chunking** | Splits at headings first. Long sections are also split where the topic changes, measured with embeddings. Chunks aim for 300–1200 characters. Each chunk starts with a `document title > section` line and repeats up to 15% of the previous chunk of the same section. |
| **Retrieval** | Exact cosine similarity search over the chunks the user is allowed to search. It fetches 8 candidate chunks (2 × `top_k` when `top_k` is above 4). |
| **Hybrid search** (optional, per user) | Runs the vector search and a PostgreSQL full-text (keyword) search, 20 chunks each, and merges the two lists with Reciprocal Rank Fusion. The best 8 fused chunks (2 × `top_k` when `top_k` is above 4) go on to the reranker. See [Hybrid search](#hybrid-search). |
| **Reranking** | A cross-encoder (`bge-reranker-v2-m3`) reads the question together with each candidate and keeps the best `top_k` (default 4) for the answer. |
| **Chat engine** | LlamaIndex condense-plus-context: rewrites a follow-up into a standalone question, retrieves chunks, and answers only from them, in the question's language. |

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
│   ├── routers/                 # auth, documents, upload, query, sessions, settings, statistics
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
│       ├── reranker.py          # Cross-encoder reranking of the retrieved chunks
│       ├── query_decomposition.py # Splits multi-part questions, merges the results of each part
│       ├── follow_up_search.py  # Second search for a fact the first one didn't find
│       ├── chat_service.py      # LlamaIndex chat engine, prompts, PgVectorRetriever and HybridRetriever
│       ├── chat_history.py      # Saved chats and their messages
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

One more variable controls retrieval:

| Variable | Default | Purpose |
|---|---|---|
| `LLM_CONTEXT_WINDOW` | `8192` | Tokens the answer model can hold: instructions, conversation, excerpts and answer. Excerpts that don't fit are left out, weakest first. |
| `RERANK_ENABLED` | `1` | `0` turns the reranker off: plain vector search, and about 1.2 GB less memory. |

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
| `GET /settings` | Your settings: passages per question, hybrid search, reranker, system prompt, answer model. |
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

There is no OCR. A scanned PDF with no text layer has no chunks to search, and `GET /documents` shows it
as `uploaded_only` instead of `indexed`.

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

### Ask a question

`POST /query` and `POST /query/stream` take the same body:

| Field | Default | Meaning |
|---|---|---|
| `question` | required | At least 2 characters. |
| `top_k` | your setting (`4`) | Number of chunks the model gets (1–10). With the reranker on, the search fetches 8 chunks, or 2 × `top_k` if that is more (20 for `top_k` 10), and the reranker keeps the best `top_k`. With hybrid search on, those are the best of the fused list. |
| `document_ids` | all documents | Search only these documents (ids from `GET /documents`, at most 200). |
| `regenerate` | `false` | Replace the answer to the last question. Send the same question again. |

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

### Settings

Each account has its own settings (migration `0005`): how many passages the model gets per question (1 to 10,
default 4), whether hybrid search is used (migration `0007`, off by default), whether the reranker is used (only if
the server started with it, see `RERANK_ENABLED`), the system
prompt (the default one from `chat_service.py` until the user edits it; the separate instruction to answer only from
the retrieved excerpts is not editable) and the model that writes the answers. Embedding models such as `bge-m3`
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

## Questions with several parts

A question such as "When was X founded and who designed Y?" is split into sub-questions before the search
(`app/services/query_decomposition.py`), because one search for the whole question often finds nothing for one half:

1. Questions without a conjunction ("и", "или", "and", "or"), a comparison word or a second question mark are
   not split and cost nothing extra.
2. For the others, the model that rewrites follow-ups decides whether the question asks for several facts and, if
   so, writes 2 to 4 sub-questions. If that fails, the question is searched as it is.
3. Each sub-question and the whole question go through the normal search (hybrid and reranker as set). The
   results are merged in turns, without repeats, up to 10 chunks, so every part keeps its best chunks.
   A split question therefore gets more chunks than the "passages per question" setting.
4. The answer prompt lists the sub-questions, so the model can check that none is left out.

**Partial answers.** The prompts tell the model to answer the parts the excerpts support and to say which parts are
missing. The same rule is in `CONTEXT_PROMPT`, so it also applies to users with their own system prompt.

**Debugging.** The API logs the sub-questions (`rag.decompose`), and each source has `metadata.sub_questions`, the
parts it was found for (an empty list: only the whole question found it). The app shows them under the source
as "Found for". A part that is missing from the answer and has no fitting source was a search miss; one that has
the right source was lost by the answer model.

**Effect** (2026-12-20, hybrid search and reranker on, `top_k` 4). 60 random pairs of questions from each Bulgarian
set, joined with "и"; number of pairs where the source passage of both halves was found:

| Question set | One search, 4 chunks | One search, 8 chunks | Split (about 8 chunks) |
|---|---|---|---|
| `bg` | 21 | 30 | 38 |
| `bg_wiki` | 28 | 40 | 37 |

So part of the gain comes from giving the model more chunks. The pairs were split by hand here, not by the model.
A split question takes longer to answer: one extra model call (up to 3.5 s on an M5), more searches and a longer prompt; about twice as long in our test.

## Second search

Some questions need one answer before the next search is possible: "Where was the author of X born?" first has to
find out who wrote X. After the first search (`app/services/follow_up_search.py`):

0. If the reranker is sure that a chunk answers the question (score of at least 0.98, `CLEAR_MATCH`; for a split
   question, one for every part), nothing is checked and the answer is written right away.
1. The model reads the excerpts and says whether a fact is missing. If so, it writes one search question for it,
   with the names it just read ("Where was Nikola Vaptsarov born?").
2. That question goes through the normal search. Up to 4 new chunks are added, 10 in total at most; the weakest chunks
   of the first search make room.
3. There is never a second extra round. If the check fails, the question is answered from the first search.

The app shows the query under each source it found ("Found by a second search"), as `metadata.follow_up_query` in
the API, and the log has it under `rag.follow_up`.

**Effect** (2026-12-20, hybrid search and reranker on, `top_k` 4). On 12 hand-written chained questions about the `bg`
documents, the needed fact was in the excerpts for 2 with one search and for 11 with the second one; average time went
from 9.8 to 14.3 s.

Checking every question made ordinary ones much slower, so the check is skipped after a clear match. At 0.98 all 12
chained questions are still checked. Going by the score for the whole question, so are 10 of the 92 `bg`, 6 of the
124 `bg_wiki` and 24 of the 63 English ones; split questions are checked more often (6 of 31 `bg` questions in all). With the skip, 11 of the 12 chained questions were answered correctly, in two runs each, and the median
time for 31 `bg` questions was 9.2 s (15.5 s when every question was checked, 7.4 s without splitting and second
search). The threshold was chosen on these questions. A chained question whose first search scores above it gets no
second search, and without the reranker every question is checked.

## Text around a match and numbered sources

- **Neighbouring chunks** (`app/services/neighbours.py`, `--neighbours`): the chunks right before and after the
  2 best results are added around them, in document order, for facts that sit in the next chunk. Off in the app since
  2026-12-21, because it didn't help on the hard set below (`neighbours=False` in `app/routers/query.py`).
- **Numbered sources** (`--cite`): each excerpt starts with `[1]`, `[2]`, ... and the answer cites them. The app shows
  every number as a button that opens and highlights that source.

## Hard question set (`bg_hard`)

60 hand-written questions about the `bg` documents, with answers checked against the text, in four kinds of 15:
chained (the second fact depends on the first), multi-part, questions that describe their subject instead of naming it,
and questions the documents don't answer. They are in `evaluation/datasets/bg_hard/questions.jsonl` (local only, like
the other sets) and use the `bg` account (`SHARED_DOCUMENTS` in `evaluation/eval_accounts.py`).

Correct answers, 2026-12-21, hybrid search, reranker, `top_k` 4, judged by `gemma4:12b`:

| Run | Chained | Multi-part | Unnamed subject | No answer | All | Faithfulness | Median time |
|---|---|---|---|---|---|---|---|
| `baseline-bg_hard-hybrid-rerank` | 2/15 | 10/15 | 15/15 | 15/15 | 0.70 | 0.97 | 7.9 s |
| `baseline-bg_hard-app-now` (`--decompose --follow-up`) | 8/15 | 15/15 | 15/15 | 15/15 | 0.88 | 0.97 | 11.6 s |
| `baseline-bg_hard-app-neighbours` (plus `--neighbours`) | 7/15 | 15/15 | 15/15 | 14/15 | 0.85 | 0.95 | 17.3 s |
| `baseline-bg_hard-app-neighbours-cite` (plus `--cite`) | 7/15 | 15/15 | 13/15 | 15/15 | 0.83 | 0.93 | 15.7 s |

- Splitting and the second search help a lot on this set. The neighbouring chunks and the numbered sources don't
  change the score beyond noise (one question is 1.7 points).
- The check for a missing fact is skipped after a clear match (`CLEAR_MATCH`). That skipped 6 of the 15 chained
  questions, because the reranker is sure about the first step, and 5 of those 6 were wrong. Of the 9 checked, 7 were right.

## Tests

Unit tests for the keyword query, the fusion, the hybrid retriever, question splitting, the second search and the stemmer. They need no models or
Ollama. The stemmer tests need the database with migration `0008` and are skipped without it:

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
| `--decompose` | Split questions that ask for several things, as the app always does. |
| `--follow-up` | Search a second time for a missing fact, as the app always does. |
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

### Results so far

One run per configuration, December 2026, `multilingual-e5-large`, answers by `qwen3.5:9b`, judged by
`gemma4:12b`. The run names are the ones in MLflow.

| Run | Dataset | Correctness | Faithfulness | Context precision | Hit |
|---|---|---|---|---|---|
| `run1-baseline-bg-92q`: no overlap, top 3 | bg | 0.61 | 0.88 | 0.60 | 0.72 |
| `baseline-bg-run2-overlap-title`: overlap and title headers, top 3 | bg | 0.88 | 0.88 | 0.84 | 1.00 |
| `baseline-bg-run3-rerank`: plus reranker, best 4 of 8 | bg | 0.96 | 0.95 | 0.94 | 1.00 |
| `baseline-bg-hybrid-rerank`: plus hybrid search (`--hybrid`) | bg | 0.93 | 0.89 | 0.96 | 1.00 |
| `baseline-bg-hybrid-rerank-split-followup`: plus stemming, splitting and second search | bg | 0.95 | 0.97 | 0.97 | 1.00 |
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
- Stemming, question splitting, the second search, the new prompt and the 8192-token context were tested together on
  `bg`, so their effects can't be told apart. Correctness is unchanged within the noise. Faithfulness rose by about
  8 points on the hybrid run, but only 2 on run 3. A second search ran for 3 of the 92 questions, 28 were split.
- That run is much slower: the median question took 17.3 s instead of 7.5 s. Two of its three new correctness failures
  (bg-029, bg-wiki-011) say that a part is missing and then quote it from the excerpts. The prompt and the check for a
  missing fact were changed after this run (see "Second search"); the full set has not been judged again since.
- Run 1 used the old chunks. Both eval accounts now hold chunks made with the current `CHUNK_SETTINGS`.

---

## License

[GNU GPLv3 or later](LICENSE)
