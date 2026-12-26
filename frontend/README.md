# RAG Assistant — Frontend

The web interface for the [RAG backend](../backend/README.md): upload your documents and ask questions about
them. Built with **React 19**, **TypeScript** and **Vite**. The interface is in Bulgarian or English.

---

## Features

- **Home page:** visitors who aren't logged in see what the app does and how to get started.
- **Accounts:** register, log in, log out, change your password or delete your account. A new password needs at
  least 8 characters and at most 72 bytes (about 36 Cyrillic letters).
- **Documents:** upload one `.docx` or `.pdf` at a time (drag and drop or file picker), search your documents
  by name, and delete them after a confirmation.
- **Clear upload errors:** separate messages for duplicate names and for invalid or damaged files.
- **Chats:** as many as you like. Answers appear as they are generated and are shown as Markdown. Open, rename
  and delete chats from the sidebar and the History page.
- **Free scrolling:** the chat follows a new answer only while you are at the bottom. Scroll up to read, and use
  the button that appears to jump back.
- **Search scope:** each chat searches all your documents or only the ones you select.
- **Sources:** each answer can show the retrieved passages, with file name, section, chunk number and
  similarity score.
- **Stop and regenerate:** stop an answer while it is being generated, or ask for a new answer to the last
  question.
- **Statistics:** your usage, questions per day and the MLflow evaluation runs.
- **Settings:** passages per question, reranking, system prompt, answer model (with installation), theme,
  language and deleting all chats.
- **Language:** Bulgarian (default) or English, with the BG / EN switch on the public pages, in the top bar and
  in Settings. It changes the interface only: answers follow the language of the question.
- **Status:** the top bar shows whether the backend is reachable.

---

## Getting started

You need **Node.js** `^20.19.0` or `>=22.12.0` (the versions Vite requires) and npm.
The [backend](../backend/README.md#getting-started) should be running on `http://127.0.0.1:8000`.

From the `frontend/` folder:

```bash
npm install
```

```bash
npm run dev
```

Open the address Vite prints, usually <http://localhost:5173>.

### Connecting to the backend

By default the app sends requests to `/api`. The Vite server forwards them to `http://127.0.0.1:8000` and
removes the `/api` prefix (see `vite.config.ts`). The proxy sets no time limit, because reading a scanned
PDF can take many minutes. The API client waits up to 3 minutes for its other requests.

| Variable | Default | Purpose |
|---|---|---|
| `VITE_API_URL` | `/api` | Base address of the backend, used instead of the proxy. |

The value is read when Vite starts or builds the app. If you host the built files somewhere else, either set
`VITE_API_URL` when building or configure your web server to forward `/api` to the backend.

---

## Scripts

| Command | What it does |
|---|---|
| `npm run dev` | Starts the development server. |
| `npm run build` | Type-checks and builds the app into `dist/`. |
| `npm run preview` | Serves the built app locally. |
| `npm run lint` | Runs ESLint. |

---

## Project structure

```text
frontend/
├── public/                  # Favicons and web app manifest
├── src/
│   ├── main.tsx             # Entry point
│   ├── App.tsx              # Routes and the layout behind login
│   ├── index.css            # Styles
│   ├── theme.ts             # Light and dark theme
│   ├── api/
│   │   ├── client.ts        # Backend requests, including answer streaming
│   │   └── authToken.ts     # Saving and expiry of the login token
│   ├── context/
│   │   ├── AuthContext.tsx  # Login state
│   │   └── RagContext.tsx   # Documents, search scope and chats
│   ├── i18n/                # Interface text: bg.ts, en.ts and the language choice
│   ├── pages/               # Home, Login, Register, Chat, Documents, Statistics, History, Settings
│   ├── components/          # Sidebar, top bar, chat, upload, document and model components
│   └── types/               # Shared TypeScript types
├── index.html
└── vite.config.ts           # Development server and /api proxy
```

To change or add interface text, edit `src/i18n/bg.ts` and `src/i18n/en.ts`. The build fails if a key is
missing from the English file.

---

## How it works

- **Routes:** `/`, `/login` and `/register` are public. `/chat`, `/chat/:id`, `/documents`, `/statistics`,
  `/history` and `/settings` need a login. Any other address leads to the chat.
- **Login token:** kept in `localStorage`, so it survives reloads and is shared between tabs. An expired
  token, or a `401` response to a request that sent it, logs you out.
- **Browser preferences:** theme and language are kept in `localStorage`.
- **Streaming:** `fetch` reads the NDJSON stream from `POST /query/stream`, and new text is drawn at most once
  per frame. Stop closes the connection, and the backend then stops generating.
- **Several tabs:** the chat reloads when a tab gets focus again. While another tab is generating an answer,
  it checks for updates every 3 seconds.
- **Search scope:** an existing chat's selection is saved on the server.
