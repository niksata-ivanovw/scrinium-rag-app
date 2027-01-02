import type { Language } from '../i18n';

export interface DocumentItem {
  /** Row id in the backend's `documents` table */
  id: number;
  filename: string;
  upload_date: string | null;
  chunks_count: number;
  size: number;
  status: 'indexed' | 'uploaded_only' | 'indexed_no_file' | string;
}

export interface DocumentListResponse {
  documents: DocumentItem[];
  total: number;
}

export interface DocumentDeleteResponse {
  document_id: number;
  filename: string;
  deleted_from_minio: boolean;
  deleted_chunks_count: number;
  message: string;
}

export interface UploadResponse {
  document_id: number;
  filename: string;
  minio_bucket: string;
  chunks_indexed: number;
  status: string;
  message: string;
}

/** `detail` of a 415 Unsupported Media Type response from the upload endpoints */
export interface InvalidFileDetail {
  code: 'unsupported_extension' | 'empty_file' | 'content_mismatch' | 'corrupted_file' | string;
  message: string;
  detected_mime?: string | null;
}

export interface ChunkSource {
  content: string;
  similarity_score: number;
  file_name?: string | null;
  page?: number | null;
  chunk_index?: number | null;
  section?: string | null;
  metadata?: Record<string, unknown>;
}

export interface QueryRequest {
  /** The chat the question belongs to (from POST /sessions or GET /sessions) */
  session_id: number;
  question: string;
  /** Omitted: the user's own setting (Settings page) */
  top_k?: number;
  /** Ids from GET /documents to search in; omitted or empty = all documents */
  document_ids?: number[];
  /** Re-answer the last question: the backend drops the previous answer from the chat history first */
  regenerate?: boolean;
  /** Language of the fixed reply to questions that are not about the documents; omitted = guessed from the question */
  language?: Language;
}

/** One NDJSON line from POST /query/stream */
export type QueryStreamEvent =
  | { type: 'sources'; sources: ChunkSource[] }
  | { type: 'token'; content: string }
  | { type: 'done' }
  | { type: 'error'; detail: string };

export interface QueryResponse {
  question: string;
  answer: string;
  sources: ChunkSource[];
}

/** One message of a chat, from GET /sessions/{id}/messages */
export interface ServerChatMessage {
  id: number;
  role: 'user' | 'assistant';
  content: string;
  created_at: string;
  document_ids: number[] | null;
  target_files: string[];
  sources: ChunkSource[];
  /** generating = still being answered (possibly in another tab) */
  status: 'generating' | 'complete' | 'stopped' | 'error';
  error: string | null;
}

export interface ChatHistoryResponse {
  messages: ServerChatMessage[];
}

/** One chat of the account, from GET /sessions */
export interface ChatSession {
  id: number;
  title: string;
  created_at: string;
  updated_at: string;
  /** Documents this chat searches in; null = all of the user's documents */
  document_ids: number[] | null;
  message_count: number;
}

export interface ChatSessionListResponse {
  sessions: ChatSession[];
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  sources?: ChunkSource[];
  timestamp: string;
  /** File names the question was scoped to; empty/missing = all documents */
  targetFiles?: string[];
  error?: boolean;
  /** True while tokens are still arriving */
  streaming?: boolean;
  /** The user stopped the generation; content is whatever had arrived by then */
  stopped?: boolean;
}

/** An account, from POST /auth/register and GET /auth/me */
export interface AuthUser {
  id: number;
  email: string;
  created_at: string;
}

/** POST /auth/login */
export interface TokenResponse {
  access_token: string;
  token_type: string;
  /** seconds until the token expires */
  expires_in: number;
}

/** GET /settings */
export interface UserSettings {
  top_k: number;
  rerank_enabled: boolean;
  /** false when the server runs without the reranker, so the switch has no effect */
  rerank_available: boolean;
  /** vector search and keyword search, fused, before the reranker */
  hybrid_enabled: boolean;
  /** split a question that asks for several things and search each part */
  decompose_enabled: boolean;
  /** search a second time for a fact the first search didn't find */
  follow_up_enabled: boolean;
  /** The prompt in use: the user's own, or the default one */
  system_prompt: string;
  default_system_prompt: string;
  /** The model in use: the user's choice, or the server default */
  answer_model: string;
  default_answer_model: string;
}

/** PATCH /settings: only the fields that change */
export type SettingsUpdate = Partial<Pick<UserSettings, 'top_k' | 'hybrid_enabled' | 'decompose_enabled' | 'follow_up_enabled' | 'rerank_enabled' | 'system_prompt' | 'answer_model'>>;

export interface ModelItem {
  name: string;
  installed: boolean;
  size_bytes: number | null;
}

/** GET /settings/models */
export interface ModelsResponse {
  ollama_online: boolean;
  default_model: string;
  models: ModelItem[];
}

/** One NDJSON line from POST /settings/models/pull (Ollama's progress) */
export interface PullEvent {
  status?: string;
  total?: number;
  completed?: number;
  error?: string;
}

/** GET /statistics: the user's own records from the database */
export interface UsageStats {
  documents: number;
  indexed_documents: number;
  chunks: number;
  storage_bytes: number;
  chats: number;
  questions: number;
  /** assistant answers by status: complete | stopped | error | generating */
  answers_by_status: Record<string, number>;
  avg_answer_seconds: number | null;
  last_question_at: string | null;
  questions_per_day: { day: string; count: number }[];
}

/** One MLflow evaluation run (evaluation/run_baseline.py) */
export interface EvalRun {
  run_id: string;
  name: string;
  status: string;
  /** false when answers or scores are missing: don't trust its means */
  complete: boolean;
  start_time: string;
  duration_seconds: number | null;
  metrics: Record<string, number>;
  params: Record<string, string>;
  url: string;
}

export interface EvalStats {
  available: boolean;
  tracking_uri: string;
  experiment: string;
  ui_url: string;
  /** Why runs are missing; the page words it in the interface language */
  error_code: 'no_database' | 'no_runs' | 'unavailable' | null;
  /** Technical detail for 'unavailable' */
  error: string | null;
  experiment_id: string | null;
  /** newest first */
  runs: EvalRun[];
}

export interface StatisticsResponse {
  usage: UsageStats;
  evaluation: EvalStats;
}

/** GET /suggestions: questions for a new chat, written from the user's documents */
export interface SuggestionsResponse {
  status: 'ready' | 'no_documents' | 'unavailable';
  questions: { question: string; document_id: number }[];
}
