import axios from 'axios';
import { clearToken, getToken } from './authToken';
import type { Language } from '../i18n';
import type {
  DocumentListResponse,
  DocumentDeleteResponse,
  UploadResponse,
  QueryRequest,
  QueryResponse,
  QueryStreamEvent,
  ChatHistoryResponse,
  ChatSession,
  ChatSessionListResponse,
  UserSettings,
  SettingsUpdate,
  ModelsResponse,
  PullEvent,
  AuthUser,
  TokenResponse,
  StatisticsResponse,
  SuggestionsResponse,
} from '../types';

const API_BASE_URL = import.meta.env.VITE_API_URL || '/api';

/** HTTP error from a fetch-based call, keeping the status code (axios errors carry it already) */
export class ApiError extends Error {
  readonly status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 180000, // 3 minutes timeout for LLM generation
  headers: {
    'Content-Type': 'application/json',
  },
});

/** Authorization header for the saved token (empty when logged out) */
const authHeader = (): Record<string, string> => {
  const token = getToken();
  return token ? { Authorization: `Bearer ${token}` } : {};
};

// Every axios request carries the token
apiClient.interceptors.request.use((config) => {
  const token = getToken();
  if (token) config.headers.set('Authorization', `Bearer ${token}`);
  return config;
});

// A 401 on a request that sent a token means it expired or the account is gone: log out.
// (The 401 of a wrong password on /auth/login is left to the login form.)
apiClient.interceptors.response.use(undefined, (error) => {
  if (axios.isAxiosError(error) && error.response?.status === 401 && error.config?.headers?.Authorization) {
    clearToken();
  }
  return Promise.reject(error);
});

/** POSTs `body` and calls onEvent for every NDJSON line of the response as it arrives (fetch, not axios, which can't stream) */
async function streamNdjson<T>(path: string, body: unknown, onEvent: (event: T) => void, signal?: AbortSignal): Promise<void> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...authHeader() },
    body: JSON.stringify(body),
    signal,
  });

  if (response.status === 401) clearToken();
  if (!response.ok || !response.body) {
    let detail = `HTTP ${response.status}`;
    try {
      const data = await response.json();
      if (typeof data?.detail === 'string') detail = data.detail;
    } catch {
      // body was not JSON
    }
    throw new ApiError(detail, response.status);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  const emit = (line: string) => {
    if (line.trim()) onEvent(JSON.parse(line) as T);
  };

  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split('\n');
    buffer = lines.pop() ?? ''; // keep the incomplete last line for the next chunk
    lines.forEach(emit);
  }
  emit(buffer + decoder.decode());
}

export const api = {
  /** Exchanges email + password for a JWT (OAuth2 password form: the email goes in `username`) */
  async login(email: string, password: string): Promise<TokenResponse> {
    const form = new URLSearchParams({ username: email, password });
    const response = await apiClient.post<TokenResponse>('/auth/login', form, {
      headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
    });
    return response.data;
  },

  async register(email: string, password: string): Promise<AuthUser> {
    const response = await apiClient.post<AuthUser>('/auth/register', { email, password });
    return response.data;
  },

  /** The logged-in user; fails with 401 if the saved token is no longer valid */
  async me(): Promise<AuthUser> {
    const response = await apiClient.get<AuthUser>('/auth/me');
    return response.data;
  },

  async getDocuments(): Promise<DocumentListResponse> {
    const response = await apiClient.get<DocumentListResponse>('/documents');
    return response.data;
  },

  /** onProgress gets the share of the file sent so far (0-1); indexing on the server starts after 1 */
  async uploadDocument(file: File, onProgress?: (fraction: number) => void): Promise<UploadResponse> {
    const formData = new FormData();
    formData.append('file', file);

    const response = await apiClient.post<UploadResponse>('/documents', formData, {
      // No limit: a scanned PDF takes up to a minute per page to read
      timeout: 0,
      headers: {
        'Content-Type': 'multipart/form-data',
      },
      onUploadProgress: (e) => {
        if (onProgress && e.total) onProgress(e.loaded / e.total);
      },
    });
    return response.data;
  },

  async deleteDocument(documentId: number): Promise<DocumentDeleteResponse> {
    const response = await apiClient.delete<DocumentDeleteResponse>(`/documents/${documentId}`);
    return response.data;
  },

  async query(request: QueryRequest): Promise<QueryResponse> {
    const response = await apiClient.post<QueryResponse>('/query', request);
    return response.data;
  },

  /**
   * Streams an answer from POST /query/stream (NDJSON) and calls onEvent for each line as it arrives.
   * Uses fetch because axios can't read a response body incrementally in the browser.
   */
  async queryStream(
    request: QueryRequest,
    onEvent: (event: QueryStreamEvent) => void,
    signal?: AbortSignal
  ): Promise<void> {
    await streamNdjson('/query/stream', request, onEvent, signal);
  },

  /** The user's chats, most recently used first */
  async getSessions(): Promise<ChatSession[]> {
    const response = await apiClient.get<ChatSessionListResponse>('/sessions');
    return response.data.sessions;
  },

  /** A new, empty chat (named after its first question unless a title is given) */
  async createSession(title?: string, documentIds?: number[]): Promise<ChatSession> {
    const response = await apiClient.post<ChatSession>('/sessions', {
      title: title || undefined,
      document_ids: documentIds && documentIds.length > 0 ? documentIds : undefined,
    });
    return response.data;
  },

  /** Sets the documents one chat searches in; null or an empty list = all documents */
  async setSessionScope(sessionId: number, documentIds: number[] | null): Promise<void> {
    await apiClient.put(`/sessions/${sessionId}/scope`, { document_ids: documentIds });
  },

  /** The messages of one chat, oldest first; 404 if it doesn't exist or isn't the user's */
  async getChatHistory(sessionId: number): Promise<ChatHistoryResponse> {
    const response = await apiClient.get<ChatHistoryResponse>(`/sessions/${sessionId}/messages`);
    return response.data;
  },

  async renameSession(sessionId: number, title: string): Promise<ChatSession> {
    const response = await apiClient.patch<ChatSession>(`/sessions/${sessionId}`, { title });
    return response.data;
  },

  /** Deletes a chat with its messages; the documents are not touched */
  async deleteSession(sessionId: number): Promise<void> {
    await apiClient.delete(`/sessions/${sessionId}`);
  },

  /** Deletes all of the user's chats; the documents stay */
  async deleteAllSessions(): Promise<void> {
    await apiClient.delete('/sessions');
  },

  /** Questions for a new chat, written from the user's documents; slow only when they have to be generated */
  async getSuggestions(language: Language, signal?: AbortSignal): Promise<SuggestionsResponse> {
    const response = await apiClient.get<SuggestionsResponse>('/suggestions', { params: { language }, signal });
    return response.data;
  },

  async getSettings(): Promise<UserSettings> {
    const response = await apiClient.get<UserSettings>('/settings');
    return response.data;
  },

  /** Changes only the given settings; 409 if the answer model is not installed */
  async updateSettings(changes: SettingsUpdate): Promise<UserSettings> {
    const response = await apiClient.patch<UserSettings>('/settings', changes);
    return response.data;
  },

  async getModels(): Promise<ModelsResponse> {
    const response = await apiClient.get<ModelsResponse>('/settings/models');
    return response.data;
  },

  /** Installs a model in Ollama; calls onEvent with the download progress until it ends */
  async pullModel(name: string, onEvent: (event: PullEvent) => void, signal?: AbortSignal): Promise<void> {
    await streamNdjson<PullEvent>('/settings/models/pull', { name }, onEvent, signal);
  },

  async changePassword(currentPassword: string, newPassword: string): Promise<void> {
    await apiClient.post('/auth/change-password', { current_password: currentPassword, new_password: newPassword });
  },

  /** Deletes the account with its documents, chats and settings */
  async deleteAccount(password: string): Promise<void> {
    await apiClient.post('/auth/delete-account', { password });
  },

  /** The user's usage from the database and the MLflow evaluation runs; days are counted in the browser's time zone */
  async getStatistics(): Promise<StatisticsResponse> {
    const tz = Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC';
    const response = await apiClient.get<StatisticsResponse>('/statistics', { params: { tz } });
    return response.data;
  },

  async checkHealth(): Promise<{ status: string; app: string }> {
    const response = await apiClient.get<{ status: string; app: string }>('/health');
    return response.data;
  },
};

export default api;
