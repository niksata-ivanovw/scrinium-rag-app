import axios from 'axios';
import React, { useState, useEffect, useCallback, useMemo, useRef } from 'react';
import { useMatch, useNavigate } from 'react-router-dom';
import type { DocumentItem, ChatMessage, ChatSession, InvalidFileDetail, ServerChatMessage } from '../types';
import { api, ApiError } from '../api/client';
import { RagContext, type UploadResult } from './ragContextInstance';
import { getLanguage, tr } from '../i18n';

/** abort() reason that means "the user pressed Stop" (clearing the chat aborts without it) */
const STOP_REASON = 'user-stopped';
// Left over from older versions: the file-name based selection, the per-browser chat session id,
// the chat itself and the one document selection shared by all chats (each chat now has its own scope, on the server)
const LEGACY_KEYS = ['rag_selected_doc', 'rag_session_id', 'rag_chat_messages', 'rag_selected_doc_ids'];

const removeLegacyKeys = (): number[] => {
  try {
    LEGACY_KEYS.forEach((key) => localStorage.removeItem(key));
  } catch {
    // storage not available: nothing to clean up
  }
  return [];
};

const mimeLabel = (mime: string): string => {
  const labels: Record<string, string> = {
    'application/pdf': 'PDF',
    'application/vnd.openxmlformats-officedocument.wordprocessingml.document': 'DOCX',
    'application/zip': tr().upload.zip,
    'application/msword': tr().upload.oldWord,
  };
  return labels[mime] ?? mime;
};

/** Text in the interface language for a 415 response from the upload endpoint */
const invalidFileMessage = (fileName: string, detail?: InvalidFileDetail | string): string => {
  if (!detail || typeof detail === 'string') {
    return tr().upload.invalid(fileName);
  }
  switch (detail.code) {
    case 'unsupported_extension':
      return tr().upload.unsupported(fileName);
    case 'empty_file':
      return tr().upload.emptyFile(fileName);
    case 'content_mismatch': {
      const actual = detail.detected_mime
        ? tr().upload.actualType(mimeLabel(detail.detected_mime))
        : tr().upload.unknownType;
      return tr().upload.mismatch(fileName, actual);
    }
    case 'corrupted_file':
      return tr().upload.corrupted(fileName);
    default:
      return tr().upload.invalid(fileName); // detail.message is English only
  }
};

// While another tab is generating an answer in the open chat, check for it this often
const OTHER_TAB_POLL_MS = 3000;

const formatTimestamp = (iso: string): string => {
  const date = new Date(iso);
  const time = date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  return date.toDateString() === new Date().toDateString() ? time : `${date.toLocaleDateString()} ${time}`;
};

const fromServer = (m: ServerChatMessage): ChatMessage => ({
  id: `msg-${m.id}`,
  role: m.role,
  content: m.status === 'error' && m.error ? (m.content ? `${m.content}\n\n${m.error}` : m.error) : m.content,
  timestamp: formatTimestamp(m.created_at),
  targetFiles: m.target_files,
  sources: m.sources,
  error: m.status === 'error',
  stopped: m.status === 'stopped',
  // being answered somewhere else; this tab shows it as in progress until it finishes
  streaming: m.status === 'generating',
});

const nowTime = () => new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

export const RagProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [loadingDocuments, setLoadingDocuments] = useState<boolean>(false);
  // Documents a new chat (not created yet) will search in; an existing chat keeps its scope on the server
  const [draftScope, setDraftScope] = useState<number[]>(removeLegacyKeys);

  const navigate = useNavigate();
  // useNavigate changes identity when the page changes; effects below must not re-run because of that
  const navigateRef = useRef(navigate);
  useEffect(() => {
    navigateRef.current = navigate;
  });

  // The user's chats (most recently used first). All of them search the same documents.
  const [sessions, setSessions] = useState<ChatSession[]>([]);

  // The open chat comes from the URL: /chat/:id. /chat alone is a new chat that doesn't exist on the server
  // until its first question is sent. On the other pages (documents, ...) the open chat stays as it was.
  const chatMatch = useMatch('/chat/:sessionId');
  const newChatMatch = useMatch('/chat');
  const idInUrl = chatMatch ? Number(chatMatch.params.sessionId) : NaN;
  // a malformed id (/chat/abc) is treated as a new chat
  const routeSessionId: number | null | undefined = chatMatch
    ? Number.isInteger(idInUrl) ? idInUrl : null
    : newChatMatch ? null : undefined;
  const [activeSessionId, setActiveSessionId] = useState<number | null>(routeSessionId ?? null);
  if (routeSessionId !== undefined && routeSessionId !== activeSessionId) {
    setActiveSessionId(routeSessionId);
  }
  const onChatPage = Boolean(chatMatch || newChatMatch);
  const onChatPageRef = useRef(onChatPage);
  useEffect(() => {
    onChatPageRef.current = onChatPage;
  });

  // The open chat's messages, loaded from the server (the same in every browser)
  const [messages, setMessages] = useState<ChatMessage[]>([]);

  const abortRef = useRef<AbortController | null>(null);
  // Read by async code, which would otherwise see a stale chat
  const activeSessionRef = useRef<number | null>(activeSessionId);
  // A chat created by sendMessage: its messages are already on screen, so opening it must not reload them
  const createdSessionRef = useRef<number | null | undefined>(undefined);

  const [isQuerying, setIsQuerying] = useState<boolean>(false);

  // Logging out (or switching accounts) unmounts the provider: stop an answer still streaming
  useEffect(() => () => abortRef.current?.abort(), []);
  const [backendOnline, setBackendOnline] = useState<boolean>(true);

  // The open chat's scope, without documents that no longer exist (empty = all documents)
  const selectedDocumentIds = useMemo(() => {
    const scope = activeSessionId === null ? draftScope : (sessions.find((s) => s.id === activeSessionId)?.document_ids ?? []);
    const existing = new Set(documents.map((d) => d.id));
    return scope.filter((id) => existing.has(id));
  }, [activeSessionId, draftScope, sessions, documents]);

  // Keep the order of the document list, not the order of clicking
  const selectedDocuments = useMemo(() => {
    const ids = new Set(selectedDocumentIds);
    return documents.filter((d) => ids.has(d.id));
  }, [documents, selectedDocumentIds]);

  // Read by event listeners, which would otherwise see a stale value
  const isQueryingRef = useRef(false);
  useEffect(() => {
    isQueryingRef.current = isQuerying;
  }, [isQuerying]);

  const refreshSessions = useCallback(async () => {
    try {
      setSessions(await api.getSessions());
    } catch (err) {
      console.warn('Failed to load chats:', err);
    }
  }, []);

  /** Closes the open chat (it was deleted): shows a new chat, without pulling the user off other pages */
  const leaveChat = useCallback(() => {
    if (onChatPageRef.current) navigateRef.current('/chat', { replace: true });
    else setActiveSessionId(null);
  }, []);

  /**
   * Replaces the open chat with the server's copy, unless this tab is streaming an answer right now
   * (`force`: when switching chats, whatever was streaming is being aborted anyway).
   */
  const loadHistory = useCallback(
    async (sessionId: number, force = false) => {
      if (!force && isQueryingRef.current) return;
      try {
        const { messages: stored } = await api.getChatHistory(sessionId);
        if (activeSessionRef.current !== sessionId) return; // the user moved on to another chat
        if (force || !isQueryingRef.current) setMessages(stored.map(fromServer));
      } catch (err) {
        if (activeSessionRef.current !== sessionId) return;
        if (axios.isAxiosError(err) && err.response?.status === 404) {
          // deleted (maybe in another tab) or not this account's: go to a new chat
          leaveChat();
          refreshSessions();
        } else {
          console.warn('Failed to load chat history:', err);
        }
      }
    },
    [leaveChat, refreshSessions]
  );

  // Opening another chat (or a new one): stop what is streaming into the old one and show the new one
  useEffect(() => {
    activeSessionRef.current = activeSessionId;
    if (createdSessionRef.current === activeSessionId) {
      createdSessionRef.current = undefined;
      return;
    }
    abortRef.current?.abort();
    // deferred so the state update doesn't happen synchronously inside the effect
    const initial = setTimeout(() => {
      if (activeSessionId === null) setMessages([]);
      else loadHistory(activeSessionId, true);
    }, 0);
    return () => clearTimeout(initial);
  }, [activeSessionId, loadHistory]);

  // Come back to a tab: another browser or tab may have asked something or changed the chats meanwhile
  useEffect(() => {
    const refresh = () => {
      refreshSessions();
      if (activeSessionId !== null) loadHistory(activeSessionId);
    };
    const onVisible = () => {
      if (document.visibilityState === 'visible') refresh();
    };
    const initial = setTimeout(refreshSessions, 0);
    window.addEventListener('focus', refresh);
    document.addEventListener('visibilitychange', onVisible);
    return () => {
      clearTimeout(initial);
      window.removeEventListener('focus', refresh);
      document.removeEventListener('visibilitychange', onVisible);
    };
  }, [activeSessionId, loadHistory, refreshSessions]);

  // An answer being generated in another tab: check back until it is done
  const answerInProgressElsewhere = !isQuerying && messages.some((m) => m.streaming);
  useEffect(() => {
    if (!answerInProgressElsewhere || activeSessionId === null) return;
    const timer = setInterval(() => loadHistory(activeSessionId), OTHER_TAB_POLL_MS);
    return () => clearInterval(timer);
  }, [answerInProgressElsewhere, activeSessionId, loadHistory]);

  // Fetch document list
  const fetchDocuments = useCallback(async () => {
    setLoadingDocuments(true);
    try {
      const response = await api.getDocuments();
      const docs = response.documents || [];
      setDocuments(docs);
      setBackendOnline(true);
    } catch (err) {
      console.error('Failed to fetch documents:', err);
      setBackendOnline(false);
    } finally {
      setLoadingDocuments(false);
    }
  }, []);

  // Initial load without calling setState directly in render phase
  useEffect(() => {
    let active = true;
    const initialLoad = async () => {
      try {
        const response = await api.getDocuments();
        if (active) {
          const docs = response.documents || [];
          setDocuments(docs);
          setBackendOnline(true);
        }
      } catch (err) {
        if (active) {
          console.error('Initial fetch failed:', err);
          setBackendOnline(false);
        }
      }
    };
    initialLoad();

    const interval = setInterval(async () => {
      try {
        await api.checkHealth();
        if (active) setBackendOnline(true);
      } catch {
        if (active) setBackendOnline(false);
      }
    }, 15000);

    return () => {
      active = false;
      clearInterval(interval);
    };
  }, []);

  /** Sets the documents the open chat searches in: saved on the server for an existing chat */
  const setScope = (ids: number[]) => {
    if (activeSessionId === null) {
      setDraftScope(ids);
      return;
    }
    const sessionId = activeSessionId;
    const scope = ids.length > 0 ? ids : null;
    setSessions((prev) => prev.map((s) => (s.id === sessionId ? { ...s, document_ids: scope } : s)));
    api.setSessionScope(sessionId, scope).catch((err) => {
      console.warn('Failed to save the chat scope:', err);
      refreshSessions(); // show what the server has
    });
  };

  const toggleSelectDocument = (doc: DocumentItem) => {
    setScope(selectedDocumentIds.includes(doc.id) ? selectedDocumentIds.filter((id) => id !== doc.id) : [...selectedDocumentIds, doc.id]);
  };

  const clearDocumentSelection = () => setScope([]);

  const uploadDocument = async (file: File, onProgress?: (fraction: number) => void): Promise<UploadResult> => {
    try {
      const result = await api.uploadDocument(file, onProgress);
      await fetchDocuments();
      return {
        success: true,
        chunks: result.chunks_indexed,
        message: tr().upload.success(file.name, result.chunks_indexed),
      };
    } catch (err: unknown) {
      let errorMsg = tr().upload.error;
      if (err && typeof err === 'object' && 'response' in err) {
        const axErr = err as { response?: { status?: number; data?: { detail?: string | InvalidFileDetail } } };
        if (axErr.response?.status === 415) {
          return { success: false, message: invalidFileMessage(file.name, axErr.response.data?.detail) };
        }
        if (axErr.response?.status === 409) {
          return {
            success: false,
            duplicate: true,
            message: tr().upload.duplicate(file.name),
          };
        }
        const detail = axErr.response?.data?.detail;
        if (typeof detail === 'string' && detail) errorMsg = detail;
      }
      console.error('Upload error:', err);
      return { success: false, message: errorMsg };
    }
  };

  const deleteDocument = async (documentId: number): Promise<{ success: boolean; message: string }> => {
    try {
      await api.deleteDocument(documentId);
      await fetchDocuments();
      return {
        success: true,
        message: tr().documents.deleted,
      };
    } catch (err: unknown) {
      console.error('Delete error:', err);
      let errorMsg = tr().documents.deleteError;
      if (err && typeof err === 'object' && 'response' in err) {
        const axErr = err as { response?: { data?: { detail?: string } } };
        errorMsg = axErr.response?.data?.detail || errorMsg;
      }
      return { success: false, message: errorMsg };
    }
  };

  /** Index of the last question in the chat, or -1 */
  const lastUserIndex = (list: ChatMessage[]): number => {
    for (let i = list.length - 1; i >= 0; i--) if (list[i].role === 'user') return i;
    return -1;
  };

  /** The last question sent, derived from the (persisted) chat so it survives reloads */
  const lastQuestion = useMemo(() => {
    const i = lastUserIndex(messages);
    return i >= 0 ? messages[i].content : null;
  }, [messages]);

  /**
   * Streams an answer into the assistant message `assistantId` (already in `messages`).
   * With `regenerate`, the backend first drops the previous answer to this question from its history.
   */
  const streamAnswer = async (
    sessionId: number,
    question: string,
    assistantId: string,
    documentIds: number[],
    regenerate: boolean
  ) => {
    const updateAssistant = (update: (m: ChatMessage) => ChatMessage) =>
      setMessages((prev) => prev.map((m) => (m.id === assistantId ? update(m) : m)));

    // Tokens arrive far faster than the screen refreshes: collect them and apply them
    // at most once per frame, so the chat re-renders ~60 times a second, not once per token.
    let pendingText = '';
    let frame = 0;
    const flushTokens = () => {
      if (frame) cancelAnimationFrame(frame);
      frame = 0;
      if (!pendingText) return;
      const chunk = pendingText;
      pendingText = '';
      updateAssistant((m) => ({ ...m, content: m.content + chunk }));
    };

    setIsQuerying(true);
    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await api.queryStream(
        {
          session_id: sessionId,
          question,
          document_ids: documentIds.length > 0 ? documentIds : undefined,
          regenerate: regenerate || undefined,
          language: getLanguage(),
        },
        (event) => {
          switch (event.type) {
            case 'sources':
              updateAssistant((m) => ({ ...m, sources: event.sources }));
              break;
            case 'token':
              pendingText += event.content;
              if (!frame) frame = requestAnimationFrame(flushTokens);
              break;
            case 'error':
              throw new Error(event.detail);
          }
        },
        controller.signal
      );
      flushTokens();
      updateAssistant((m) => ({ ...m, streaming: false }));
    } catch (err: unknown) {
      flushTokens(); // keep whatever already arrived
      if (controller.signal.aborted) {
        // Stop: keep the partial answer. Clear chat: the message is gone anyway.
        if (controller.signal.reason === STOP_REASON) {
          updateAssistant((m) => ({ ...m, streaming: false, stopped: true }));
        }
        return;
      }
      console.error('Query error:', err);
      const errorMsg =
        err instanceof ApiError && err.status === 409
          ? tr().chatErrors.busy
          : err instanceof Error && err.message
            ? err.message
            : tr().chatErrors.query;
      updateAssistant((m) => ({
        ...m,
        // keep whatever was already streamed, then show the error
        content: m.content ? `${m.content}

${errorMsg}` : errorMsg,
        error: true,
        streaming: false,
      }));
    } finally {
      if (abortRef.current === controller) abortRef.current = null;
      setIsQuerying(false);
      refreshSessions(); // new title and position in the list
    }
  };

  /** Empty assistant message that fills up token by token */
  const newAssistantPlaceholder = (targetFiles: string[]): ChatMessage => ({
    id: `assistant-${Date.now()}`,
    role: 'assistant',
    content: '',
    timestamp: nowTime(),
    targetFiles,
    streaming: true,
  });

  const sendMessage = async (question: string) => {
    if (!question.trim() || isQuerying) return;

    const documentIds = selectedDocuments.map((d) => d.id);
    const targetFiles = selectedDocuments.map((d) => d.filename);
    const userMessage: ChatMessage = {
      id: `user-${Date.now()}`,
      role: 'user',
      content: question.trim(),
      timestamp: nowTime(),
      targetFiles,
    };
    const assistantMessage = newAssistantPlaceholder(targetFiles);

    setMessages((prev) => [...prev, userMessage, assistantMessage]);

    let sessionId = activeSessionId;
    if (sessionId === null) {
      // A new chat only exists on the server once its first question is sent
      setIsQuerying(true);
      try {
        sessionId = (await api.createSession(undefined, documentIds)).id;
        setDraftScope([]); // the next new chat starts with all documents
      } catch (err) {
        console.error('Could not create a chat:', err);
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantMessage.id
              ? { ...m, content: tr().chatErrors.create, error: true, streaming: false }
              : m
          )
        );
        setIsQuerying(false);
        return;
      }
      createdSessionRef.current = sessionId;
      navigate(`/chat/${sessionId}`, { replace: true });
    }
    await streamAnswer(sessionId, userMessage.content, assistantMessage.id, documentIds, false);
  };

  /** Asks the last question again and replaces its answer with a new one (uses the current document scope). */
  const regenerateLastAnswer = async () => {
    if (isQuerying || lastQuestion === null || activeSessionId === null) return;

    const documentIds = selectedDocuments.map((d) => d.id);
    const targetFiles = selectedDocuments.map((d) => d.filename);
    const assistantMessage = newAssistantPlaceholder(targetFiles);

    setMessages((prev) => {
      const i = lastUserIndex(prev);
      if (i < 0) return prev;
      // keep the question (with the scope it is now asked in), drop the old answer after it
      return [...prev.slice(0, i), { ...prev[i], targetFiles }, assistantMessage];
    });
    await streamAnswer(activeSessionId, lastQuestion, assistantMessage.id, documentIds, true);
  };

  // Aborting the fetch closes the connection; the backend notices and stops the LLM too
  const stopGeneration = () => abortRef.current?.abort(STOP_REASON);

  /** Opens an empty chat. Nothing is created on the server until a question is sent. */
  const startNewChat = () => {
    navigate('/chat');
  };

  const renameSession = async (sessionId: number, title: string): Promise<boolean> => {
    try {
      const updated = await api.renameSession(sessionId, title);
      setSessions((prev) => prev.map((s) => (s.id === sessionId ? { ...s, title: updated.title } : s)));
      return true;
    } catch (err) {
      console.warn('Failed to rename chat:', err);
      return false;
    }
  };

  const deleteAllChats = async (): Promise<boolean> => {
    abortRef.current?.abort();
    try {
      await api.deleteAllSessions();
    } catch (err) {
      console.warn('Failed to delete the chats:', err);
      return false;
    }
    setSessions([]);
    leaveChat();
    return true;
  };

  const deleteSession = async (sessionId: number): Promise<boolean> => {
    if (sessionId === activeSessionId) abortRef.current?.abort();
    try {
      await api.deleteSession(sessionId);
    } catch (err) {
      // already gone (another tab) counts as deleted
      if (!(axios.isAxiosError(err) && err.response?.status === 404)) {
        console.warn('Failed to delete chat:', err);
        return false;
      }
    }
    setSessions((prev) => prev.filter((s) => s.id !== sessionId));
    if (sessionId === activeSessionId) leaveChat();
    return true;
  };

  return (
    <RagContext.Provider
      value={{
        documents,
        loadingDocuments,
        selectedDocumentIds,
        selectedDocuments,
        toggleSelectDocument,
        clearDocumentSelection,
        fetchDocuments,
        uploadDocument,
        deleteDocument,
        sessions,
        activeSessionId,
        startNewChat,
        renameSession,
        deleteAllChats,
        deleteSession,
        messages,
        isQuerying,
        sendMessage,
        lastQuestion,
        regenerateLastAnswer,
        stopGeneration,
        backendOnline,
      }}
    >
      {children}
    </RagContext.Provider>
  );
};
