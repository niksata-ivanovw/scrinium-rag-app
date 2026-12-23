import React, { useRef, useEffect, useLayoutEffect, useState, useCallback } from 'react';
import { useRag } from '../context/useRag';
import { ChatMessageItem } from '../components/ChatMessageItem';
import { ChatInput } from '../components/ChatInput';
import { ScopeSelector } from '../components/ScopeSelector';
import { SuggestedQuestions } from '../components/SuggestedQuestions';
import { ConfirmModal } from '../components/ConfirmModal';
import { Trash2, FileSearch, RotateCcw, ArrowDown } from 'lucide-react';
import { useT } from '../i18n';
import { chatTitle } from '../i18n/chatTitle';

/** How close to the bottom (px) still counts as "at the bottom" */
const BOTTOM_SLACK = 48;

export const ChatPage: React.FC = () => {
  const t = useT();
  const {
    messages,
    isQuerying,
    lastQuestion,
    regenerateLastAnswer,
    sessions,
    activeSessionId,
    deleteSession,
  } = useRag();
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [isDeleting, setIsDeleting] = useState(false);
  const activeSession = sessions.find((s) => s.id === activeSessionId);

  const handleDelete = async () => {
    if (activeSessionId === null) return;
    setIsDeleting(true);
    await deleteSession(activeSessionId);
    setIsDeleting(false);
    setConfirmDelete(false);
  };
  const scrollRef = useRef<HTMLDivElement>(null);
  // Follow new text only while the reader is at the bottom. Scrolling up lets go; coming back resumes.
  const followRef = useRef(true);
  const lastTopRef = useRef(0);
  const [showJump, setShowJump] = useState(false);

  const scrollToBottom = useCallback(() => {
    const el = scrollRef.current;
    if (!el) return;
    followRef.current = true;
    setShowJump(false);
    el.scrollTop = el.scrollHeight;
    lastTopRef.current = el.scrollTop;
  }, []);

  const handleScroll = () => {
    const el = scrollRef.current;
    if (!el) return;
    const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight <= BOTTOM_SLACK;
    // Our own scrolling only ever goes down, so any upward move is the reader's
    if (el.scrollTop < lastTopRef.current - 1) followRef.current = false;
    else if (atBottom) followRef.current = true;
    lastTopRef.current = el.scrollTop;
    setShowJump(!atBottom);
  };

  // A wheel or touch upward lets go at once, before the next frame of tokens can pull the view down
  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      if (e.deltaY < 0) followRef.current = false;
    };
    el.addEventListener('wheel', onWheel, { passive: true });
    return () => el.removeEventListener('wheel', onWheel);
  }, []);

  // New question sent, or another chat opened: jump to the latest message
  const lastUserId = [...messages].reverse().find((m) => m.role === 'user')?.id;
  useLayoutEffect(() => {
    scrollToBottom();
  }, [lastUserId, activeSessionId, scrollToBottom]);

  // Text streaming in: keep up only if the reader is following
  useLayoutEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    if (followRef.current) {
      el.scrollTop = el.scrollHeight;
      lastTopRef.current = el.scrollTop;
    } else {
      setShowJump(el.scrollHeight - el.scrollTop - el.clientHeight > BOTTOM_SLACK);
    }
  }, [messages]);

  const lastIsAssistant = messages.length > 0 && messages[messages.length - 1].role === 'assistant';

  return (
    <section className="card chat-card">
      <div className="chat-head">
        <ScopeSelector />
        {messages.length > 0 && (
          <div className="chat-head-actions">
            {activeSessionId !== null && (
              <button type="button" className="btn btn-ghost btn-sm" onClick={() => setConfirmDelete(true)}>
                <Trash2 size={15} />
                <span>{t.chat.delete}</span>
              </button>
            )}
          </div>
        )}
      </div>

      <div className="chat-scroll-wrap">
        <div className="chat-scroll" ref={scrollRef} onScroll={handleScroll}>
          {messages.length === 0 ? (
            <div className="chat-welcome">
              <div className="welcome-mark">
                <FileSearch size={28} />
              </div>
              <h2 className="welcome-title">{t.chat.welcomeTitle}</h2>
              <p className="welcome-desc">
                {t.chat.welcomeText}
              </p>
              {/* only a new chat: an existing one is also empty for a moment, while its messages load */}
              {activeSessionId === null && <SuggestedQuestions />}
            </div>
          ) : (
            <div className="chat-thread">
              {messages.map((message) => (
                <ChatMessageItem key={message.id} message={message} />
              ))}
            </div>
          )}
        </div>
        {showJump && messages.length > 0 && (
          <button type="button" className="jump-latest" onClick={scrollToBottom}>
            <ArrowDown size={15} />
            <span>{isQuerying ? t.chat.toAnswer : t.chat.toLatest}</span>
          </button>
        )}
      </div>

      <div className="chat-foot">
        {lastIsAssistant && !isQuerying && lastQuestion !== null && (
          <button
            type="button"
            className="btn btn-outline btn-sm regenerate-btn"
            onClick={regenerateLastAnswer}
            title={t.chat.newAnswerTo(lastQuestion)}
          >
            <RotateCcw size={15} />
            <span>{t.chat.regenerate}</span>
          </button>
        )}
        <ChatInput />
      </div>

      <ConfirmModal
        isOpen={confirmDelete}
        title={t.chat.deleteTitle}
        filename={activeSession ? chatTitle(activeSession.title, t) : ''}
        message={t.chat.deleteMessage}
        callout={t.chat.deleteCallout}
        confirmLabel={t.chat.delete}
        isDeleting={isDeleting}
        onConfirm={handleDelete}
        onCancel={() => setConfirmDelete(false)}
      />
    </section>
  );
};
