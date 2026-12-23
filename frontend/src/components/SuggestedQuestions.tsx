import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowUpRight, UploadCloud } from 'lucide-react';
import { api } from '../api/client';
import { useRag } from '../context/useRag';
import { useLanguage, useT, type Language } from '../i18n';
import type { SuggestionsResponse } from '../types';

/** Questions for a new chat, generated on the server from the user's documents */
export const SuggestedQuestions: React.FC = () => {
  const t = useT();
  const language = useLanguage();
  const { sendMessage, selectedDocumentIds } = useRag();
  const [loaded, setLoaded] = useState<{ language: Language; response: SuggestionsResponse } | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    api
      .getSuggestions(language, controller.signal)
      .then((response) => setLoaded({ language, response }))
      .catch((err) => {
        if (controller.signal.aborted) return;
        console.warn('Failed to load suggested questions:', err);
        setLoaded({ language, response: { status: 'unavailable', questions: [] } });
      });
    return () => controller.abort();
  }, [language]);

  // Not loaded yet, or loaded for the language that was just switched off
  if (loaded?.language !== language) {
    return (
      <>
        <div className="prompt-grid" aria-hidden="true">
          {[0, 1, 2].map((i) => (
            <div key={i} className="prompt-card prompt-skeleton pulse" />
          ))}
        </div>
        <p className="prompt-note" role="status">
          {t.chat.promptsLoading}
        </p>
      </>
    );
  }

  const { status, questions } = loaded.response;

  if (status === 'no_documents') {
    return (
      <div className="prompt-grid">
        <Link to="/documents" className="prompt-card">
          <span>{t.chat.uploadFirst}</span>
          <UploadCloud size={16} />
        </Link>
      </div>
    );
  }

  // With documents selected, a question about another document could not be answered
  const prompts =
    status === 'ready'
      ? questions
          .filter((q) => selectedDocumentIds.length === 0 || selectedDocumentIds.includes(q.document_id))
          .map((q) => q.question)
      : t.chat.generalPrompts;

  return (
    <div className="prompt-grid">
      {prompts.map((prompt) => (
        <button key={prompt} type="button" className="prompt-card" onClick={() => sendMessage(prompt)}>
          <span>{prompt}</span>
          <ArrowUpRight size={16} />
        </button>
      ))}
    </div>
  );
};
