import React, { useEffect, useRef, useState } from 'react';
import { ChevronDown, ChevronUp, FileText, Bookmark, Percent } from 'lucide-react';
import type { ChunkSource } from '../types';
import { useT } from '../i18n';

interface SourceCollapsibleProps {
  sources: ChunkSource[];
  /** A source the answer cites ([1] is the first), to open and scroll to; changes each time a citation is clicked */
  focus?: { number: number; at: number } | null;
}

export const SourceCollapsible: React.FC<SourceCollapsibleProps> = ({ sources, focus }) => {
  const [isOpen, setIsOpen] = useState(false);
  const cards = useRef<(HTMLDivElement | null)[]>([]);
  const t = useT();

  // A new citation click opens the list (adjusting state while rendering, as React recommends for prop changes)
  const [seenFocus, setSeenFocus] = useState(focus);
  if (focus !== seenFocus) {
    setSeenFocus(focus);
    if (focus) setIsOpen(true);
  }

  useEffect(() => {
    if (!focus) return;
    // After the cards are rendered
    requestAnimationFrame(() => cards.current[focus.number - 1]?.scrollIntoView({ behavior: 'smooth', block: 'center' }));
  }, [focus]);

  if (!sources || sources.length === 0) return null;

  return (
    <div className="source-collapsible">
      <button
        type="button"
        className="source-toggle-btn"
        onClick={() => setIsOpen(!isOpen)}
        aria-expanded={isOpen}
      >
        <div className="source-toggle-left">
          <Bookmark size={15} className="source-icon" />
          <span className="source-toggle-text">
            {t.sources.used(sources.length)}
          </span>
          {/* Quick preview of filenames when collapsed */}
          {!isOpen && (
            <span className="source-files-summary">
              {Array.from(new Set(sources.map((s) => s.file_name || t.sources.document))).join(', ')}
            </span>
          )}
        </div>
        <div className="source-toggle-right">
          {isOpen ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
        </div>
      </button>

      {isOpen && (
        <div className="source-content-expanded">
          {sources.map((source, idx) => {
            const fileName = source.file_name || (source.metadata?.file_name as string) || t.sources.unknownFile;
            const page = source.page ?? (source.metadata?.page as number | undefined);
            const section = source.section || (source.metadata?.section as string | undefined);
            const chunkIdx = source.chunk_index ?? (source.metadata?.chunk_index as number | undefined);
            // Only on questions that were split: the sub-questions this excerpt was found for
            const subQuestions = (source.metadata?.sub_questions as string[] | undefined) ?? [];
            // Only on excerpts that the second search added: the query the model wrote for the missing fact
            const followUpQuery = source.metadata?.follow_up_query as string | undefined;
            // Only on chunks added because they come right before or after a found one: that chunk's number
            const neighbourOf = source.metadata?.neighbour_of as number | undefined;
            const scorePct = (source.similarity_score * 100).toFixed(1);
            const focused = focus?.number === idx + 1;

            return (
              <div
                key={idx}
                ref={(el) => { cards.current[idx] = el; }}
                className={`source-card ${focused ? 'source-card-focused' : ''}`}
              >
                <div className="source-card-header">
                  <div className="source-doc-info">
                    <span className="source-number">{idx + 1}</span>
                    <FileText size={14} className="source-doc-icon" />
                    <span className="source-doc-name" title={fileName}>
                      {fileName}
                    </span>
                    {page !== undefined && page !== null && (
                      <span className="source-tag page-tag">{t.sources.page} {page}</span>
                    )}
                    {chunkIdx !== undefined && chunkIdx !== null && (
                      <span className="source-tag chunk-tag">{t.sources.chunk} #{chunkIdx}</span>
                    )}
                  </div>

                  {neighbourOf === undefined && (
                    <div className="source-score-badge" title={t.sources.scoreTitle}>
                      <Percent size={11} />
                      <span>{scorePct}% {t.sources.similarity}</span>
                    </div>
                  )}
                </div>

                {section && (
                  <div className="source-section-info">
                    <span className="section-label">{t.sources.section}</span>
                    <span className="section-name" title={section}>
                      {section}
                    </span>
                  </div>
                )}

                {subQuestions.length > 0 && (
                  <div className="source-section-info">
                    <span className="section-label">{t.sources.foundFor}</span>
                    <span>{subQuestions.join(' · ')}</span>
                  </div>
                )}

                {neighbourOf !== undefined && (
                  <div className="source-section-info">
                    <span className="section-label">{t.sources.neighbourOf(neighbourOf)}</span>
                  </div>
                )}

                {followUpQuery && (
                  <div className="source-section-info">
                    <span className="section-label">{t.sources.secondSearch}</span>
                    <span>{followUpQuery}</span>
                  </div>
                )}

                <div className="source-excerpt">
                  <p>{source.content}</p>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
