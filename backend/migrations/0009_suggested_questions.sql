-- 0009: the suggested questions of a new chat, generated from the user's documents.
--
-- A cache with one row per user and interface language. documents_key identifies the set of indexed documents the
-- questions were written from: when it no longer matches (upload or delete), they are generated again.
-- (0008 is used by the stemming migration on another branch; migrations don't depend on the numbers being gapless.)

CREATE TABLE suggested_questions (
    user_id       BIGINT NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    language      TEXT NOT NULL CHECK (language IN ('bg', 'en')),
    documents_key TEXT NOT NULL,
    -- [{"question": "...", "document_id": 1}, ...]
    questions     JSONB NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, language)
);
