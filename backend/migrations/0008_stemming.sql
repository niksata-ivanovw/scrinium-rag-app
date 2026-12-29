-- 0008: stemming for the keyword search, so "закон" also finds "закона" and "законите", and "rule" finds "rules".
--
-- Postgres has no Bulgarian stemmer, and adding a dictionary needs files on the database server, so the stemmer
-- is a SQL function. The same function stems the chunks (generated column) and the question (KEYWORD_SQL),
-- so the two sides can't drift apart. Tokens still come from the 'simple' configuration.

-- Light stemmer for Bulgarian nouns and adjectives: removes the definite article, the plural and the final vowel.
-- Algorithm: J. Savoy, "Searching strategies for the Bulgarian language" (2007), with the rules in the same
-- order as Apache Lucene's BulgarianStemmer (Apache License 2.0).
-- Known gap of the algorithm: some forms of words in -ия / -ие get different stems (партия / партията).
-- Expects one lowercase word.
CREATE FUNCTION stem_bg(word text) RETURNS text
LANGUAGE plpgsql IMMUTABLE STRICT PARALLEL SAFE AS $$
DECLARE
    w text := word;
BEGIN
    IF length(w) < 4 THEN RETURN w; END IF;
    IF length(w) > 5 AND w LIKE '%ища' THEN RETURN left(w, -3); END IF;

    -- definite article
    IF length(w) > 6 AND w LIKE '%ият' THEN w := left(w, -3);
    ELSIF length(w) > 5 AND w ~ '(ът|то|те|та|ия)$' THEN w := left(w, -2);
    ELSIF length(w) > 4 AND w LIKE '%ят' THEN w := left(w, -2);
    END IF;

    -- plural
    IF length(w) > 6 AND w ~ '(овци|ове)$' THEN w := left(w, -3);
    ELSIF length(w) > 6 AND w LIKE '%еве' THEN w := left(w, -3) || 'й';
    ELSIF length(w) > 5 AND w LIKE '%ища' THEN w := left(w, -3);
    ELSIF length(w) > 5 AND w LIKE '%та' THEN w := left(w, -2);
    ELSIF length(w) > 5 AND w LIKE '%ци' THEN w := left(w, -2) || 'к';
    ELSIF length(w) > 5 AND w LIKE '%зи' THEN w := left(w, -2) || 'г';
    ELSIF length(w) > 5 AND w LIKE '%е_и' THEN w := left(w, -3) || 'я' || substr(w, length(w) - 1, 1);
    ELSIF length(w) > 4 AND w LIKE '%си' THEN w := left(w, -2) || 'х';
    ELSIF length(w) > 4 AND w LIKE '%и' THEN w := left(w, -1);
    END IF;

    -- final vowel
    IF length(w) > 3 AND w LIKE '%я' THEN w := left(w, -1); END IF;
    IF length(w) > 3 AND w ~ '[аое]$' THEN w := left(w, -1); END IF;

    -- vowels that come and go: песен / песни, център / центрове
    IF length(w) > 4 AND w LIKE '%ен' THEN w := left(w, -2) || 'н'; END IF;
    IF length(w) > 5 AND w LIKE '%ъ_' THEN w := left(w, -2) || right(w, 1); END IF;
    RETURN w;
END
$$;

-- One token: Bulgarian stemmer for Cyrillic words, Postgres' English one for Latin words; numbers, e-mail
-- addresses, codes and so on stay as they are. ts_lexize returns {} for English stopwords: those stay too.
CREATE FUNCTION stem_word(word text) RETURNS text
LANGUAGE sql IMMUTABLE STRICT PARALLEL SAFE AS $$
    SELECT CASE
        WHEN word ~ '^[а-яѝ]+$' THEN stem_bg(word)
        WHEN word ~ '^[a-z]+$' THEN coalesce((ts_lexize('pg_catalog.english_stem', word))[1], word)
        ELSE word
    END
$$;

-- to_tsvector('simple', content) with every token stemmed. Positions are kept for ts_rank_cd;
-- the cast merges tokens that end up with the same stem.
CREATE FUNCTION stemmed_tsvector(content text) RETURNS tsvector
LANGUAGE sql IMMUTABLE STRICT PARALLEL SAFE AS $$
    SELECT coalesce(string_agg(
        '''' || replace(replace(stem_word(t.lexeme), '\', '\\'), '''', '''''') || ''':'
             || array_to_string(t.positions, ','), ' '), '')::tsvector
    FROM unnest(to_tsvector('pg_catalog.simple', content)) AS t
$$;

-- The words of a question, stemmed the same way and joined with OR. NULL (matches nothing) if there are none.
CREATE FUNCTION stemmed_tsquery(words text) RETURNS tsquery
LANGUAGE sql IMMUTABLE STRICT PARALLEL SAFE AS $$
    SELECT string_agg('''' || replace(replace(lexeme, '\', '\\'), '''', '''''') || '''', ' | ')::tsquery
    FROM unnest(stemmed_tsvector(words))
$$;

-- A generated column's expression can't be changed in Postgres 15, so the column is replaced.
-- This drops its index and fills the new column for all existing chunks; no re-ingest is needed.
ALTER TABLE document_chunks DROP COLUMN content_tsv;
ALTER TABLE document_chunks
    ADD COLUMN content_tsv tsvector GENERATED ALWAYS AS (stemmed_tsvector(content)) STORED;
CREATE INDEX document_chunks_content_tsv_idx ON document_chunks USING gin (content_tsv);
