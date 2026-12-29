-- 0010: a per-user switch for splitting questions that ask for several things (app/services/query_decomposition.py).
-- (0008 is used by the stemming migration on another branch; migrations don't depend on the numbers being gapless.)

ALTER TABLE user_settings
    ADD COLUMN decompose_enabled BOOLEAN NOT NULL DEFAULT FALSE;
