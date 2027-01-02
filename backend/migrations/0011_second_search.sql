-- 0011: a per-user switch for the second search, for a fact that the first one didn't find (app/services/follow_up_search.py).

ALTER TABLE user_settings
    ADD COLUMN follow_up_enabled BOOLEAN NOT NULL DEFAULT FALSE;
