-- XBRL company facts. Applied by `fa-xbrl init`; every statement is idempotent.

CREATE TABLE IF NOT EXISTS xbrl_company (
    cik    bigint PRIMARY KEY,
    key    text   NOT NULL,   -- corpus company key (doc_name prefix, upper-case)
    title  text   NOT NULL,   -- EDGAR registrant title
    ticker text
);

-- One row per loaded companyfacts file; the hash makes reloads incremental.
CREATE TABLE IF NOT EXISTS xbrl_source (
    cik         bigint PRIMARY KEY,
    sha256      text        NOT NULL,
    entity_name text,
    loaded_at   timestamptz NOT NULL DEFAULT now()
);

-- start is NULL for instant facts (balance sheet); fy/fp are the *filing's* fiscal focus, frame the calendar period.
CREATE TABLE IF NOT EXISTS xbrl_fact (
    cik      bigint  NOT NULL,
    taxonomy text    NOT NULL,
    concept  text    NOT NULL,
    unit     text    NOT NULL,
    value    numeric NOT NULL,
    start    date,
    "end"    date    NOT NULL,
    fy       integer,
    fp       text,
    form     text    NOT NULL,
    accn     text    NOT NULL,
    filed    date    NOT NULL,
    frame    text
);

CREATE UNIQUE INDEX IF NOT EXISTS xbrl_fact_key
    ON xbrl_fact (cik, taxonomy, concept, unit, (COALESCE(start, DATE '0001-01-01')), "end", accn);
CREATE INDEX IF NOT EXISTS xbrl_fact_lookup ON xbrl_fact (cik, taxonomy, concept);
