-- PostgreSQL Schema for VietRegGuard T23 (Prediction Events, Checks, HITL Reviews, Audit Logs)

CREATE TABLE IF NOT EXISTS prediction_events (
    id                    BIGSERIAL PRIMARY KEY,
    event_id              VARCHAR(128) NOT NULL UNIQUE,
    schema_version        VARCHAR(32)  NOT NULL,
    source_event_id       VARCHAR(128) NOT NULL,
    post_id               VARCHAR(128) NOT NULL,
    replay_run_id         VARCHAR(128) NOT NULL,
    inference_status      VARCHAR(32)  NOT NULL,
    model_version         VARCHAR(128),
    processed_at          TIMESTAMPTZ  NOT NULL,
    processing_time_ms    DOUBLE PRECISION,
    error_code            VARCHAR(128),
    error_message         TEXT,
    overall_triage_status VARCHAR(32)  NOT NULL,
    review_state          VARCHAR(32)  NOT NULL,
    raw_payload           TEXT         NOT NULL,
    created_at            TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at            TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_pred_events_post_id ON prediction_events (post_id);
CREATE INDEX IF NOT EXISTS idx_pred_events_triage ON prediction_events (overall_triage_status, review_state, processed_at DESC);

CREATE TABLE IF NOT EXISTS prediction_checks (
    id                    BIGSERIAL PRIMARY KEY,
    prediction_event_id   BIGINT       NOT NULL REFERENCES prediction_events(id) ON DELETE CASCADE,
    check_type            VARCHAR(64)  NOT NULL,
    status                VARCHAR(32)  NOT NULL,
    confidence            DOUBLE PRECISION,
    reason                TEXT,
    evidence_json         TEXT         NOT NULL,
    CONSTRAINT uq_prediction_check_type UNIQUE (prediction_event_id, check_type)
);

CREATE INDEX IF NOT EXISTS idx_pred_checks_status ON prediction_checks (status, check_type);

CREATE TABLE IF NOT EXISTS hitl_reviews (
    id                    BIGSERIAL PRIMARY KEY,
    prediction_event_id   BIGINT       NOT NULL REFERENCES prediction_events(id) ON DELETE CASCADE,
    post_id               VARCHAR(128) NOT NULL,
    claim_id              VARCHAR(64),
    decision_label        VARCHAR(64)  NOT NULL,
    regulation_reference  VARCHAR(512),
    reviewer_note         TEXT,
    reviewer_id           VARCHAR(128) NOT NULL,
    created_at            TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at            TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_hitl_reviews_event ON hitl_reviews (prediction_event_id);
CREATE INDEX IF NOT EXISTS idx_hitl_reviews_post ON hitl_reviews (post_id);

CREATE TABLE IF NOT EXISTS hitl_audit_logs (
    id                    BIGSERIAL PRIMARY KEY,
    entity_type           VARCHAR(64)  NOT NULL,
    entity_id             VARCHAR(128) NOT NULL,
    action                VARCHAR(64)  NOT NULL,
    actor                 VARCHAR(128) NOT NULL,
    before_state          TEXT,
    after_state           TEXT,
    created_at            TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_hitl_audit_entity ON hitl_audit_logs (entity_type, entity_id, created_at DESC);
