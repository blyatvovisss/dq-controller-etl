CREATE TABLE IF NOT EXISTS dq_feedback_samples (
    dataset text NOT NULL, profile_version text NOT NULL, rules_version text NOT NULL,
    batch_id text NOT NULL, row_number integer NOT NULL,
    revision integer NOT NULL, threshold double precision NOT NULL,
    score double precision NOT NULL, source text NOT NULL CHECK (source IN ('random','top')),
    features json NOT NULL, label boolean, operator text, labeled_at double precision,
    PRIMARY KEY (dataset, profile_version, rules_version, batch_id, row_number)
);
CREATE INDEX IF NOT EXISTS dq_samples_queue ON dq_feedback_samples
    (dataset, profile_version, rules_version, revision, source);
CREATE TABLE IF NOT EXISTS dq_threshold_versions (
    dataset text NOT NULL, profile_version text NOT NULL, rules_version text NOT NULL,
    revision integer NOT NULL, threshold double precision NOT NULL,
    operator text NOT NULL, published_at double precision NOT NULL, evidence json NOT NULL,
    PRIMARY KEY (dataset, profile_version, rules_version, revision)
);
