/* PostgreSQL baseline matching the DQ-Controller storage models. */

CREATE TABLE IF NOT EXISTS alerts (
	id SERIAL NOT NULL, 
	dataset VARCHAR(128), 
	metric VARCHAR(64), 
	value FLOAT, 
	threshold FLOAT, 
	channel VARCHAR(32), 
	delivered BOOLEAN, 
	ts FLOAT, 
	PRIMARY KEY (id)
);

CREATE INDEX IF NOT EXISTS ix_alerts_dataset ON alerts (dataset);

CREATE TABLE IF NOT EXISTS feedback (
	id SERIAL NOT NULL, 
	verdict_id VARCHAR(32), 
	dataset VARCHAR(128), 
	score FLOAT, 
	is_true_positive BOOLEAN, 
	labeled_by VARCHAR(64), 
	ts FLOAT, 
	PRIMARY KEY (id)
);

CREATE INDEX IF NOT EXISTS ix_feedback_verdict_id ON feedback (verdict_id);

CREATE TABLE IF NOT EXISTS metrics (
	id SERIAL NOT NULL, 
	dataset VARCHAR(128), 
	metric VARCHAR(64), 
	column_name VARCHAR(128), 
	value FLOAT, 
	ts FLOAT, 
	PRIMARY KEY (id)
);

CREATE INDEX IF NOT EXISTS ix_metrics_dataset ON metrics (dataset);

CREATE INDEX IF NOT EXISTS ix_metrics_metric ON metrics (metric);

CREATE INDEX IF NOT EXISTS ix_metrics_ts ON metrics (ts);

CREATE TABLE IF NOT EXISTS rule_versions (
	id SERIAL NOT NULL, 
	rule_id VARCHAR(128), 
	version INTEGER, 
	document JSON, 
	active BOOLEAN, 
	ts FLOAT, 
	PRIMARY KEY (id)
);

CREATE INDEX IF NOT EXISTS ix_rule_versions_rule_id ON rule_versions (rule_id);

CREATE TABLE IF NOT EXISTS verdicts (
	id SERIAL NOT NULL, 
	verdict_id VARCHAR(32), 
	dataset VARCHAR(128), 
	record_id VARCHAR(64), 
	rule_id VARCHAR(128), 
	status VARCHAR(16), 
	severity INTEGER, 
	violation_type VARCHAR(32), 
	column_name VARCHAR(128), 
	detail TEXT, 
	score FLOAT, 
	context JSON, 
	ts FLOAT, 
	PRIMARY KEY (id)
);

CREATE INDEX IF NOT EXISTS ix_verdicts_dataset ON verdicts (dataset);

CREATE INDEX IF NOT EXISTS ix_verdicts_rule_id ON verdicts (rule_id);

CREATE INDEX IF NOT EXISTS ix_verdicts_ts ON verdicts (ts);

CREATE UNIQUE INDEX IF NOT EXISTS ix_verdicts_verdict_id ON verdicts (verdict_id);

CREATE TABLE IF NOT EXISTS dq_etl_batches (
	dataset TEXT NOT NULL, 
	batch_id TEXT NOT NULL, 
	input_hash TEXT NOT NULL, 
	report JSON, 
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now(), 
	PRIMARY KEY (dataset, batch_id)
);

CREATE TABLE IF NOT EXISTS dq_etl_clean (
	dataset TEXT NOT NULL, 
	batch_id TEXT NOT NULL, 
	row_number INTEGER NOT NULL, 
	event_key TEXT, 
	payload JSON NOT NULL, 
	reasons JSON NOT NULL, 
	PRIMARY KEY (dataset, batch_id, row_number)
);

CREATE TABLE IF NOT EXISTS dq_etl_drift_state (
	dataset TEXT NOT NULL, 
	stream_key TEXT NOT NULL, 
	pending JSON NOT NULL, 
	window_no INTEGER NOT NULL, 
	profile_version TEXT NOT NULL, 
	PRIMARY KEY (dataset, stream_key)
);

CREATE TABLE IF NOT EXISTS dq_etl_events (
	dataset TEXT NOT NULL, 
	event_key TEXT NOT NULL, 
	PRIMARY KEY (dataset, event_key)
);

CREATE TABLE IF NOT EXISTS dq_etl_quarantine (
	dataset TEXT NOT NULL, 
	batch_id TEXT NOT NULL, 
	row_number INTEGER NOT NULL, 
	event_key TEXT, 
	payload JSON NOT NULL, 
	reasons JSON NOT NULL, 
	PRIMARY KEY (dataset, batch_id, row_number)
);

CREATE TABLE IF NOT EXISTS dq_etl_quarantine_actions (
	action_id TEXT NOT NULL, 
	dataset TEXT NOT NULL, 
	batch_id TEXT NOT NULL, 
	decision TEXT NOT NULL, 
	reviewer TEXT NOT NULL, 
	justification TEXT NOT NULL, 
	selection JSON NOT NULL, 
	row_count INTEGER NOT NULL, 
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	PRIMARY KEY (action_id)
);

CREATE TABLE IF NOT EXISTS dq_etl_quarantine_reviews (
	dataset TEXT NOT NULL, 
	batch_id TEXT NOT NULL, 
	row_number INTEGER NOT NULL, 
	action_id TEXT NOT NULL, 
	decision TEXT NOT NULL, 
	PRIMARY KEY (dataset, batch_id, row_number)
);

CREATE TABLE IF NOT EXISTS dq_etl_release_outbox (
	action_id TEXT NOT NULL, 
	row_number INTEGER NOT NULL, 
	dataset TEXT NOT NULL, 
	batch_id TEXT NOT NULL, 
	payload JSON NOT NULL, 
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	attempts INTEGER DEFAULT '0' NOT NULL, 
	next_attempt FLOAT DEFAULT '0' NOT NULL, 
	delivered_at TIMESTAMP WITH TIME ZONE, 
	last_error TEXT, 
	PRIMARY KEY (action_id, row_number)
);

CREATE INDEX IF NOT EXISTS ix_dq_release_delivery ON dq_etl_release_outbox (dataset, delivered_at, next_attempt, created_at);

CREATE TABLE IF NOT EXISTS dq_etl_release_routes (
	dataset TEXT NOT NULL, 
	destination TEXT NOT NULL, 
	PRIMARY KEY (dataset)
);

CREATE TABLE IF NOT EXISTS dq_etl_release_receipts (
    action_id TEXT NOT NULL,
    row_number INTEGER NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
    PRIMARY KEY (action_id, row_number)
);

