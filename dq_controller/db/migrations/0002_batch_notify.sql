CREATE FUNCTION dq_notify_batch_committed() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    PERFORM pg_notify('dq_batch_committed', '');
    RETURN NEW;
END;
$$;

CREATE TRIGGER dq_etl_batch_committed
AFTER UPDATE OF report ON dq_etl_batches
FOR EACH ROW
WHEN (OLD.report IS NULL AND NEW.report IS NOT NULL)
EXECUTE FUNCTION dq_notify_batch_committed();
