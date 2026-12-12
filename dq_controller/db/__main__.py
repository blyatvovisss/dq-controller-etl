from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from sqlalchemy.exc import SQLAlchemyError

from .migrate import import_sqlite, postgres_engine, upgrade


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Схема и перенос данных DQ-Controller для PostgreSQL")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("upgrade", help="применить новые SQL-миграции")
    transfer = commands.add_parser("import-sqlite", help="перенести служебные таблицы")
    transfer.add_argument("sqlite", type=Path)
    transfer.add_argument("--page-size", type=int, default=500)
    consumer = commands.add_parser("listen", help="ожидать один сигнал о фиксации партии")
    consumer.add_argument("--timeout", type=int, default=30)
    args = parser.parse_args(argv)
    engine = None
    try:
        url = os.environ.get("DQ_DB_URL")
        if not url:
            raise ValueError("задайте DQ_DB_URL")
        engine = postgres_engine(url)
        if args.action == "upgrade":
            result = {"applied": upgrade(engine)}
        elif args.action == "import-sqlite":
            result = import_sqlite(args.sqlite, engine, args.page_size)
        else:
            import psycopg

            if not 1 <= args.timeout <= 3600:
                raise ValueError("тайм-аут должен быть от 1 до 3600 секунд")
            dsn = engine.url.set(drivername="postgresql").render_as_string(hide_password=False)
            with psycopg.connect(dsn, autocommit=True) as conn:
                conn.execute("LISTEN dq_batch_committed")
                print("LISTEN dq_batch_committed", file=sys.stderr, flush=True)
                notices = conn.notifies(timeout=args.timeout, stop_after=1)
                try:
                    notice = next(notices, None)
                finally:
                    notices.close()
            result = {"channel": "dq_batch_committed", "received": notice is not None}
            if notice is None:
                print(json.dumps(result))
                return 1
        print(json.dumps(result, ensure_ascii=False))
        return 0
    except (ValueError, OSError) as exc:
        print(f"[dq-db] {exc}", file=sys.stderr)
        return 2
    except SQLAlchemyError as exc:
        print(f"[dq-db] операция отменена ({type(exc).__name__})", file=sys.stderr)
        return 2
    finally:
        if engine is not None:
            engine.dispose()


if __name__ == "__main__":
    sys.exit(main())
