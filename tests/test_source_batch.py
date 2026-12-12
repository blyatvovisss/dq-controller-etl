import json
import sqlite3
from pathlib import Path

import yaml

from dq_controller.cli import main


def test_batch_sources_smoke(tmp_path, monkeypatch, capsys):
    rows = "Time,Amount\n" + "".join(f"{i},20\n" for i in range(10))
    (tmp_path / "source.csv").write_text(rows, encoding="utf-8")
    (tmp_path / "empty.csv").write_text("Time,Amount\n", encoding="utf-8")
    (tmp_path / "intro.csv").write_text("intro,body\nJust the introduction,   \n", encoding="utf-8")
    rules = Path(__file__).resolve().parents[1] / "rules" / "examples" / "basic.yaml"
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"sources": [
        {"id": "missing", "rules": str(rules), "path": "missing.csv"},
        {"id": "empty", "rules": str(rules), "path": "empty.csv"},
        {"id": "intro_only", "rules": str(rules), "path": "intro.csv",
         "required_text": {"body": 20}},
        {"id": "file_ok", "rules": str(rules), "path": "source.csv",
         "required_columns": ["Time", "Amount"]},
        {"id": "sql_ok", "rules": str(rules), "kind": "sql",
         "url_env": "DQ_TEST_SOURCE", "query_file": "extract.sql"},
    ]}), encoding="utf-8")
    upstream = tmp_path / "upstream.db"
    with sqlite3.connect(upstream) as conn:
        conn.execute("CREATE TABLE sample (Time INT, Amount INT)")
        conn.executemany("INSERT INTO sample VALUES (?, 20)", [(i,) for i in range(10)])
    (tmp_path / "extract.sql").write_text("SELECT * FROM sample ORDER BY Time", encoding="utf-8")
    db = tmp_path / "batch.db"
    monkeypatch.setenv("DQ_TEST_SOURCE", f"sqlite:///{upstream.as_posix()}")
    monkeypatch.setenv("DQ_TARGET_URL", f"sqlite:///{db.as_posix()}")
    args = ["batch-sources", "--config", str(config), "--batch-id", "demo-1"]
    assert main(args) == 2
    report = json.loads(capsys.readouterr().out)
    assert [row["status"] for row in report["sources"]] == ["failed", "empty", "partial", "ok", "ok"]
    assert report["sources"][2]["issues"]["incomplete_text"]["body"]["rows"] == 1
    assert report["sources"][3]["clean"] == 10
    assert report["sources"][4]["clean"] == 10
    events = [json.loads(line) for line in Path(report["log"]).read_text(encoding="utf-8").splitlines()]
    assert [event["level"] for event in events] == [
        "INFO", "ERROR", "WARNING", "WARNING", "INFO", "INFO", "INFO"
    ]
    assert main(args) == 2
    replay = json.loads(capsys.readouterr().out)
    assert replay["log"] != report["log"]
    assert all(row["replayed"] for row in replay["sources"][-2:])
    with sqlite3.connect(db) as conn:
        assert conn.execute(
            "SELECT dataset, COUNT(*) FROM dq_etl_clean GROUP BY dataset ORDER BY dataset"
        ).fetchall() == [("file_ok", 10), ("sql_ok", 10)]
        assert conn.execute("SELECT COUNT(*) FROM dq_etl_batches").fetchone()[0] == 2
