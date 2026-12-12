"""Regression cases for the Streamlit ETL overview."""
from pathlib import Path
import sys

import pandas as pd
import pytest

from dq_controller.engine import Dataset
from dq_controller.etl.pipeline import QualityPipeline, QualityPolicy
from dq_controller.etl.sql import SQLLanding


def test_overview_displays_real_etl_status(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    pytest.importorskip("plotly")
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "ui/app.py"
    metadata_url = f"sqlite:///{(tmp_path / 'metadata.db').as_posix()}"
    target_url = f"sqlite:///{(tmp_path / 'target.db').as_posix()}"
    monkeypatch.setenv("DQ_DB_URL", metadata_url)
    monkeypatch.setenv("DQ_TARGET_URL", target_url)
    monkeypatch.setenv("DQ_QUARANTINE_REVIEW_TOKEN", "test-token")
    try:
        empty = AppTest.from_file(app_path).run(timeout=30)
        assert not empty.exception
        assert empty.title[0].value == "Обзор качества данных"

        pipeline = QualityPipeline.from_files(
            "rules/examples/basic.yaml", QualityPolicy("quarantine", 0.5))
        sink = SQLLanding(target_url)
        try:
            frame = pd.DataFrame({"Time": [1, 2], "Amount": [-9, 5]})
            sink.process(Dataset(frame, name="example"), "source:01", pipeline)
            sink.process(Dataset(frame, name="example"), "source:02", pipeline)
        finally:
            sink.close()

        app = AppTest.from_file(app_path).run(timeout=30)
        assert not app.exception
        assert app.title[0].value == "Мониторинг ETL"
        assert app.selectbox(key="etl_run").value == "source:02"
        app.selectbox(key="etl_run").set_value("source:01").run(timeout=30)
        assert not app.exception
        assert app.selectbox(key="etl_run").value == "source:01"
        assert any("Загрузка с карантином" in item.value for item in app.markdown)
        assert app.json[0].value
        assert not any(b.label == "Применить решение" for b in app.button)
        app.text_input(key="quarantine_token").set_value("test-token").run(timeout=30)
        assert not app.exception
        app.radio[0].set_value("released")
        app.text_area[0].set_value("Проверено оператором")
        next(c for c in app.checkbox if c.label.startswith("Подтверждаю")).set_value(True)
        next(b for b in app.button if b.label == "Применить решение").click().run(timeout=30)
        assert not app.exception
        from dq_controller.etl.review import QuarantineReview

        review = QuarantineReview(sys.modules["etl_reader"].connection(target_url))
        assert review.counts("example", "source:01") == {"released": 1}
        assert review.counts("example", "source:02") == {}
    finally:
        if "common" in sys.modules:
            sys.modules["common"].get_store(metadata_url).engine.dispose()
        if "etl_reader" in sys.modules:
            sys.modules["etl_reader"].connection(target_url).dispose()
