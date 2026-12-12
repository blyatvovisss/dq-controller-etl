"""Бенчмаркинг с аналогами: DQ-Controller против Great Expectations и
Pandera на одном наборе данных и сопоставимом наборе проверок.

Набор: creditcard с инъекцией дефектов exp1 (1.8 % NaN, 0.9 % диапазонных).
Проверки (эквивалентный набор для всех трёх систем):
  1) Time NOT NULL;  2) Amount NOT NULL;  3) 0 <= Amount <= 99999.

Измеряются: время выполнения (медиана 3 прогонов), пиковая память
(tracemalloc), полнота обнаружения инъецированных дефектов.
Версии инструментов фиксируются в результатах.
"""
from __future__ import annotations

import json
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dq_controller.engine import (Context, Dataset, DeterministicLevel,  # noqa: E402
                                  Rule, Severity)
from experiments.exp1_creditcard import load_and_inject  # noqa: E402

RESULTS_DIR = ROOT / "experiments" / "results"
N_RUNS = 3


def timed(fn):
    """(median time s, peak MB, result of last run)"""
    times = []
    result = None
    for _ in range(N_RUNS):
        tracemalloc.start()
        t0 = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - t0)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    return float(np.median(times)), peak / 1e6, result


def truth_masks(df: pd.DataFrame) -> pd.Series:
    """Инъецированные дефекты, обнаружимые проверками 1-3."""
    return (df["Time"].isna() | df["Amount"].isna()
            | (df["Amount"] < 0) | (df["Amount"] > 99999))


def bench_dq(df: pd.DataFrame) -> tuple[dict, pd.Series]:
    rules = [
        Rule("nn", "null_check", {"columns": ["Time", "Amount"]},
             Severity.ERROR),
        Rule("rng", "range", {"min": 0, "max": 99999}, Severity.ERROR,
             column="Amount"),
    ]
    det = DeterministicLevel(rules)

    def run():
        return det.run_mask_only(Dataset(records=df), Context())

    t, mem, mask = timed(run)
    return {"tool": "DQ-Controller", "time_s": round(t, 3),
            "peak_mem_mb": round(mem, 1)}, mask


def bench_pandera(df: pd.DataFrame) -> tuple[dict, pd.Series]:
    import pandera.pandas as pa

    schema = pa.DataFrameSchema({
        "Time": pa.Column(float, nullable=False),
        "Amount": pa.Column(float, checks=pa.Check.in_range(0, 99999),
                            nullable=False),
    })

    def run():
        try:
            schema.validate(df, lazy=True)
            return pd.Series(False, index=df.index)
        except pa.errors.SchemaErrors as e:
            fails = e.failure_cases
            idx = fails["index"].dropna().astype(int).unique()
            mask = pd.Series(False, index=df.index)
            mask.loc[idx] = True
            return mask

    t, mem, mask = timed(run)
    import pandera
    return {"tool": f"Pandera {pandera.__version__}",
            "time_s": round(t, 3), "peak_mem_mb": round(mem, 1)}, mask


def bench_ge(df: pd.DataFrame) -> tuple[dict, pd.Series | None]:
    import great_expectations as gx

    def run():
        ctx = gx.get_context(mode="ephemeral")
        ds = ctx.data_sources.add_pandas("bench")
        asset = ds.add_dataframe_asset("df")
        batch_def = asset.add_batch_definition_whole_dataframe("all")
        batch = batch_def.get_batch(batch_parameters={"dataframe": df})
        results = [
            batch.validate(gx.expectations.ExpectColumnValuesToNotBeNull(
                column="Time")),
            batch.validate(gx.expectations.ExpectColumnValuesToNotBeNull(
                column="Amount")),
            batch.validate(gx.expectations.ExpectColumnValuesToBeBetween(
                column="Amount", min_value=0, max_value=99999)),
        ]
        total_unexpected = sum(r.result.get("unexpected_count", 0)
                               for r in results)
        return total_unexpected

    t, mem, unexpected = timed(run)
    return {"tool": f"Great Expectations {gx.__version__}",
            "time_s": round(t, 3), "peak_mem_mb": round(mem, 1),
            "unexpected_count": int(unexpected)}, None


def main() -> None:
    df, _ = load_and_inject()
    df = df.reset_index(drop=True)
    truth = truth_masks(df)
    out = {"n_records": len(df), "n_injected_defects": int(truth.sum()),
           "checks": ["Time NOT NULL", "Amount NOT NULL",
                      "0 <= Amount <= 99999"],
           "n_runs": N_RUNS, "results": []}

    for bench in (bench_dq, bench_pandera, bench_ge):
        try:
            row, mask = bench(df)
            if mask is not None:
                tp = int((mask & truth).sum())
                row["defects_found"] = int(mask.sum())
                row["detection_recall"] = round(tp / truth.sum(), 4)
            out["results"].append(row)
            print(row)
        except Exception as e:
            out["results"].append({"tool": bench.__name__, "error": str(e)})
            print(bench.__name__, "ERROR:", e)

    with open(RESULTS_DIR / "bench_compare.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("Saved to", RESULTS_DIR / "bench_compare.json")


if __name__ == "__main__":
    main()
