"""Compare the released NYC TLC YAML against Arrow, with bounded memory."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from dq_controller.engine import Context, Dataset, HybridEngine
from dq_controller.rules.dsl import load_rules


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    rules = root / "rules/examples/nyc_tlc.yaml"
    engine = HybridEngine(load_rules(rules))
    results = []
    for path in args.files:
        rows = bad = 0
        with pq.ParquetFile(path) as source:
            for table in source.iter_batches(batch_size=25000, columns=[
                    "tpep_pickup_datetime", "tpep_dropoff_datetime", "trip_distance"]):
                start, end, distance = table.columns
                checks = [pc.is_null(c, nan_is_null=True) for c in table.columns]
                checks.extend([pc.fill_null(pc.less(end, start), False),
                               pc.fill_null(pc.less(distance, 0), False)])
                expected = np.logical_or.reduce([v.to_numpy(zero_copy_only=False) for v in checks])
                result = engine.validate(Dataset(table.to_pandas()), Context(), collect_verdicts=False)
                if not np.array_equal(expected, result.failed_mask.to_numpy()):
                    raise RuntimeError(f"Mismatch in {path.name} at block starting at {rows}")
                bad += int(expected.sum())
                rows += len(table)
        results.append({"name": path.name, "rows": rows, "failed": bad, "mismatches": 0,
                        "sha256": sha256(path.read_bytes()).hexdigest()})
    report = {"files": results, "rules_sha256": sha256(rules.read_bytes()).hexdigest()}
    print(report)
    (root / "experiments/results/nyc_yaml.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()

