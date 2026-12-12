"""One independent process per mode. SQLite destination must be a new file."""
import argparse
import ctypes
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sqlalchemy import select

from dq_controller.engine import Dataset
from dq_controller.etl.chunks import file_chunks, load_chunks
from dq_controller.etl.pipeline import QualityPipeline, QualityPolicy
from dq_controller.etl.sql import SQLLanding, quarantine


def prepare(source, path):
    cols = ["tpep_pickup_datetime", "tpep_dropoff_datetime", "trip_distance"]
    rows = pd.read_parquet(source, columns=cols).dropna()
    rows = rows[rows.trip_distance >= 0].sample(n=20000, random_state=42).reset_index(drop=True)
    ids = np.random.default_rng(42).choice(20000, 200, replace=False)
    rows.loc[ids[:100], "trip_distance"] = -1
    rows.loc[ids[100:], "tpep_pickup_datetime"] = pd.NaT
    with path.open("xb") as out:
        rows.to_parquet(out, index=False)


def peak_mib():
    if sys.platform != "win32":
        import resource
        divisor = 1024 ** 2 if sys.platform == "darwin" else 1024
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD),
                    ("peak", ctypes.c_size_t), ("other", ctypes.c_size_t * 7)]
    data = Counters()
    if not ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(-1), ctypes.byref(data), ctypes.sizeof(data)):
        raise ctypes.WinError()
    return data.peak / (1024 ** 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sample", type=Path)
    parser.add_argument("--prepare", type=Path, help="January 2024 NYC TLC Parquet")
    parser.add_argument("--new-db", type=Path)
    parser.add_argument("--chunk", type=int, default=0)
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare, args.sample)
        return
    if not args.new_db or args.new_db.exists() or args.chunk < 0:
        parser.error("Provide a new --new-db path and a nonnegative chunk size.")
    sink = SQLLanding("sqlite:///" + args.new_db.resolve().as_posix())
    pipeline = QualityPipeline.from_files("rules/examples/nyc_tlc.yaml", QualityPolicy("quarantine", 0.95))
    start = time.perf_counter()
    try:
        if args.chunk:
            report = load_chunks(sink, file_chunks(args.sample, args.chunk), "nyc", "test", pipeline)
        else:
            report = sink.process(Dataset(pd.read_parquet(args.sample), name="nyc"), "test", pipeline)
    finally:
        sink.close()
    duration = time.perf_counter() - start
    peak = peak_mib()
    with sink.engine.connect() as conn:
        ids = sorted(conn.scalars(select(quarantine.c.row_number)))
    sink.close()
    expected = sorted(np.random.default_rng(42).choice(20000, 200, replace=False).tolist())
    if ids != expected or report["clean"] != 19800:
        raise RuntimeError("Unexpected routing")
    print(json.dumps({"chunk": args.chunk, "seconds": round(duration, 3), "peak_MiB": round(peak, 2),
                      "bytes": args.new_db.stat().st_size, "clean": report["clean"],
                      "quarantine": len(ids), "sha256": sha256(args.sample.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
