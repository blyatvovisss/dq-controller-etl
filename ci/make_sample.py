"""Генерация тестового набора для качественных ворот CI (детерминированная)."""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.RandomState(42)
n = 5000
df = pd.DataFrame({
    "Time": np.arange(n, dtype=float),
    "Amount": rng.gamma(2.0, 50.0, n).round(2),
})
df.to_csv(Path(__file__).parent / "sample.csv", index=False)
print("ci/sample.csv:", df.shape)
