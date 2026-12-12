"""Immutable reference snapshots for repeatable ETL decisions.

Artifacts contain data and, optionally, a joblib model. Load only profiles
created by a trusted operator.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

import joblib
import numpy as np
import pandas as pd
import sklearn

from ..engine import AdaptiveLevel, Context


@dataclass(frozen=True)
class ReferenceProfile:
    version: str
    context: Context
    adaptive: AdaptiveLevel | None

    @classmethod
    def load(cls, path: str | Path) -> ReferenceProfile:
        content = Path(path).read_bytes()
        with ZipFile(BytesIO(content)) as archive:
            manifest = json.loads(archive.read("profile.json"))
            if manifest.get("format") != 1:
                raise ValueError("неподдерживаемая версия формата профиля")
            adaptive = None
            if manifest["adaptive"]:
                if manifest["scikit_learn"] != sklearn.__version__:
                    raise ValueError("профиль обучен на другой версии scikit-learn")
                adaptive = joblib.load(BytesIO(archive.read("isolation_forest.joblib")))
                if not isinstance(adaptive, AdaptiveLevel):
                    raise ValueError("неподдерживаемая модель в профиле")
            reference = pd.read_parquet(BytesIO(archive.read("reference.parquet")))
        numeric = reference.select_dtypes(include="number").replace([np.inf, -np.inf], np.nan)
        baseline = {c: {"mean": float(values.mean()), "std": float(values.std())}
                    for c, values in numeric.items() if values.count() >= 2}
        return cls(sha256(content).hexdigest(), Context(reference=reference,
                                                        baseline_stats=baseline), adaptive)


def build_profile(reference: pd.DataFrame, output: str | Path,
                  features: list[str] | None = None,
                  quantile: float = 0.99) -> None:
    if reference.empty or not reference.columns.is_unique:
        raise ValueError("эталон должен быть непустым и иметь уникальные имена полей")
    if not 0 < quantile < 1:
        raise ValueError("квантиль должен быть строго между 0 и 1")
    adaptive = None
    if features:
        if len(set(features)) != len(features) or not set(features) <= set(reference.columns):
            raise ValueError("укажите уникальные признаки из эталона")
        train = reference[features]
        adaptive = AdaptiveLevel(max_samples=min(4096, len(train))).fit(train)
        adaptive.threshold = float(np.quantile(adaptive.scores(train), quantile))
    parquet = reference.to_parquet(index=False)
    destination = Path(output)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        with ZipFile(staged, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("profile.json", json.dumps({
                "format": 1, "adaptive": adaptive is not None,
                "scikit_learn": sklearn.__version__, "features": features or [],
                "quantile": quantile if adaptive is not None else None,
            }))
            archive.writestr("reference.parquet", parquet)
            if adaptive is not None:
                model = BytesIO()
                joblib.dump(adaptive, model)
                archive.writestr("isolation_forest.joblib", model.getvalue())
        staged.replace(destination)
    finally:
        staged.unlink(missing_ok=True)
