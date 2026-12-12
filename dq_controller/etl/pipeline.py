"""Common validation and routing policy for ETL entry points."""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Literal
from zipfile import BadZipFile

import pandas as pd

from ..engine import Context, Dataset, HybridEngine
from ..engine.types import ValidationResult, ViolationType
from ..rules.dsl import parse_rules
from .profile import ReferenceProfile

Mode = Literal["strict", "quarantine", "observe"]


@dataclass(frozen=True)
class QualityPolicy:
    mode: Mode = "strict"
    min_validity: float = 0.95

    def __post_init__(self) -> None:
        if self.mode not in ("strict", "quarantine", "observe"):
            raise ValueError(f"неизвестная политика: {self.mode}")
        if not 0 <= self.min_validity <= 1:
            raise ValueError("min_validity должен быть между 0 и 1")

    def accepts(self, result: ValidationResult, engine: HybridEngine) -> bool:
        if self.mode == "observe":
            return True
        if result.metrics.validity < self.min_validity:
            return False
        if self.mode == "strict":
            return result.passed
        return not any(
            v.record_id == "__dataset__"
            and v.violation_type == ViolationType.SCHEMA_VIOLATION
            and v.severity >= engine.fail_severity
            for v in result.verdicts
        )


@dataclass
class BatchDecision:
    result: ValidationResult
    accepted: bool
    clean_mask: pd.Series


class QualityPipeline:
    def __init__(self, engine: HybridEngine, policy: QualityPolicy,
                 rules_version: str, profile: ReferenceProfile | None = None):
        self.engine = engine
        self.policy = policy
        self.rules_version = rules_version
        self.profile = profile

    @classmethod
    def from_files(cls, rules: str | Path, policy: QualityPolicy,
                   profile: str | Path | None = None) -> QualityPipeline:
        # Hash the same bytes from which the rules were decoded.
        content = Path(rules).read_bytes()
        try:
            reference = ReferenceProfile.load(profile) if profile is not None else None
        except (BadZipFile, KeyError) as exc:
            raise ValueError(f"не удалось прочитать эталонный профиль: {profile}") from exc
        engine = HybridEngine(parse_rules(content.decode("utf-8"), str(rules)))
        if reference is not None and reference.adaptive is not None:
            engine.use_adaptive(reference.adaptive)
        return cls(engine, policy, sha256(content).hexdigest(), reference)

    def with_threshold(self, value: float | None) -> QualityPipeline:
        """Isolate a batch from concurrent publications and shared model state."""
        from copy import copy
        if value is None:
            return self
        if self.engine.adaptive is None:
            raise ValueError("для порога требуется адаптивный профиль")
        engine = copy(self.engine)
        engine.adaptive = copy(self.engine.adaptive)
        engine.adaptive.threshold = value
        return QualityPipeline(engine, self.policy, self.rules_version, self.profile)

    def evaluate(self, dataset: Dataset, *, drift: bool = True) -> BatchDecision:
        context = self.profile.context if self.profile else Context()
        if not drift:
            context = replace(context, reference=None)
        result = self.engine.validate(dataset, context)
        accepted = self.policy.accepts(result, self.engine)
        clean = pd.Series(accepted, index=dataset.records.index, dtype=bool)
        if accepted and self.policy.mode == "quarantine":
            clean &= ~result.failed_mask
        return BatchDecision(result, accepted, clean)
