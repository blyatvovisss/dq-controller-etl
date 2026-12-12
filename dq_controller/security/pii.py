"""PII-маскирование.

Политика маскирования применяется:
  - перед записью примеров нарушений в хранилище метаданных;
  - перед выводом в журналы/оповещения.

Два механизма обнаружения PII-полей: по имени столбца (конфигурируемые
шаблоны) и по содержимому (регулярные выражения для e-mail, телефонов,
номеров карт).
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

import pandas as pd

# Шаблоны имён PII-столбцов (регистронезависимо)
DEFAULT_NAME_PATTERNS = [
    r".*email.*", r".*e[-_]mail.*", r".*phone.*", r".*телефон.*",
    r".*card.*number.*", r".*pan\b.*", r".*passport.*", r".*паспорт.*",
    r".*fio.*", r".*фио.*", r".*name.*", r".*address.*", r".*адрес.*",
    r".*snils.*", r"(?:.*[_-])?(?:inn|инн)(?:[_-].*)?",
]

# Регулярные выражения PII-содержимого
CONTENT_PATTERNS = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
    "card": re.compile(r"\b(?:\d[ -]?){13,19}\b"),
    "phone": re.compile(r"\+?\d[\d\-\s()]{9,14}\d"),
}


@dataclass
class MaskingPolicy:
    """Конфигурируемая политика маскирования."""

    name_patterns: list[str] = field(default_factory=lambda: DEFAULT_NAME_PATTERNS)
    strategy: str = "hash"          # hash | redact | partial
    salt: str = "dq-controller"
    scan_content: bool = True
    content_sample: int = 100       # сколько значений сканировать на столбец


class PIIMasker:
    def __init__(self, policy: MaskingPolicy | None = None):
        self.policy = policy or MaskingPolicy()
        self._name_re = [re.compile(p, re.IGNORECASE)
                         for p in self.policy.name_patterns]

    def detect_columns(self, df: pd.DataFrame) -> list[str]:
        """PII-столбцы: по имени и (опционально) по содержимому."""
        found = [c for c in df.columns
                 if any(rx.fullmatch(str(c)) for rx in self._name_re)]
        if self.policy.scan_content:
            for c in df.columns:
                if c in found or not pd.api.types.is_string_dtype(df[c]):
                    continue
                sample = df[c].dropna().astype(str).head(self.policy.content_sample)
                for rx in CONTENT_PATTERNS.values():
                    if sample.apply(lambda v: bool(rx.search(v))).mean() > 0.5:
                        found.append(c)
                        break
        return found

    def _mask_value(self, v: object) -> str:
        s = str(v)
        if self.policy.strategy == "redact":
            return "***"
        if self.policy.strategy == "partial":
            return s[:2] + "*" * max(len(s) - 4, 1) + s[-2:] if len(s) > 4 else "***"
        h = hashlib.sha256((self.policy.salt + s).encode()).hexdigest()[:12]
        return f"pii_{h}"

    def mask_dataframe(self, df: pd.DataFrame,
                       columns: list[str] | None = None) -> pd.DataFrame:
        cols = columns if columns is not None else self.detect_columns(df)
        out = df.copy()
        for c in cols:
            if c in out.columns:
                notna = out[c].notna()
                out.loc[notna, c] = out.loc[notna, c].map(self._mask_value)
        return out

    def mask_payload(self, obj):
        """Redact operator views without damaging the original for delivery."""
        if isinstance(obj, dict):
            return {k: ("[PII]" if k == "raw_base64" or any(
                rx.fullmatch(str(k)) for rx in self._name_re) else self.mask_payload(v))
                    for k, v in obj.items()}
        if isinstance(obj, list):
            return [self.mask_payload(v) for v in obj]
        return self.mask_text(obj) if isinstance(obj, str) else obj

    def mask_text(self, text: str) -> str:
        """Маскирование PII-подстрок в свободном тексте (для журналов)."""
        for rx in CONTENT_PATTERNS.values():
            text = rx.sub("[PII]", text)
        return text
