"""Подсистема оповещений A.

Пороговые правила по агрегированным метрикам + доставка в webhook
(Telegram-бот, Slack/Mattermost, любой HTTP-приёмник). PII в текстах
оповещений маскируется.
"""
from __future__ import annotations

import json
import urllib.request

from .engine.types import QualityMetrics
from .security.pii import PIIMasker
from .storage.store import MetadataStore


class AlertManager:
    def __init__(self, store: MetadataStore,
                 webhook_url: str | None = None,
                 thresholds: dict[str, float] | None = None):
        self.store = store
        self.webhook_url = webhook_url
        self.thresholds = thresholds or {"validity": 0.95, "anomaly_rate": 0.05}
        self.masker = PIIMasker()

    def evaluate(self, m: QualityMetrics) -> list[dict]:
        """Проверка порогов; создаёт события A и пытается доставить."""
        alerts = []
        checks = [("validity", m.validity, "lt"),
                  ("anomaly_rate", m.anomaly_rate, "gt")]
        for metric, value, direction in checks:
            thr = self.thresholds.get(metric)
            if thr is None:
                continue
            fired = value < thr if direction == "lt" else value > thr
            if fired:
                alert = {"dataset": m.dataset, "metric": metric,
                         "value": round(value, 4), "threshold": thr}
                key = self.store.add_alert(**alert)
                alerts.append(alert)
                if self._deliver(alert):
                    self.store.mark_delivered(key)
        return alerts

    def retry_pending(self) -> int:
        delivered = 0
        for row in self.store.pending_alerts():
            if row.channel == "webhook" and self._deliver(dict(
                    dataset=row.dataset, metric=row.metric, value=row.value, threshold=row.threshold)):
                self.store.mark_delivered(row.id)
                delivered += 1
        return delivered

    def _deliver(self, alert: dict) -> bool:
        if not self.webhook_url:
            return False
        text = self.masker.mask_text(
            f"[DQ ALERT] {alert['dataset']}: {alert['metric']}="
            f"{alert['value']} (порог {alert['threshold']})")
        try:
            req = urllib.request.Request(
                self.webhook_url, data=json.dumps({"text": text}).encode(),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=5) as response:
                return 200 <= response.status < 300
        except Exception:
            return False
