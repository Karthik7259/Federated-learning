"""SMTP email alerts for high-severity detections.

Wire-up is fully config-driven. If `api.smtp.enabled` is false or any
credential is missing, `Mailer.send_alert` is a no-op. Failures are
logged but never raised — missing email must not crash the API.
"""
from __future__ import annotations

import logging
import smtplib
from dataclasses import dataclass
from email.message import EmailMessage
from typing import Dict

from .db import SEVERITY_RANK

log = logging.getLogger(__name__)


@dataclass
class MailerConfig:
    enabled: bool = False
    host: str = ""
    port: int = 587
    user: str = ""
    password: str = ""
    from_addr: str = ""
    to_addr: str = ""
    min_severity: str = "high"
    use_tls: bool = True

    @classmethod
    def from_dict(cls, d: dict) -> "MailerConfig":
        return cls(
            enabled=bool(d.get("enabled", False)),
            host=str(d.get("host", "")),
            port=int(d.get("port", 587)),
            user=str(d.get("user", "")),
            password=str(d.get("password", "")),
            from_addr=str(d.get("from_addr", "")),
            to_addr=str(d.get("to_addr", "")),
            min_severity=str(d.get("min_severity", "high")),
            use_tls=bool(d.get("use_tls", True)),
        )


class Mailer:
    def __init__(self, cfg: MailerConfig):
        self.cfg = cfg
        self._min_rank = SEVERITY_RANK.get(cfg.min_severity.lower(), 3)

    def _should_send(self, severity: str) -> bool:
        if not self.cfg.enabled:
            return False
        if not (self.cfg.host and self.cfg.from_addr and self.cfg.to_addr):
            return False
        rank = SEVERITY_RANK.get(severity.lower(), 0)
        return rank >= self._min_rank

    def send_alert(self, alert: Dict) -> bool:
        """Fire-and-forget; returns True on success. Swallows SMTP errors."""
        severity = str(alert.get("severity", "medium"))
        if not self._should_send(severity):
            return False
        try:
            msg = EmailMessage()
            msg["Subject"] = (
                f"[IDS {severity.upper()}] {alert.get('attack_type')} "
                f"on {alert.get('client_id')}"
            )
            msg["From"] = self.cfg.from_addr
            msg["To"] = self.cfg.to_addr
            msg.set_content(
                "A high-severity intrusion was detected.\n\n"
                f"Client:     {alert.get('client_id')}\n"
                f"Attack:     {alert.get('attack_type')}\n"
                f"Confidence: {alert.get('confidence')}\n"
                f"Severity:   {severity}\n"
                f"Timestamp:  {alert.get('timestamp')}\n"
            )

            with smtplib.SMTP(self.cfg.host, self.cfg.port, timeout=10) as s:
                if self.cfg.use_tls:
                    s.starttls()
                if self.cfg.user:
                    s.login(self.cfg.user, self.cfg.password)
                s.send_message(msg)
            log.info("Sent SMTP alert to %s for %s/%s",
                     self.cfg.to_addr, alert.get("client_id"), alert.get("attack_type"))
            return True
        except Exception as exc:      # noqa: BLE001 — must not crash API
            log.warning("SMTP alert failed: %s", exc)
            return False
