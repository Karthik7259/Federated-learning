"""Background thread that tails the Flower server's per-round JSONL log
and forwards each line to the EventBus.

The Flower server writes `backend/logs/rounds.jsonl` via `RoundLogger`
(see `src/federated/server.py`). Tailing that file is the only path the
API has into the FL training loop — we do NOT speak gRPC to Flower from
the frontend (per constraint: "Frontend talks to backend ONLY via the
Flask API").
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Callable, Optional

log = logging.getLogger(__name__)


class RoundTail:
    def __init__(
        self,
        path: str | Path,
        on_record: Callable[[dict], None],
        *,
        poll_interval: float = 0.5,
    ):
        self.path = Path(path)
        self._on_record = on_record
        self._poll_interval = poll_interval
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._run, name="round-tail", daemon=True,
        )
        self._thread.start()
        log.info("RoundTail: watching %s", self.path)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    # ----------------------------------------------------------------
    def _run(self) -> None:
        offset = 0
        # Re-process any already-written records once at startup (gives the
        # API a warm history after a crash / restart).
        while not self._stop.is_set():
            try:
                if not self.path.exists():
                    time.sleep(self._poll_interval)
                    continue

                size = self.path.stat().st_size
                if size < offset:   # file rotated / truncated
                    offset = 0

                if size > offset:
                    with open(self.path, "r", encoding="utf-8") as f:
                        f.seek(offset)
                        for line in f:
                            line = line.strip()
                            if not line:
                                continue
                            try:
                                record = json.loads(line)
                            except json.JSONDecodeError:
                                log.warning("Skipping malformed line in %s", self.path)
                                continue
                            try:
                                self._on_record(record)
                            except Exception as exc:  # noqa: BLE001
                                log.exception("on_record raised: %s", exc)
                        offset = f.tell()

                time.sleep(self._poll_interval)
            except Exception as exc:  # noqa: BLE001
                log.exception("RoundTail loop error: %s", exc)
                time.sleep(self._poll_interval)
