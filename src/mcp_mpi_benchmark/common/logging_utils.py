"""Structured, rank-aware logging plus the raw JSONL result writer.

Log lines follow section 20::

    2026-08-21T10:12:31.102Z rank=1 query=cuda_003 event=tool_call_created duration_ms=18.2

No ``print()`` is used inside benchmark loops; everything goes through a
``logging`` handler that writes to stderr (so stdout stays clean for machine
consumption) and optionally to a per-rank file.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

_LOCK = threading.Lock()


class _UTCFormatter(logging.Formatter):
    def formatTime(self, record, datefmt=None):  # noqa: N802 (logging API)
        dt = datetime.fromtimestamp(record.created, tz=timezone.utc)
        return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt.microsecond // 1000:03d}Z"


def get_logger(name: str, rank: int = 0, *, level: str = "INFO",
               log_dir: Optional[str | Path] = None) -> logging.Logger:
    """Return a configured logger for ``name`` bound to ``rank``."""
    logger = logging.getLogger(f"{name}.rank{rank}")
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, str(level).upper(), logging.INFO))
    fmt = _UTCFormatter(f"%(asctime)s rank={rank} %(message)s")

    stream = logging.StreamHandler(sys.stderr)
    stream.setFormatter(fmt)
    logger.addHandler(stream)

    if log_dir:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(Path(log_dir) / f"rank{rank}.log", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    logger.propagate = False
    return logger


def log_event(logger: logging.Logger, event: str, *, query: str | None = None,
              request_id: str | None = None, duration_ms: float | None = None,
              level: int = logging.INFO, **fields: Any) -> None:
    """Emit one structured event line."""
    parts = []
    if request_id:
        parts.append(f"request_id={request_id}")
    if query:
        parts.append(f"query={query}")
    parts.append(f"event={event}")
    if duration_ms is not None:
        parts.append(f"duration_ms={duration_ms:.3f}")
    for key, value in fields.items():
        if value is None:
            continue
        if isinstance(value, float):
            parts.append(f"{key}={value:.3f}")
        else:
            parts.append(f"{key}={value}")
    logger.log(level, " ".join(parts))


class JsonlWriter:
    """Append-only JSONL sink for raw per-execution observations."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = None

    def __enter__(self) -> "JsonlWriter":
        self._fh = self.path.open("a", encoding="utf-8")
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def write(self, record: Mapping[str, Any]) -> None:
        line = json.dumps(record, separators=(",", ":"), default=str)
        with _LOCK:
            if self._fh is None:
                self._fh = self.path.open("a", encoding="utf-8")
            self._fh.write(line + "\n")
            self._fh.flush()
            os.fsync(self._fh.fileno())

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
