"""Disk spool that keeps long simulation histories out of RAM.

Old timeline records and buffer-history entries are appended as gzip
compressed JSON lines to a temporary file. The GUI keeps a bounded recent
window in memory; exports read the spool back so they stay complete.
"""

from __future__ import annotations

import gzip
import json
import os
import tempfile
import threading
from typing import Any, Iterable, Iterator


class HistorySpool:
    """Append-only, multi-member gzip JSONL file in the temp directory."""

    def __init__(self, prefix: str) -> None:
        self.prefix = prefix
        self.path: str | None = None
        self.count = 0
        self._lock = threading.Lock()

    def append(self, items: Iterable[Any]) -> int:
        lines = [json.dumps(item, ensure_ascii=False, default=str) for item in items]
        if not lines:
            return 0
        with self._lock:
            if self.path is None:
                handle, self.path = tempfile.mkstemp(prefix=f"actr_{self.prefix}_", suffix=".jsonl.gz")
                os.close(handle)
            # Each append writes one gzip member; gzip.open reads them all.
            with gzip.open(self.path, "at", encoding="utf-8", compresslevel=3) as stream:
                stream.write("\n".join(lines))
                stream.write("\n")
            self.count += len(lines)
        return len(lines)

    def __iter__(self) -> Iterator[Any]:
        if self.path is None or not os.path.exists(self.path):
            return
        with gzip.open(self.path, "rt", encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)

    def clear(self) -> None:
        with self._lock:
            if self.path is not None:
                try:
                    os.remove(self.path)
                except OSError:
                    pass
            self.path = None
            self.count = 0

    def __del__(self) -> None:  # pragma: no cover - best effort cleanup
        try:
            self.clear()
        except Exception:
            pass
