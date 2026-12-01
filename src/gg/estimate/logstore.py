"""Append-only JSONL store, safe for concurrent writers (threads and processes)."""

from __future__ import annotations

import fcntl
import json
import logging
import os
import threading
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Generic, TypeVar

from pydantic import BaseModel, ValidationError

from gg.estimate.records import SCHEMA_VERSION, GameRecord

log = logging.getLogger(__name__)
M = TypeVar("M", bound=BaseModel)


def _missing_final_newline(path: Path) -> bool:
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        if f.tell() == 0:
            return False
        f.seek(-1, os.SEEK_END)
        return f.read(1) != b"\n"


class _TruncatedLine(Exception):
    pass


class LogFormatError(ValueError):
    """A line in the store is not a valid record (other than a truncated last line)."""


class JsonlStore(Generic[M]):
    """``append`` takes an exclusive ``fcntl`` lock and fsyncs each batch; ``read`` validates
    every line. A partial line left by a killed writer (not valid JSON) is skipped with a
    warning; the next ``append`` seals it off with a newline first. Lines that are valid JSON
    but an invalid record, or have an unknown ``schema_version``, raise LogFormatError.

    ``load()``/``index()`` cache parsed records and only parse bytes appended since the last
    call, so frequent rebuilds (one per double-oracle step) stay cheap.
    """

    def __init__(self, path: str | Path, model: type[M] = GameRecord) -> None:  # type: ignore[assignment]
        self.path = Path(path)
        self.model = model
        self._lock = threading.Lock()
        self._records: list[M] = []
        self._offset = 0
        self._inode: int | None = None

    # -- writing --------------------------------------------------------------------------

    def append(self, records: Iterable[M]) -> int:
        lines = []
        for rec in records:
            if not isinstance(rec, self.model):
                raise TypeError(f"expected {self.model.__name__}, got {type(rec).__name__}")
            lines.append(rec.model_dump_json() + "\n")
        if not lines:
            return 0
        payload = "".join(lines).encode()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, open(self.path, "ab") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                if _missing_final_newline(self.path):  # a writer died mid-line: seal it off
                    f.write(b"\n")
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        return len(lines)

    # -- reading --------------------------------------------------------------------------

    def _parse(self, line: str, lineno: int) -> M:
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            raise _TruncatedLine from exc
        version = data.get("schema_version") if isinstance(data, dict) else None
        expected = getattr(self.model.model_fields.get("schema_version"), "default", None)
        if expected is not None and version != expected:
            raise LogFormatError(
                f"{self.path}:{lineno}: unknown schema_version {version!r} (expected {expected})"
            )
        try:
            return self.model.model_validate(data)
        except ValidationError as exc:
            raise LogFormatError(f"{self.path}:{lineno}: invalid record: {exc}") from exc

    def _iter_from(self, offset: int) -> Iterator[tuple[M, int]]:
        """Yield (record, end_offset) for complete lines after ``offset``."""
        with open(self.path, "rb") as f:
            f.seek(offset)
            data = f.read()
        pos = 0
        lineno = 0
        while pos < len(data):
            nl = data.find(b"\n", pos)
            lineno += 1
            if nl < 0:  # final line without newline: maybe a writer is mid-line or died
                tail = data[pos:].decode(errors="replace")
                try:
                    rec = self._parse(tail, lineno)
                except _TruncatedLine:
                    log.warning(
                        "%s: skipping truncated final line (%d bytes)", self.path, len(tail)
                    )
                    return
                yield rec, offset + len(data)
                return
            line = data[pos:nl].decode(errors="replace")
            pos = nl + 1
            if not line.strip():
                continue
            try:
                yield self._parse(line, lineno), offset + pos
            except _TruncatedLine:  # a sealed-off partial write from a killed writer
                log.warning("%s:%d: skipping a partial (non-JSON) line", self.path, lineno)

    def read(self) -> Iterator[M]:
        """Fresh pass over the whole file."""
        if not self.path.exists():
            return
        for rec, _ in self._iter_from(0):
            yield rec

    def load(self) -> list[M]:
        """All records, parsing only what was appended since the previous call."""
        if not self.path.exists():
            return []
        st = self.path.stat()
        if self._inode != st.st_ino or st.st_size < self._offset:  # replaced or truncated
            self._records, self._offset, self._inode = [], 0, st.st_ino
        if st.st_size > self._offset:
            for rec, end in self._iter_from(self._offset):
                self._records.append(rec)
                self._offset = end
        return list(self._records)

    def index(self) -> dict[str, list[M]]:
        """``{game_id: [records...]}`` in file order (error retries are kept)."""
        out: dict[str, list[M]] = {}
        for rec in self.load():
            out.setdefault(rec.game_id, []).append(rec)  # type: ignore[attr-defined]
        return out

    def __len__(self) -> int:
        return len(self.load())


__all__ = ["SCHEMA_VERSION", "JsonlStore", "LogFormatError"]
