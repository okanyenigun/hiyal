"""Storage that keeps memory items in a file, so they survive the process."""

import json
import os
import threading
import time
from pathlib import Path
from typing import Any
from .base import BaseStorage
from .formats import FORMATS, FileFormat
from ..schemas import MemoryItem
from ..words import Words
from ....utility import Checks


class FileStorage(BaseStorage):
    """Keeps memory items in a file at ``path``, in a format chosen by its extension.

    - ``.jsonl``: one JSON record per line.
    - ``.txt``: each item as readable text, followed by its record.
    - ``.md``: each item as a Markdown section, with its record hidden in a comment.

    One file can hold many owners. Adding an item appends to the file;
    updating or removing one, or clearing an owner,
    rewrites it. A file has no index, so every read
    goes through the whole file, but only the items asked for are rebuilt.

    The file is for reading, not for editing by hand: only the records are
    read back, and a rewrite replaces everything else.

    The read log is kept in a second file next to it, one JSON line per key:
    ``memory.md`` has ``memory.reads.jsonl``.

    To keep IDs unique without reading the file on every add, the IDs are
    read once, on first use, and kept up to date. So one storage object
    should be the only writer of its file. Its calls take turns (a lock),
    so the async twins inherited from ``BaseStorage`` can run them in
    worker threads, even several at once.
    """

    def __init__(
        self, path: str | Path, exist_ok: bool = False, *, language: str | None = None
    ) -> None:
        """Use the file at ``path``; it and its folders are created on the first write.

        By default the file and its read log must not exist yet, so an
        existing file is never written to by accident: ``FileExistsError`` is
        raised. Pass ``exist_ok=True`` to continue them, e.g. after a restart.
        ``language`` is the memories' language, for ``search`` (see ``Words``).
        Raises ``ValueError`` for an extension other than ``.jsonl``,
        ``.txt`` or ``.md``.
        """
        self.path = Path(path)
        self.words = Words(language)
        suffix = self.path.suffix.lower()
        if suffix not in FORMATS:
            raise ValueError(
                f"unsupported file extension {suffix!r}; use {', '.join(FORMATS)}"
            )
        self.reads_path = self.path.with_name(self.path.stem + ".reads.jsonl")
        for existing in (self.path, self.reads_path):
            if existing.exists() and not exist_ok:
                raise FileExistsError(
                    f"{existing} already exists; pass exist_ok=True to continue it"
                )
        self.format: FileFormat = FORMATS[suffix]
        # The IDs stored in the file, per owner; read on first use (see _known).
        self._ids: dict[str, set[str]] | None = None
        # The read log, per owner; read on first use (see _read_log).
        self._reads: dict[str, set[str]] | None = None
        # One call at a time, as the async twins run calls in worker threads.
        # Reentrant, as add() calls get().
        self._lock = threading.RLock()

    def add(self, item: MemoryItem) -> bool:
        with self._lock:
            ids = self._known().setdefault(item.owner_id, set())
            if item.id_ in ids:
                (stored,) = self.get(item.owner_id, [item.id_])
                return self._repeat(item, stored)
            block = self.format.block(item)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as file:
                file.write(block)
            ids.add(item.id_)
            return True

    def get(self, owner_id: str, item_ids: list[str]) -> list[MemoryItem]:
        with self._lock:
            wanted = set(item_ids)
            found = {
                data["id_"]: data
                for data in self._owned(owner_id)
                if data["id_"] in wanted
            }
            self._missing(owner_id, item_ids, set(found))
            return [MemoryItem.model_validate(found[item_id]) for item_id in item_ids]

    def _all(self, owner_id: str) -> list[MemoryItem]:
        with self._lock:
            return [MemoryItem.model_validate(data) for data in self._owned(owner_id)]

    def update(self, item: MemoryItem) -> None:
        with self._lock:
            records = self._records()
            position = self._position(records, item.owner_id, item.id_)
            records[position] = item.model_dump(mode="json")
            self._write(records)

    def remove(self, owner_id: str, item_id: str) -> None:
        with self._lock:
            Checks.non_empty_string(owner_id, "owner_id")
            records = self._records()
            del records[self._position(records, owner_id, item_id)]
            self._write(records)
            self._known()[owner_id].discard(item_id)

    def clear(self, owner_id: str) -> None:
        with self._lock:
            Checks.non_empty_string(owner_id, "owner_id")
            records = self._records()
            kept = [data for data in records if data["owner_id"] != owner_id]
            if len(kept) < len(records):
                self._write(kept)
            self._known().pop(owner_id, None)
            if self._read_log().pop(owner_id, None):
                self._drop_reads(owner_id)

    def unread(self, owner_id: str, keys: list[str]) -> list[str]:
        keys = self._keys(owner_id, keys)
        with self._lock:
            read = self._read_log().get(owner_id, set())
            return [key for key in keys if key not in read]

    def mark_read(self, owner_id: str, keys: list[str]) -> None:
        keys = self._keys(owner_id, keys)
        with self._lock:
            read = self._read_log().setdefault(owner_id, set())
            new = [key for key in keys if key not in read]
            if not new:
                return
            now = time.time()
            self.reads_path.parent.mkdir(parents=True, exist_ok=True)
            with self.reads_path.open("a", encoding="utf-8") as file:
                file.writelines(self._read_line(owner_id, key, now) for key in new)
            read.update(new)

    def _position(
        self, records: list[dict[str, Any]], owner_id: str, item_id: str
    ) -> int:
        """Where the owner's item is in ``records``; raises ``ValueError`` if it is not there."""
        for position, data in enumerate(records):
            if data["owner_id"] == owner_id and data["id_"] == item_id:
                return position
        self._missing(owner_id, [item_id], set())

    def _owned(self, owner_id: str) -> list[dict[str, Any]]:
        """The owner's records, in file order."""
        Checks.non_empty_string(owner_id, "owner_id")
        return [data for data in self._records() if data["owner_id"] == owner_id]

    def _known(self) -> dict[str, set[str]]:
        """The IDs stored in the file, per owner: read once, then kept up to date by every change."""
        if self._ids is None:
            self._ids = {}
            for data in self._records():
                self._ids.setdefault(data["owner_id"], set()).add(data["id_"])
        return self._ids

    def _read_log(self) -> dict[str, set[str]]:
        """The read log, per owner: read from its file once, then kept up to date by every change."""
        if self._reads is None:
            self._reads = {}
            if self.reads_path.exists():
                for line in self.reads_path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        data = json.loads(line)
                        self._reads.setdefault(data["owner_id"], set()).add(data["key"])
        return self._reads

    def _drop_reads(self, owner_id: str) -> None:
        """Rewrite the read log's file without the owner's lines, in one step."""
        kept = [
            line
            for line in self.reads_path.read_text(encoding="utf-8").splitlines(True)
            if line.strip() and json.loads(line)["owner_id"] != owner_id
        ]
        temporary = self.reads_path.with_name(self.reads_path.name + ".tmp")
        temporary.write_text("".join(kept), encoding="utf-8")
        os.replace(temporary, self.reads_path)

    @staticmethod
    def _read_line(owner_id: str, key: str, read_at: float) -> str:
        """One line of the read log's file."""
        return (
            json.dumps(
                {"owner_id": owner_id, "key": key, "read_at": read_at},
                ensure_ascii=False,
            )
            + "\n"
        )

    def _records(self) -> list[dict[str, Any]]:
        """Every item's JSON in the file, in file order, nothing rebuilt."""
        if not self.path.exists():
            return []
        return self.format.records(self.path.read_text(encoding="utf-8"))

    def _write(self, records: list[dict[str, Any]]) -> None:
        """Replace the file's content in one step, so a crash cannot leave it half written."""
        temporary = self.path.with_name(self.path.name + ".tmp")
        with temporary.open("w", encoding="utf-8") as file:
            file.writelines(
                self.format.block(MemoryItem.model_validate(data)) for data in records
            )
        os.replace(temporary, self.path)
