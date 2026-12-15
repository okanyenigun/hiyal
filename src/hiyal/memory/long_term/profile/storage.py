"""Profile storages: they keep each owner's profile versions, in the order they were made."""

import asyncio
import json
import sqlite3
import threading
from abc import ABC, abstractmethod
from pathlib import Path
from .version import ProfileVersion
from ....utility import Checks


class BaseProfileStorage(ABC):
    """Keeps profile versions per owner, oldest first. Versions are only added: the latest is the profile.

    Every method has an ``_async`` twin, run in a worker thread by default.
    """

    @abstractmethod
    def save(self, version: ProfileVersion) -> None:
        """Add ``version`` after the owner's others."""

    @abstractmethod
    def history(self, owner_id: str) -> list[ProfileVersion]:
        """Every version of the owner's profile, oldest first; none before the first."""

    @abstractmethod
    def clear(self, owner_id: str) -> None:
        """Delete every version of the owner's profile."""

    def latest(self, owner_id: str) -> ProfileVersion | None:
        """The owner's current version; ``None`` before the first. By default, the last of ``history``."""
        versions = self.history(owner_id)
        return versions[-1] if versions else None

    async def save_async(self, version: ProfileVersion) -> None:
        """``save``, in a worker thread by default."""
        await asyncio.to_thread(self.save, version)

    async def history_async(self, owner_id: str) -> list[ProfileVersion]:
        """``history``, in a worker thread by default."""
        return await asyncio.to_thread(self.history, owner_id)

    async def latest_async(self, owner_id: str) -> ProfileVersion | None:
        """``latest``, in a worker thread by default."""
        return await asyncio.to_thread(self.latest, owner_id)

    async def clear_async(self, owner_id: str) -> None:
        """``clear``, in a worker thread by default."""
        await asyncio.to_thread(self.clear, owner_id)


class InMemoryProfileStorage(BaseProfileStorage):
    """Keeps the versions in memory; lost when the process ends."""

    def __init__(self) -> None:
        self._owners: dict[str, list[ProfileVersion]] = {}

    def save(self, version: ProfileVersion) -> None:
        self._owners.setdefault(version.owner_id, []).append(
            version.model_copy(deep=True)
        )

    def history(self, owner_id: str) -> list[ProfileVersion]:
        Checks.non_empty_string(owner_id, "owner_id")
        return [
            version.model_copy(deep=True) for version in self._owners.get(owner_id, [])
        ]

    def clear(self, owner_id: str) -> None:
        self._owners.pop(Checks.non_empty_string(owner_id, "owner_id"), None)


class FileProfileStorage(BaseProfileStorage):
    """Keeps the versions in a JSON Lines file, one version per line; many owners in one file.

    Saving appends a line; clearing an owner rewrites the file. One storage
    object should be the only writer of its file.
    """

    def __init__(self, path: str | Path) -> None:
        """Use the file at ``path``; it and its folders are made on the first save."""
        self.path = Path(path)
        self._lock = threading.Lock()

    def save(self, version: ProfileVersion) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as file:
                file.write(version.model_dump_json() + "\n")

    def history(self, owner_id: str) -> list[ProfileVersion]:
        Checks.non_empty_string(owner_id, "owner_id")
        with self._lock:
            return [v for v in self._read() if v.owner_id == owner_id]

    def clear(self, owner_id: str) -> None:
        Checks.non_empty_string(owner_id, "owner_id")
        with self._lock:
            kept = [v for v in self._read() if v.owner_id != owner_id]
            temporary = self.path.with_name(self.path.name + ".tmp")
            temporary.write_text(
                "".join(v.model_dump_json() + "\n" for v in kept), encoding="utf-8"
            )
            temporary.replace(self.path)

    def _read(self) -> list[ProfileVersion]:
        """Every version in the file, in order."""
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [
            ProfileVersion.model_validate(json.loads(line))
            for line in lines
            if line.strip()
        ]


class SQLiteProfileStorage(BaseProfileStorage):
    """Keeps the versions in a ``memory_profiles`` table of a SQLite file, which can be the memories' file."""

    def __init__(self, path: str | Path) -> None:
        """Use the database at ``path``; it, its folders and its table are made if missing."""
        self.path = path if path == ":memory:" else Path(path)
        if isinstance(self.path, Path):
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(self.path, check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock, self._connection:
            self._connection.executescript(
                "CREATE TABLE IF NOT EXISTS memory_profiles ("
                "position INTEGER PRIMARY KEY AUTOINCREMENT, owner_id TEXT NOT NULL, version TEXT NOT NULL);"
                "CREATE INDEX IF NOT EXISTS memory_profiles_by_owner ON memory_profiles (owner_id, position);"
            )

    def save(self, version: ProfileVersion) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                "INSERT INTO memory_profiles (owner_id, version) VALUES (?, ?)",
                (version.owner_id, version.model_dump_json()),
            )

    def history(self, owner_id: str) -> list[ProfileVersion]:
        return self._select(owner_id, "ORDER BY position")

    def latest(self, owner_id: str) -> ProfileVersion | None:
        found = self._select(owner_id, "ORDER BY position DESC LIMIT 1")
        return found[0] if found else None

    def clear(self, owner_id: str) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                "DELETE FROM memory_profiles WHERE owner_id = ?",
                (Checks.non_empty_string(owner_id, "owner_id"),),
            )

    def close(self) -> None:
        """Close the connection; the storage cannot be used afterwards."""
        with self._lock:
            self._connection.close()

    def _select(self, owner_id: str, order: str) -> list[ProfileVersion]:
        """The owner's versions, in ``order``."""
        with self._lock:
            rows = self._connection.execute(
                f"SELECT version FROM memory_profiles WHERE owner_id = ? {order}",
                (Checks.non_empty_string(owner_id, "owner_id"),),
            ).fetchall()
        return [ProfileVersion.model_validate_json(data) for (data,) in rows]
