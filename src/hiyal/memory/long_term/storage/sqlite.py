"""Storage that keeps memory items in a SQLite database, so they survive the process."""

import sqlite3
import threading
import time
from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import Literal
from .base import BaseStorage, PinnedFilter
from ..schemas import MemoryItem, MemoryKind
from ..words import Words
from ....utility import Checks


_SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_items (
    position   INTEGER PRIMARY KEY AUTOINCREMENT,
    owner_id   TEXT    NOT NULL,
    id         TEXT    NOT NULL,
    kind       TEXT    NOT NULL,
    pinned     INTEGER NOT NULL,
    expires_on TEXT,
    created_at REAL    NOT NULL,
    ended      INTEGER NOT NULL,
    item       TEXT    NOT NULL,
    UNIQUE (owner_id, id)
);
CREATE INDEX IF NOT EXISTS memory_items_by_owner ON memory_items (owner_id, position);
CREATE INDEX IF NOT EXISTS memory_items_by_time ON memory_items (owner_id, created_at);
CREATE INDEX IF NOT EXISTS memory_items_pinned ON memory_items (owner_id, position) WHERE pinned = 1;
CREATE TABLE IF NOT EXISTS memory_reads (
    owner_id TEXT NOT NULL,
    key      TEXT NOT NULL,
    read_at  REAL NOT NULL,
    PRIMARY KEY (owner_id, key)
) WITHOUT ROWID;
"""

# How FTS5 cuts the indexed text: into three-letter pieces, or at spaces.
_TOKENIZERS = {"trigram": "trigram", "words": "unicode61 remove_diacritics 0"}

# The settings the word index was built with; a change rebuilds it.
_SETTINGS = (
    "CREATE TABLE IF NOT EXISTS memory_settings (key TEXT PRIMARY KEY, value TEXT)"
)

# The columns reads filter on, besides the owner and the ID.
_COLUMNS = ("kind", "pinned", "expires_on", "created_at", "ended")


class SQLiteStorage(BaseStorage):
    """Keeps memory items in a SQLite database at ``path``, using Python's built-in ``sqlite3``.

    One row per item in a ``memory_items`` table: ``position`` keeps the
    order, ``item`` holds its JSON, and the owner, ID, kind, pinned flag,
    expiry day and creation time are columns of their own, so ``items``
    filters and sorts in the database. ``UNIQUE (owner_id, id)`` keeps each
    ID once per owner. The read log is a ``memory_reads`` table, one row per
    owner and key, with the time it was read.

    **Word search.** ``search`` uses SQLite's full-text index (FTS5), so it
    stays fast with millions of items. Each item's content is indexed in a
    ``memory_search`` table, in the same transaction as the item, as its
    words in lower case (see ``Words``). The index cuts them by
    ``tokenizer``:

    - ``"trigram"`` (the default): three-letter pieces, so a word matches
      inside a longer one, in any language: "toplantı" finds "toplantıda".
      Query words shorter than three letters are not searched.
    - ``"words"``: whole words only.

    Ranking is BM25, counted over every owner's items. The index remembers
    the ``tokenizer`` and ``language`` it was built with; opening the file
    with others rebuilds it, which reads every item once.

    The storage keeps one connection open for its lifetime; ``close()`` ends
    it. Any thread may use the connection, one call at a time (a lock), so
    the async twins inherited from ``BaseStorage`` run each call in a
    worker thread without blocking the event loop.
    """

    def __init__(
        self,
        path: str | Path,
        batch_size: int = 500,
        *,
        language: str | None = None,
        tokenizer: Literal["trigram", "words"] = "trigram",
    ) -> None:
        """Use the database at ``path``; it, its folders and its table are created if missing.

        ``":memory:"`` gives a temporary database, lost when the storage is
        closed. ``batch_size`` is the most IDs one ``get`` query asks for
        (SQLite limits the parameters of a query). ``language`` is the
        memories' language (see ``Words``), and ``tokenizer`` how the word
        index cuts them (see the class).

        Raises ``ValueError`` for a ``batch_size`` that is not a positive
        integer, an unknown ``language`` or ``tokenizer``, or a SQLite
        without FTS5.
        """
        self.batch_size = Checks.positive_int(batch_size, "batch_size")
        if tokenizer not in _TOKENIZERS:
            raise ValueError(
                f"tokenizer must be one of {', '.join(_TOKENIZERS)}, got {tokenizer!r}"
            )
        self.tokenizer = tokenizer
        self.words = Words(language)
        self.path = path if path == ":memory:" else Path(path)
        if isinstance(self.path, Path):
            self.path.parent.mkdir(parents=True, exist_ok=True)
        # Shared by the threads the async twins run in; the lock lets one call use it at a time.
        # Reentrant, as add() calls get() while holding it.
        self._connection = sqlite3.connect(self.path, check_same_thread=False)
        self._lock = threading.RLock()
        self._opened()
        self._check_schema()
        with self._lock, self._connection:
            self._connection.executescript(_SCHEMA)
        self._prepare_index()

    def add(self, item: MemoryItem) -> bool:
        prepared = self._prepare(item)
        with self._lock:
            try:
                with self._connection:
                    cursor = self._connection.execute(
                        "INSERT INTO memory_items (owner_id, id, kind, pinned, expires_on, created_at, ended, item) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (item.owner_id, item.id_, *self._row(item)),
                    )
                    self._index(cursor.lastrowid, item, prepared, new=True)
            except sqlite3.IntegrityError:  # the ID is stored already
                (stored,) = self.get(item.owner_id, [item.id_])
                return self._repeat(item, stored)
            return True

    def get(self, owner_id: str, item_ids: list[str]) -> list[MemoryItem]:
        Checks.non_empty_string(owner_id, "owner_id")
        unique = list(dict.fromkeys(item_ids))
        found: dict[str, MemoryItem] = {}
        for start in range(0, len(unique), self.batch_size):
            batch = unique[start : start + self.batch_size]
            with self._lock:
                rows = self._connection.execute(
                    f"SELECT item FROM memory_items WHERE owner_id = ? AND id IN ({', '.join('?' * len(batch))})",
                    (owner_id, *batch),
                ).fetchall()
            for (data,) in rows:
                item = MemoryItem.model_validate_json(data)
                found[item.id_] = item
        self._missing(owner_id, item_ids, set(found))
        return [found[item_id] for item_id in item_ids]

    def items(
        self,
        owner_id: str,
        *,
        kinds: Iterable[MemoryKind | str] | None = None,
        pinned: PinnedFilter | None = None,
        unexpired_on: date | None = None,
        current: bool | None = None,
        newest_first: bool = False,
        limit: int | None = None,
    ) -> list[MemoryItem]:
        filters = self._filters(
            kinds, pinned, unexpired_on, newest_first, limit, current
        )
        where, parameters = self._where(owner_id, filters)
        query = [f"SELECT item FROM memory_items WHERE {where}"]
        query.append(
            "ORDER BY created_at DESC, position"
            if newest_first
            else "ORDER BY position"
        )
        if limit is not None:
            query.append("LIMIT ?")
            parameters.append(limit)
        with self._lock:
            rows = self._connection.execute(" ".join(query), parameters).fetchall()
        return [MemoryItem.model_validate_json(data) for (data,) in rows]

    def search(
        self,
        owner_id: str,
        query: str,
        *,
        limit: int = 10,
        kinds: Iterable[MemoryKind | str] | None = None,
        pinned: PinnedFilter | None = None,
        unexpired_on: date | None = None,
        current: bool | None = None,
    ) -> list[MemoryItem]:
        filters = self._search_filters(
            query, limit, kinds, pinned, unexpired_on, current
        )
        terms = list(dict.fromkeys(self.words.terms(query)))
        if self.tokenizer == "trigram":  # a trigram index cannot find fewer letters
            terms = [term for term in terms if len(term) >= 3]
        if not terms:
            return []
        # Words hold only letters, digits and "_", so quoting each is enough.
        match = " OR ".join(f'"{term}"' for term in terms)
        where, parameters = self._where(owner_id, filters, table="memory_items.")
        with self._lock:
            rows = self._connection.execute(
                "SELECT memory_items.item FROM memory_search "
                "JOIN memory_items ON memory_items.position = memory_search.rowid "
                f"WHERE memory_search MATCH ? AND {where} "
                "ORDER BY bm25(memory_search), memory_items.position LIMIT ?",
                [match, *parameters, limit],
            ).fetchall()
        return [MemoryItem.model_validate_json(data) for (data,) in rows]

    def _all(self, owner_id: str) -> list[MemoryItem]:
        return self.items(owner_id)

    def update(self, item: MemoryItem) -> None:
        prepared = self._prepare(item)
        with self._lock, self._connection:
            cursor = self._connection.execute(
                "UPDATE memory_items SET kind = ?, pinned = ?, expires_on = ?, created_at = ?, ended = ?, item = ? "
                "WHERE owner_id = ? AND id = ?",
                (*self._row(item), item.owner_id, item.id_),
            )
            if cursor.rowcount:
                (position,) = self._connection.execute(
                    "SELECT position FROM memory_items WHERE owner_id = ? AND id = ?",
                    (item.owner_id, item.id_),
                ).fetchone()
                self._index(position, item, prepared, new=False)
        if cursor.rowcount == 0:
            self._missing(item.owner_id, [item.id_], set())

    def remove(self, owner_id: str, item_id: str) -> None:
        with self._lock, self._connection:
            self._unindex(
                "SELECT position FROM memory_items WHERE owner_id = ? AND id = ?",
                (owner_id, item_id),
            )
            cursor = self._connection.execute(
                "DELETE FROM memory_items WHERE owner_id = ? AND id = ?",
                (Checks.non_empty_string(owner_id, "owner_id"), item_id),
            )
        if cursor.rowcount == 0:
            self._missing(owner_id, [item_id], set())

    def clear(self, owner_id: str) -> None:
        with self._lock, self._connection:
            self._unindex(
                "SELECT position FROM memory_items WHERE owner_id = ?",
                (Checks.non_empty_string(owner_id, "owner_id"),),
            )
            self._connection.execute(
                "DELETE FROM memory_items WHERE owner_id = ?",
                (Checks.non_empty_string(owner_id, "owner_id"),),
            )
            self._connection.execute(
                "DELETE FROM memory_reads WHERE owner_id = ?", (owner_id,)
            )

    def unread(self, owner_id: str, keys: list[str]) -> list[str]:
        keys = self._keys(owner_id, keys)
        read: set[str] = set()
        for start in range(0, len(keys), self.batch_size):
            batch = keys[start : start + self.batch_size]
            with self._lock:
                rows = self._connection.execute(
                    f"SELECT key FROM memory_reads WHERE owner_id = ? AND key IN ({', '.join('?' * len(batch))})",
                    (owner_id, *batch),
                ).fetchall()
            read.update(key for (key,) in rows)
        return [key for key in keys if key not in read]

    def mark_read(self, owner_id: str, keys: list[str]) -> None:
        keys = self._keys(owner_id, keys)
        now = time.time()
        with self._lock, self._connection:
            self._connection.executemany(
                "INSERT OR IGNORE INTO memory_reads (owner_id, key, read_at) VALUES (?, ?, ?)",
                [(owner_id, key, now) for key in keys],
            )

    @staticmethod
    def _where(owner_id: str, filters: dict, table: str = "") -> tuple[str, list]:
        """The SQL condition and parameters for the owner and the filters of ``items``; ``table`` prefixes the columns."""
        conditions = [f"{table}owner_id = ?"]
        parameters: list = [Checks.non_empty_string(owner_id, "owner_id")]
        if filters["kinds"] is not None:
            kinds = sorted(kind.value for kind in filters["kinds"])
            conditions.append(f"{table}kind IN ({', '.join('?' * len(kinds))})")
            parameters += kinds
        if filters["pinned"] is not None:
            conditions.append(f"{table}pinned = ?")
            parameters.append(int(filters["pinned"] == "only"))
        if filters["unexpired_on"] is not None:
            conditions.append(f"({table}expires_on IS NULL OR {table}expires_on >= ?)")
            parameters.append(filters["unexpired_on"].isoformat())
        if filters["current"] is not None:
            conditions.append(f"{table}ended = ?")
            parameters.append(int(not filters["current"]))
        return " AND ".join(conditions), parameters

    # ------------------------------------------------------------------ indexes

    def _opened(self) -> None:
        """Run once the connection is open, before any table is made; a subclass loads extensions here."""

    def _prepare(self, item: MemoryItem) -> object:
        """Work done before an ``item`` is written, outside the lock (e.g. embedding it); passed to ``_index``."""
        return None

    def _index(
        self, position: int, item: MemoryItem, prepared: object, *, new: bool
    ) -> None:
        """Index the ``item`` at ``position``, inside the write's transaction; ``new`` for an add, else an update."""
        if new:
            self._connection.execute(
                "INSERT INTO memory_search (rowid, content) VALUES (?, ?)",
                (position, self._indexed(item.content)),
            )
        else:
            self._connection.execute(
                "UPDATE memory_search SET content = ? WHERE rowid = ?",
                (self._indexed(item.content), position),
            )

    def _unindex(self, positions: str, parameters: tuple) -> None:
        """Remove from the indexes the items at the ``positions`` this query selects, inside the delete's transaction."""
        self._connection.execute(
            f"DELETE FROM memory_search WHERE rowid IN ({positions})", parameters
        )

    def _indexed(self, content: str) -> str:
        """What the word index holds for ``content``: its words, in lower case, one space apart."""
        return " ".join(self.words.tokens(content))

    def _prepare_index(self) -> None:
        """Make the word index, or rebuild it when it was built with another ``tokenizer`` or ``language``."""
        wanted = {"tokenizer": self.tokenizer, "language": self.words.language or ""}
        with self._lock, self._connection:
            self._connection.execute(_SETTINGS)
            built = dict(
                self._connection.execute(
                    "SELECT key, value FROM memory_settings WHERE key IN ('tokenizer', 'language')"
                )
            )
            exists = self._connection.execute(
                "SELECT 1 FROM sqlite_master WHERE name = 'memory_search'"
            ).fetchone()
            if exists and built == wanted:
                return
            self._connection.execute("DROP TABLE IF EXISTS memory_search")
            try:
                self._connection.execute(
                    "CREATE VIRTUAL TABLE memory_search USING fts5("
                    f"content, tokenize='{_TOKENIZERS[self.tokenizer]}')"
                )
            except sqlite3.OperationalError as error:
                raise ValueError(
                    f"this SQLite cannot make a word index (FTS5): {error}"
                ) from error
            rows = self._connection.execute("SELECT position, item FROM memory_items")
            self._connection.executemany(
                "INSERT INTO memory_search (rowid, content) VALUES (?, ?)",
                (
                    (
                        position,
                        self._indexed(MemoryItem.model_validate_json(data).content),
                    )
                    for position, data in rows
                ),
            )
            self._connection.execute(
                "DELETE FROM memory_settings WHERE key IN ('tokenizer', 'language')"
            )
            self._connection.executemany(
                "INSERT INTO memory_settings (key, value) VALUES (?, ?)", wanted.items()
            )

    @staticmethod
    def _row(item: MemoryItem) -> tuple:
        """The item's columns besides the owner and the ID: kind, pinned, expiry day, creation time, ended and JSON.

        Days are ISO text, which sorts like the dates; the time is a UTC
        timestamp, whatever the item's time zone.
        """
        return (
            item.kind.value,
            int(item.pinned),
            None if item.expires_on is None else item.expires_on.isoformat(),
            item.created_at.timestamp(),
            int(not item.is_current),
            item.model_dump_json(),
        )

    def _check_schema(self) -> None:
        """Raise ``ValueError`` for a database made by an older version, whose table lacks columns."""
        with self._lock:
            columns = {
                row[1]
                for row in self._connection.execute("PRAGMA table_info(memory_items)")
            }
        missing = [column for column in _COLUMNS if column not in columns]
        if columns and missing:  # no columns: there is no table yet
            self._connection.close()
            raise ValueError(
                f"{self.path} was made by an older version of this storage (it has no "
                f"{', '.join(missing)} columns); delete it, or use another path"
            )

    def close(self) -> None:
        """Close the database connection; the storage cannot be used afterwards."""
        with self._lock:
            self._connection.close()
