"""Storage that keeps memory items and their vectors in one SQLite database, with sqlite-vec."""

from collections.abc import Iterable
from datetime import date, datetime
from pathlib import Path
from typing import Literal
import sqlite_vec
from .base import PinnedFilter
from .sqlite import SQLiteStorage
from .vector import BaseVectorStorage
from ..schemas import MemoryItem, MemoryKind
from ....utility import Checks, Embed

# sqlite-vec's filter columns cannot be empty, so by default "never expires" is the last day there is.
_NEVER = date.max

# sqlite-vec returns at most this many nearest vectors per query.
_MOST = 4096


class SQLiteVectorStorage(SQLiteStorage, BaseVectorStorage):
    """A ``SQLiteStorage`` that also finds items by meaning, with the ``sqlite-vec`` extension.

    Words, filters and vectors live in one database file. Each item's vector
    is in a ``memory_vectors`` table, written in the same transaction as the
    item, with its owner, kind, pinned flag and expiry, so ``similar``
    filters while it searches.

    Vectors are compared one by one (cosine distance): about 0.2 s for
    200,000 memories of one owner, with 768 numbers each. For many more, use
    a vector database such as ``QdrantStorage``.

    The table is made at the first vector, with its length. Opening a file
    whose items have no vectors yet (e.g. one a ``SQLiteStorage`` made)
    embeds them, once. ``similar`` cannot return more than ``max_similar``
    items, which is as many as sqlite-vec returns (4096).

    The file remembers its ``never_expires`` day: opening it with another is
    refused, as ``unexpired_on`` would be wrong for the items already there.

    Needs a Python whose ``sqlite3`` can load extensions; some macOS builds
    cannot.
    """

    def __init__(
        self,
        path: str | Path,
        embed: Embed,
        *,
        embed_batch_size: int = 100,
        batch_size: int = 500,
        language: str | None = None,
        tokenizer: Literal["trigram", "words"] = "trigram",
        max_similar: int = _MOST,
        never_expires: date = _NEVER,
    ) -> None:
        """Use the database at ``path``, embedding with ``embed``; the other settings are ``SQLiteStorage``'s.

        ``max_similar`` is the most items ``similar`` returns; sqlite-vec
        refuses more than 4096. sqlite-vec's filter columns cannot be empty,
        so an item that never expires is kept as expiring on ``never_expires``
        (the last day there is by default); give a day after any date you
        will pass to ``unexpired_on``.

        Raises ``TypeError`` for an ``embed`` that cannot be called,
        ``ValueError`` for a bad setting, a ``never_expires`` other than the
        one the file was made with, or a Python that cannot load
        sqlite-vec, and whatever ``embed`` raises while embedding items
        that have no vector yet.
        """
        self._set_embed(embed, embed_batch_size)
        self.max_similar = Checks.positive_int(max_similar, "max_similar")
        if not isinstance(never_expires, date) or isinstance(never_expires, datetime):
            raise TypeError(
                f"never_expires must be a date, got {type(never_expires).__name__}"
            )
        self.never_expires = never_expires
        self._length: int | None = (
            None  # how many numbers a vector holds; None before the first
        )
        super().__init__(path, batch_size, language=language, tokenizer=tokenizer)
        self._prepare_vectors()

    def similar(
        self,
        owner_id: str,
        query: str,
        *,
        limit: int = 10,
        kinds: Iterable[MemoryKind | str] | None = None,
        pinned: PinnedFilter | None = None,
        unexpired_on: date | None = None,
        current: bool | None = None,
        min_similarity: float | None = None,
    ) -> list[MemoryItem]:
        filters = self._search_filters(
            query, limit, kinds, pinned, unexpired_on, current
        )
        min_similarity = self.check_similarity(min_similarity)
        # Cosine distance is 1 minus the similarity.
        max_distance = 2.0 if min_similarity is None else 1 - min_similarity
        if limit > self.max_similar:
            raise ValueError(
                f"limit can be at most {self.max_similar} here, got {limit}"
            )
        if not query.strip() or self._length is None:
            return []
        (vector,) = self._vectors([query])
        self._check_length(vector)
        conditions = ["embedding MATCH ?", "k = ?", "owner_id = ?"]
        parameters: list = [sqlite_vec.serialize_float32(vector), limit, owner_id]
        if filters["kinds"] is not None:
            kinds = sorted(kind.value for kind in filters["kinds"])
            conditions.append(f"kind IN ({', '.join('?' * len(kinds))})")
            parameters += kinds
        if pinned is not None:
            conditions.append("pinned = ?")
            parameters.append(int(pinned == "only"))
        if unexpired_on is not None:
            conditions.append("expires_on >= ?")
            parameters.append(unexpired_on.isoformat())
        if current is not None:
            conditions.append("ended = ?")
            parameters.append(int(not current))
        with self._lock:
            positions = [
                position
                for (position, distance) in self._connection.execute(
                    f"SELECT rowid, distance FROM memory_vectors WHERE {' AND '.join(conditions)} ORDER BY distance",
                    parameters,
                )
                if distance <= max_distance
            ]
            rows = (
                dict(
                    self._connection.execute(
                        f"SELECT position, item FROM memory_items WHERE position IN ({', '.join('?' * len(positions))})",
                        positions,
                    )
                )
                if positions
                else {}
            )
        return [
            MemoryItem.model_validate_json(rows[position]) for position in positions
        ]

    # ------------------------------------------------------------------ indexes

    def _opened(self) -> None:
        """Load sqlite-vec into the connection."""
        try:
            self._connection.enable_load_extension(True)
            sqlite_vec.load(self._connection)
            self._connection.enable_load_extension(False)
        except Exception as error:  # no enable_load_extension, or loading failed
            self._connection.close()
            raise ValueError(
                f"this Python's sqlite3 cannot load the sqlite-vec extension: {error}"
            ) from error

    def _prepare(self, item: MemoryItem) -> list[float]:
        (vector,) = self._vectors([item.content])
        self._check_length(vector)
        return vector

    def _index(
        self, position: int, item: MemoryItem, prepared: object, *, new: bool
    ) -> None:
        super()._index(position, item, prepared, new=new)
        self._make_table(len(prepared))
        values = self._values(item, prepared)
        if new:
            self._insert_vector(position, item, prepared)
        else:
            self._connection.execute(
                "UPDATE memory_vectors SET embedding = ?, kind = ?, pinned = ?, expires_on = ?, ended = ? "
                "WHERE rowid = ?",
                (*values, position),
            )

    def _unindex(self, positions: str, parameters: tuple) -> None:
        super()._unindex(positions, parameters)
        if self._length is not None:
            self._connection.execute(
                f"DELETE FROM memory_vectors WHERE rowid IN ({positions})", parameters
            )

    def _insert_vector(
        self, position: int, item: MemoryItem, vector: list[float]
    ) -> None:
        """Write the vector row of the ``item`` at ``position``; inside a transaction."""
        self._connection.execute(
            "INSERT INTO memory_vectors (rowid, owner_id, embedding, kind, pinned, expires_on, ended) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (position, item.owner_id, *self._values(item, vector)),
        )

    def _values(self, item: MemoryItem, vector: list[float]) -> tuple:
        """The vector row's values besides the position and owner: the vector, kind, pinned flag, expiry day and ended flag."""
        return (
            sqlite_vec.serialize_float32(vector),
            item.kind.value,
            int(item.pinned),
            (
                self.never_expires if item.expires_on is None else item.expires_on
            ).isoformat(),
            int(not item.is_current),
        )

    def _make_table(self, length: int) -> None:
        """Make the vector table for vectors of ``length`` numbers, if it is not there; inside a transaction."""
        if self._length is not None:
            return
        self._connection.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS memory_vectors USING vec0("
            "owner_id text partition key, "
            f"embedding float[{length}] distance_metric=cosine, "
            "kind text, pinned integer, expires_on text, ended integer)"
        )
        self._connection.execute(
            "INSERT OR REPLACE INTO memory_settings (key, value) VALUES ('vector_length', ?)",
            (str(length),),
        )
        self._connection.execute(
            "INSERT OR REPLACE INTO memory_settings (key, value) VALUES ('never_expires', ?)",
            (self.never_expires.isoformat(),),
        )
        self._length = length

    def _check_length(self, vector: list[float]) -> None:
        """Raise ``ValueError`` when ``vector``'s length is not the stored vectors'."""
        if self._length is not None and len(vector) != self._length:
            raise ValueError(
                f"embed returned {len(vector)} numbers, but this storage holds vectors of "
                f"{self._length}; a new embedding model needs a new storage"
            )

    def _prepare_vectors(self) -> None:
        """Read the vectors' length, and embed the items that have no vector yet."""
        with self._lock:
            settings = dict(
                self._connection.execute(
                    "SELECT key, value FROM memory_settings WHERE key IN ('vector_length', 'never_expires')"
                )
            )
            self._length = (
                int(settings["vector_length"]) if "vector_length" in settings else None
            )
            made_with = settings.get("never_expires")
            if made_with is not None and made_with != self.never_expires.isoformat():
                self._connection.close()
                raise ValueError(
                    f"this file was made with never_expires={made_with}, got {self.never_expires.isoformat()}"
                )
            missing = self._connection.execute(
                "SELECT position, item FROM memory_items"
                + (
                    ""
                    if self._length is None
                    else " WHERE position NOT IN (SELECT rowid FROM memory_vectors)"
                )
                + " ORDER BY position"
            ).fetchall()
        if not missing:
            return
        items = [MemoryItem.model_validate_json(data) for _, data in missing]
        vectors = self._vectors([item.content for item in items])
        for vector in vectors:
            self._check_length(vector)
        with self._lock, self._connection:
            for (position, _), item, vector in zip(missing, items, vectors):
                self._make_table(len(vector))
                self._insert_vector(position, item, vector)
