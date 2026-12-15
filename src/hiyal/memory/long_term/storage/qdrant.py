"""Storage that keeps memory items in a Qdrant vector database; needs ``pip install hiyal[qdrant]``."""

import json
import threading
import time
import uuid
import warnings
from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any
from .base import PinnedFilter
from .vector import BaseVectorStorage
from ..schemas import MemoryItem, MemoryKind
from ..words import Words
from ....utility import Checks, Embed

if TYPE_CHECKING:  # only for the annotations: qdrant-client is installed on request
    from qdrant_client import QdrantClient

# An item's point ID is made from its owner and ID, so the same item always has the same point.
_NAMESPACE = uuid.UUID("6f1c2d3e-8a4b-4c5d-9e6f-0a1b2c3d4e5f")

# The same for a key of the read log, in its own space.
_READ_NAMESPACE = uuid.UUID("0c9a6b1e-3f4d-4e2a-8b7c-5d6e7f809a1b")

# The most points one read-log lookup asks for.
_READ_BATCH = 256

# "Never expires", as a day number that sorts after every real day.
_NEVER = date.max.toordinal()

# The most items a word search ranks: the first word matches, before ranking.
_WORD_CANDIDATES = 1000

# The payload fields reads filter or sort on, with their index type.
_INDEXES = {
    "owner_id": "keyword",
    "kind": "keyword",
    "pinned": "bool",
    "expires_on": "integer",
    "created_at": "float",
    "position": "integer",
    "ended": "bool",
    "words": "keyword",
}


class QdrantStorage(BaseVectorStorage):
    """Keeps memory items in a Qdrant collection, one point per item, with its vector.

    Give it your own ``client`` (a Qdrant server or cloud), or a ``path`` for
    Qdrant's local mode, which keeps everything in a folder; with neither, it
    runs in memory, for tests. ``qdrant-client`` is only imported here, so it
    is needed only by those who use this storage.

    Each point's payload holds the item's JSON, plus the owner, kind, pinned
    flag, expiry day, creation time, the order it was added in, and its
    words, so ``items``, ``search`` and ``similar`` filter in Qdrant. On a
    server those fields are indexed; local mode has no indexes and compares
    one by one, so it is for development, not for millions.

    - ``search`` finds the items holding any of the query's words (whole
      words), then ranks up to the first 1000 of them by BM25 here.
    - ``items(newest_first=True)`` sorts in Qdrant.

    The collection is made at the first vector, with its length. One storage
    object should be the only writer of a collection: an add checks for the
    ID, then writes, so two writers could both add it.

    The read log is a second collection, ``<collection>_reads``, of points
    without vectors, one per owner and key.
    """

    def __init__(
        self,
        embed: Embed,
        *,
        client: "QdrantClient | None" = None,
        path: str | Path | None = None,
        collection: str = "memories",
        embed_batch_size: int = 100,
        language: str | None = None,
    ) -> None:
        """Keep the items in ``collection``, embedding with ``embed``.

        ``client`` or ``path`` says where (see the class); ``language`` is
        the memories' language, for ``search`` (see ``Words``).

        Raises ``ImportError`` without qdrant-client, ``TypeError`` for an
        ``embed`` that cannot be called, and ``ValueError`` for both a
        ``client`` and a ``path``, or a bad setting.
        """
        try:
            from qdrant_client import QdrantClient, models
        except ImportError as error:
            raise ImportError(
                "QdrantStorage needs qdrant-client: pip install 'hiyal[qdrant]'"
            ) from error
        if client is not None and path is not None:
            raise ValueError("give a client or a path, not both")
        self._set_embed(embed, embed_batch_size)
        self.words = Words(language)
        self.collection = Checks.non_empty_string(collection, "collection")
        self.reads_collection = f"{collection}_reads"
        self._models = models
        self.client = client or (
            QdrantClient(path=str(path))
            if path is not None
            else QdrantClient(":memory:")
        )
        self._lock = threading.RLock()
        self._length: int | None = (
            None  # how many numbers a vector holds; None before the collection
        )
        if self.client.collection_exists(self.collection):
            self._length = self.client.get_collection(
                self.collection
            ).config.params.vectors.size

    # ------------------------------------------------------------------ writes

    def add(self, item: MemoryItem) -> bool:
        with self._lock:
            stored = self._points(item.owner_id, [item.id_])
            if stored:
                return self._repeat(item, self._item(stored[0]))
            self._write(item, position=time.time_ns())
            return True

    def update(self, item: MemoryItem) -> None:
        with self._lock:
            stored = self._points(item.owner_id, [item.id_])
            if not stored:
                self._missing(item.owner_id, [item.id_], set())
            self._write(item, position=stored[0].payload["position"])

    def remove(self, owner_id: str, item_id: str) -> None:
        with self._lock:
            if not self._points(owner_id, [item_id]):
                self._missing(owner_id, [item_id], set())
            self.client.delete(
                self.collection,
                points_selector=self._models.PointIdsList(
                    points=[self._point_id(owner_id, item_id)]
                ),
                wait=True,
            )

    def clear(self, owner_id: str) -> None:
        Checks.non_empty_string(owner_id, "owner_id")
        with self._lock:
            if self.client.collection_exists(self.reads_collection):
                self.client.delete(
                    self.reads_collection,
                    points_selector=self._models.FilterSelector(
                        filter=self._owner_filter(owner_id)
                    ),
                    wait=True,
                )
            if self._length is None:
                return
            self.client.delete(
                self.collection,
                points_selector=self._models.FilterSelector(
                    filter=self._filter(owner_id)
                ),
                wait=True,
            )

    def unread(self, owner_id: str, keys: list[str]) -> list[str]:
        keys = self._keys(owner_id, keys)
        with self._lock:
            if not keys or not self.client.collection_exists(self.reads_collection):
                return keys
            read: set[str] = set()
            for start in range(0, len(keys), _READ_BATCH):
                batch = keys[start : start + _READ_BATCH]
                points = self.client.retrieve(
                    self.reads_collection,
                    ids=[self._read_id(owner_id, key) for key in batch],
                    with_payload=True,
                )
                read.update(point.payload["key"] for point in points)
        return [key for key in keys if key not in read]

    def mark_read(self, owner_id: str, keys: list[str]) -> None:
        models = self._models
        with self._lock:
            new = self.unread(owner_id, keys)
            if not new:
                return
            if not self.client.collection_exists(self.reads_collection):
                self.client.create_collection(self.reads_collection, vectors_config={})
                with (
                    warnings.catch_warnings()
                ):  # local mode has no indexes, and says so
                    warnings.simplefilter("ignore")
                    self.client.create_payload_index(
                        self.reads_collection, "owner_id", "keyword"
                    )
            now = time.time()
            self.client.upsert(
                self.reads_collection,
                points=[
                    models.PointStruct(
                        id=self._read_id(owner_id, key),
                        vector={},
                        payload={"owner_id": owner_id, "key": key, "read_at": now},
                    )
                    for key in new
                ],
                wait=True,
            )

    # ------------------------------------------------------------------ reads

    def get(self, owner_id: str, item_ids: list[str]) -> list[MemoryItem]:
        Checks.non_empty_string(owner_id, "owner_id")
        found = {
            item.id_: item
            for item in map(self._item, self._points(owner_id, list(set(item_ids))))
        }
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
        query = self._filter(owner_id, filters)
        if self._length is None:
            return []
        if not newest_first:
            return [
                self._item(p) for p in self._scroll(query, "position", "asc", limit)
            ]
        page = self._scroll(query, "created_at", "desc", limit)
        if limit is not None and len(page) == limit:
            # Points at the page's last time may go on past it: take them all,
            # so equal times keep the order they were added in.
            last = page[-1].payload["created_at"]
            ties = self._scroll(
                self._filter(owner_id, filters, created_at=last),
                "position",
                "asc",
                None,
            )
            page = [p for p in page if p.payload["created_at"] != last] + ties
        page.sort(key=lambda p: (-p.payload["created_at"], p.payload["position"]))
        found = [self._item(p) for p in page]
        return found if limit is None else found[:limit]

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
        terms = sorted(set(self.words.terms(query)))
        if not terms or self._length is None:
            Checks.non_empty_string(owner_id, "owner_id")
            return []
        holding = self._filter(owner_id, filters, words=terms)
        candidates = [
            self._item(p)
            for p in self._scroll(holding, "position", "asc", _WORD_CANDIDATES)
        ]
        return self.words.rank(query, candidates, limit)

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
        condition = self._filter(owner_id, filters)
        min_similarity = self.check_similarity(min_similarity)
        if not query.strip() or self._length is None:
            return []
        (vector,) = self._vectors([query])
        self._check_length(vector)
        points = self.client.query_points(
            self.collection,
            query=vector,
            query_filter=condition,
            limit=limit,
            with_payload=True,
            score_threshold=min_similarity,
        ).points
        return [self._item(point) for point in points]

    def _all(self, owner_id: str) -> list[MemoryItem]:
        return self.items(owner_id)

    def close(self) -> None:
        """Close the client; the storage cannot be used afterwards."""
        self.client.close()

    # ------------------------------------------------------------------ helpers

    def _write(self, item: MemoryItem, position: int) -> None:
        """Embed the item and write its point, which keeps ``position``."""
        (vector,) = self._vectors([item.content])
        self._check_length(vector)
        self._make_collection(len(vector))
        payload = {
            "owner_id": item.owner_id,
            "item_id": item.id_,
            "kind": item.kind.value,
            "pinned": item.pinned,
            "expires_on": _NEVER
            if item.expires_on is None
            else item.expires_on.toordinal(),
            "created_at": item.created_at.timestamp(),
            "position": position,
            "ended": not item.is_current,
            "words": sorted(set(self.words.tokens(item.content))),
            "item": item.model_dump_json(),
        }
        self.client.upsert(
            self.collection,
            points=[
                self._models.PointStruct(
                    id=self._point_id(item.owner_id, item.id_),
                    vector=vector,
                    payload=payload,
                )
            ],
            wait=True,
        )

    def _points(self, owner_id: str, item_ids: list[str]) -> list[Any]:
        """The stored points of the owner's items with these IDs; none for the others."""
        if self._length is None or not item_ids:
            return []
        return self.client.retrieve(
            self.collection,
            ids=[self._point_id(owner_id, item_id) for item_id in item_ids],
            with_payload=True,
        )

    def _scroll(
        self, condition: Any, key: str, direction: str, limit: int | None
    ) -> list[Any]:
        """The points matching ``condition``, sorted by ``key``, up to ``limit`` (all with ``None``), page by page."""
        found: list[Any] = []
        seen: set = set()  # a page starts at the last key, so it can repeat points
        start = None
        while limit is None or len(found) < limit:
            page_size = 256 if limit is None else min(256, limit - len(found))
            page, _ = self.client.scroll(
                self.collection,
                scroll_filter=condition,
                order_by=self._models.OrderBy(
                    key=key, direction=direction, start_from=start
                ),
                limit=page_size,
                with_payload=True,
            )
            new = [point for point in page if point.id not in seen]
            seen.update(point.id for point in new)
            found += new
            if len(page) < page_size or not new:
                break
            start = page[-1].payload[key]
        return found if limit is None else found[:limit]

    def _filter(
        self,
        owner_id: str,
        filters: dict | None = None,
        *,
        created_at: float | None = None,
        words: list[str] | None = None,
    ) -> Any:
        """The Qdrant filter for the owner, the filters of ``items``, and a creation time or words."""
        models = self._models
        must = [
            models.FieldCondition(
                key="owner_id",
                match=models.MatchValue(
                    value=Checks.non_empty_string(owner_id, "owner_id")
                ),
            )
        ]
        filters = filters or {}
        if filters.get("kinds") is not None:
            must.append(
                models.FieldCondition(
                    key="kind",
                    match=models.MatchAny(
                        any=sorted(k.value for k in filters["kinds"])
                    ),
                )
            )
        if filters.get("pinned") is not None:
            must.append(
                models.FieldCondition(
                    key="pinned",
                    match=models.MatchValue(value=filters["pinned"] == "only"),
                )
            )
        if filters.get("unexpired_on") is not None:
            must.append(
                models.FieldCondition(
                    key="expires_on",
                    range=models.Range(gte=filters["unexpired_on"].toordinal()),
                )
            )
        if filters.get("current") is not None:
            must.append(
                models.FieldCondition(
                    key="ended", match=models.MatchValue(value=not filters["current"])
                )
            )
        if created_at is not None:
            must.append(
                models.FieldCondition(
                    key="created_at", range=models.Range(gte=created_at, lte=created_at)
                )
            )
        if words is not None:
            must.append(
                models.FieldCondition(key="words", match=models.MatchAny(any=words))
            )
        return models.Filter(must=must)

    def _make_collection(self, length: int) -> None:
        """Make the collection for vectors of ``length`` numbers, with its indexes, if it is not there."""
        if self._length is not None:
            return
        models = self._models
        self.client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(
                size=length, distance=models.Distance.COSINE
            ),
        )
        with warnings.catch_warnings():  # local mode has no indexes, and says so
            warnings.simplefilter("ignore")
            for field, schema in _INDEXES.items():
                self.client.create_payload_index(self.collection, field, schema)
        self._length = length

    def _check_length(self, vector: list[float]) -> None:
        """Raise ``ValueError`` when ``vector``'s length is not the collection's."""
        if self._length is not None and len(vector) != self._length:
            raise ValueError(
                f"embed returned {len(vector)} numbers, but this collection holds vectors of "
                f"{self._length}; a new embedding model needs a new collection"
            )

    def _owner_filter(self, owner_id: str) -> Any:
        """The filter for the owner's points."""
        models = self._models
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="owner_id", match=models.MatchValue(value=owner_id)
                )
            ]
        )

    @staticmethod
    def _read_id(owner_id: str, key: str) -> str:
        """The point ID of a key of the owner's read log."""
        return str(uuid.uuid5(_READ_NAMESPACE, json.dumps([owner_id, key])))

    @staticmethod
    def _point_id(owner_id: str, item_id: str) -> str:
        """The point ID of the owner's item: the same for the same pair, different for any other."""
        return str(uuid.uuid5(_NAMESPACE, json.dumps([owner_id, item_id])))

    @staticmethod
    def _item(point: Any) -> MemoryItem:
        """The item a point holds."""
        return MemoryItem.model_validate_json(point.payload["item"])
