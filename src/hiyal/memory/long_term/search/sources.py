"""The sources of candidate search: each asks the storage for its own kind of candidates."""

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Iterable
from datetime import date
from ..schemas import MemoryItem, MemoryKind
from ..storage import BaseStorage, BaseVectorStorage
from ....utility import Checks


class BaseSource(ABC):
    """One way of finding candidates in a storage, up to ``limit`` of them, the best first.

    A source leaves out pinned items, which candidate search adds itself, and
    items expired before the day it is given; with ``current``, only current
    items (``True``), or ended ones too (``None``). With ``kinds``, it finds only
    items of those kinds.
    """

    def __init__(
        self, limit: int = 30, *, kinds: Iterable[MemoryKind | str] | None = None
    ) -> None:
        """Find at most ``limit`` candidates, of ``kinds`` when given.

        Raises ``ValueError`` if ``limit`` is not a positive integer, or
        ``kinds`` is empty or names an unknown kind.
        """
        self.limit = Checks.positive_int(limit, "limit")
        if kinds is not None:
            kinds = frozenset(
                MemoryKind(kind)
                for kind in ([kinds] if isinstance(kinds, str) else kinds)
            )
            if not kinds:
                raise ValueError("kinds needs at least one memory kind")
        self.kinds = kinds

    def check(self, storage: BaseStorage) -> None:
        """Raise ``TypeError`` if this source cannot search ``storage``; every storage can, by default."""

    @abstractmethod
    def find(
        self,
        storage: BaseStorage,
        owner_id: str,
        query: str,
        unexpired_on: date,
        current: bool | None = True,
    ) -> list[MemoryItem]:
        """The owner's candidates for ``query``, the best first."""

    async def find_async(
        self,
        storage: BaseStorage,
        owner_id: str,
        query: str,
        unexpired_on: date,
        current: bool | None = True,
    ) -> list[MemoryItem]:
        """``find``, in a worker thread by default."""
        return await asyncio.to_thread(
            self.find, storage, owner_id, query, unexpired_on, current
        )


class WordSearch(BaseSource):
    """The items sharing the most words with the query (the storage's ``search``)."""

    def find(self, storage, owner_id, query, unexpired_on, current=True):
        return storage.search(
            owner_id,
            query,
            limit=self.limit,
            kinds=self.kinds,
            pinned="exclude",
            unexpired_on=unexpired_on,
            current=current,
        )


class MeaningSearch(BaseSource):
    """The items closest in meaning to the query (the storage's ``similar``); needs a vector storage.

    ``min_similarity``, from 0 to 1, leaves out the items less similar to the
    query than that (cosine similarity), so an unrelated memory is not a
    candidate just for being the closest there is. No value fits every
    embedding model, so there is no default. It is the only source with an
    absolute measure: word search already needs a shared word, and recent
    search is not about relevance, so leave it out of the sources when only
    relevant memories should come back.
    """

    def __init__(
        self,
        limit: int = 30,
        *,
        kinds: Iterable[MemoryKind | str] | None = None,
        min_similarity: float | None = None,
    ) -> None:
        """Find at most ``limit`` candidates, of ``kinds`` when given, at least ``min_similarity`` similar.

        Raises ``ValueError`` as ``BaseSource`` does, and for a
        ``min_similarity`` outside 0 to 1.
        """
        super().__init__(limit, kinds=kinds)
        self.min_similarity = BaseVectorStorage.check_similarity(min_similarity)

    def check(self, storage: BaseStorage) -> None:
        if not isinstance(storage, BaseVectorStorage):
            raise TypeError(
                f"MeaningSearch needs a vector storage, such as SQLiteVectorStorage or "
                f"QdrantStorage, not a {type(storage).__name__}"
            )

    def find(self, storage, owner_id, query, unexpired_on, current=True):
        return storage.similar(
            owner_id,
            query,
            limit=self.limit,
            kinds=self.kinds,
            pinned="exclude",
            unexpired_on=unexpired_on,
            current=current,
            min_similarity=self.min_similarity,
        )


class RecentSearch(BaseSource):
    """The most recently created items, whatever the query."""

    def find(self, storage, owner_id, query, unexpired_on, current=True):
        return storage.items(
            owner_id,
            kinds=self.kinds,
            pinned="exclude",
            unexpired_on=unexpired_on,
            current=current,
            newest_first=True,
            limit=self.limit,
        )
