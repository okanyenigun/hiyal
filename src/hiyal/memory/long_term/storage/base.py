"""The storage interface every long-term memory storage implements."""

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Iterable
from datetime import date
from typing import Literal
from ..schemas import MemoryItem, MemoryKind
from ..words import Words
from ....utility import Checks

# Which pinned items a read returns: only the pinned ones, or everything but them; None, both.
PinnedFilter = Literal["only", "exclude"]


class BaseStorage(ABC):
    """Keeps memory items, separately for each owner, each ID once.

    One storage can hold many owners. An item names its owner
    (``owner_id``), every other call names the owner it acts on, and a call
    sees only that owner's items. IDs are unique within an owner.

    A storage only keeps items. It does not decide what is worth
    remembering, what is relevant or what is outdated.

    It finds items two ways: ``items`` filters them (kind, pinned, expiry,
    newest, a limit), and ``search`` matches the words of a query. ``words``
    says how the stored texts are split into words; a storage takes it from
    the ``language`` it is given.

    **Read log.** Besides the items, it keeps each owner's read log: the keys
    of the sources memories were already read from (short-term entry IDs, a
    response's ID, a text's hash; see ``BaseExtractor.sources``), so the
    same content is not read twice. ``unread`` tells which keys are new and
    ``mark_read`` adds them. A source that gave no memory is in the log too,
    so it cannot be worked out from the items. ``clear`` empties the owner's
    log with their items; ``remove`` leaves it, so a forgotten memory is not
    learned again from the same conversation.

    Every method has an ``_async`` twin (``add_async``, ``get_async``, ...)
    for async code, with the same arguments and result. By default it runs
    the sync method in a worker thread, so file or database work never
    blocks the event loop; a storage with no I/O overrides it to run
    directly, and one with an async driver to use it.
    """

    # No language: every word counts. A storage's constructor sets its own.
    words: Words = Words()

    @abstractmethod
    def add(self, item: MemoryItem) -> bool:
        """Keep a new ``item``; ``True`` when stored, ``False`` for a repeat (e.g. a retried add).

        Raises ``ValueError`` if the owner already has another item with the
        same ID: changing an item is ``update``'s job.
        """

    @abstractmethod
    def get(self, owner_id: str, item_ids: list[str]) -> list[MemoryItem]:
        """The owner's items with these IDs, in the order of ``item_ids``.

        Raises ``ValueError`` if the owner has no item with one of them.
        """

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
        """The owner's items, in the order they were added; none for an owner nothing was added to.

        The filters, all optional:

        - ``kinds``: only items of these kinds.
        - ``pinned``: ``"only"`` the pinned items, or ``"exclude"`` them; by default both.
        - ``unexpired_on``: leave out items whose ``expires_on`` is before this day.
        - ``current``: only current items (``True``), or only ended ones (``False``).
        - ``newest_first``: the most recently created first; equal times keep
          the order they were added in.
        - ``limit``: at most this many, after the rest.

        By default every item is read (``_all``) and filtered here, which is
        correct for any storage but reads everything; a storage that can
        filter where it keeps the items overrides this.

        Raises ``ValueError`` for an empty or unknown kind, or a ``limit``
        that is not a positive integer.
        """
        filters = self._filters(
            kinds, pinned, unexpired_on, newest_first, limit, current
        )
        return self._filtered(self._all(owner_id), **filters)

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
        """The owner's items sharing words with ``query``, the best match first, up to ``limit``.

        Items sharing no word are left out, and so are the query's stop words
        (see ``Words``). ``kinds``, ``pinned`` and ``unexpired_on`` filter as
        in ``items``.

        By default every item is read and ranked here by BM25, which matches
        whole words only; a storage with a word index overrides this.

        Raises ``TypeError`` for a query that is not a string, and
        ``ValueError`` for bad filters or a ``limit`` that is not a positive
        integer.
        """
        filters = self._search_filters(
            query, limit, kinds, pinned, unexpired_on, current
        )
        found = self._filtered(self._all(owner_id), **filters)
        return self.words.rank(query, found, limit)

    @abstractmethod
    def _all(self, owner_id: str) -> list[MemoryItem]:
        """Every item of the owner, in the order they were added."""

    @abstractmethod
    def update(self, item: MemoryItem) -> None:
        """Replace the stored item that has ``item``'s ID and owner; it keeps its place.

        Raises ``ValueError`` if the owner has no item with that ID.
        """

    @abstractmethod
    def remove(self, owner_id: str, item_id: str) -> None:
        """Delete the owner's item with ``item_id``; raises ``ValueError`` if there is none."""

    @abstractmethod
    def clear(self, owner_id: str) -> None:
        """Delete every item of the owner, and their read log; other owners keep theirs."""

    @abstractmethod
    def unread(self, owner_id: str, keys: list[str]) -> list[str]:
        """The ``keys`` not in the owner's read log yet, each once, in order (see the class)."""

    @abstractmethod
    def mark_read(self, owner_id: str, keys: list[str]) -> None:
        """Add ``keys`` to the owner's read log; a key already there stays as it is."""

    # ------------------------------------------------------------------ async

    async def add_async(self, item: MemoryItem) -> bool:
        """``add``, in a worker thread by default."""
        return await asyncio.to_thread(self.add, item)

    async def get_async(self, owner_id: str, item_ids: list[str]) -> list[MemoryItem]:
        """``get``, in a worker thread by default."""
        return await asyncio.to_thread(self.get, owner_id, item_ids)

    async def items_async(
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
        """``items``, in a worker thread by default."""
        return await asyncio.to_thread(
            lambda: self.items(
                owner_id,
                kinds=kinds,
                pinned=pinned,
                unexpired_on=unexpired_on,
                current=current,
                newest_first=newest_first,
                limit=limit,
            )
        )

    async def search_async(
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
        """``search``, in a worker thread by default."""
        return await asyncio.to_thread(
            lambda: self.search(
                owner_id,
                query,
                limit=limit,
                kinds=kinds,
                pinned=pinned,
                unexpired_on=unexpired_on,
                current=current,
            )
        )

    async def update_async(self, item: MemoryItem) -> None:
        """``update``, in a worker thread by default."""
        await asyncio.to_thread(self.update, item)

    async def remove_async(self, owner_id: str, item_id: str) -> None:
        """``remove``, in a worker thread by default."""
        await asyncio.to_thread(self.remove, owner_id, item_id)

    async def clear_async(self, owner_id: str) -> None:
        """``clear``, in a worker thread by default."""
        await asyncio.to_thread(self.clear, owner_id)

    async def unread_async(self, owner_id: str, keys: list[str]) -> list[str]:
        """``unread``, in a worker thread by default."""
        return await asyncio.to_thread(self.unread, owner_id, keys)

    async def mark_read_async(self, owner_id: str, keys: list[str]) -> None:
        """``mark_read``, in a worker thread by default."""
        await asyncio.to_thread(self.mark_read, owner_id, keys)

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _keys(owner_id: str, keys: list[str]) -> list[str]:
        """``keys`` each once, in order, after checking the owner and them; raises ``TypeError`` or ``ValueError``."""
        Checks.non_empty_string(owner_id, "owner_id")
        if not isinstance(keys, list):
            raise TypeError(
                f"keys must be a list of strings, got {type(keys).__name__}"
            )
        return list(dict.fromkeys(Checks.non_empty_string(key, "key") for key in keys))

    @staticmethod
    def _filters(
        kinds: Iterable[MemoryKind | str] | None,
        pinned: PinnedFilter | None,
        unexpired_on: date | None,
        newest_first: bool,
        limit: int | None,
        current: bool | None = None,
    ) -> dict:
        """The filters of ``items``, checked, with ``kinds`` as a set of ``MemoryKind``."""
        if pinned not in (None, "only", "exclude"):
            raise ValueError(
                f"pinned must be 'only', 'exclude' or None, got {pinned!r}"
            )
        if kinds is not None:
            if isinstance(kinds, str):  # "semantic" would read as letters
                kinds = [kinds]
            kinds = frozenset(MemoryKind(kind) for kind in kinds)
            if not kinds:
                raise ValueError("kinds needs at least one memory kind")
        if limit is not None:
            Checks.positive_int(limit, "limit")
        return {
            "kinds": kinds,
            "pinned": pinned,
            "unexpired_on": unexpired_on,
            "newest_first": newest_first,
            "limit": limit,
            "current": current,
        }

    @classmethod
    def _search_filters(
        cls,
        query: str,
        limit: int,
        kinds: Iterable[MemoryKind | str] | None,
        pinned: PinnedFilter | None,
        unexpired_on: date | None,
        current: bool | None = None,
    ) -> dict:
        """The filters of ``search``, checked as for ``items``, with no order and no limit."""
        if not isinstance(query, str):
            raise TypeError(f"query must be a str, got {type(query).__name__}")
        Checks.positive_int(limit, "limit")
        return cls._filters(kinds, pinned, unexpired_on, False, None, current)

    @staticmethod
    def _filtered(
        items: list[MemoryItem],
        *,
        kinds: frozenset[MemoryKind] | None,
        pinned: PinnedFilter | None,
        unexpired_on: date | None,
        newest_first: bool,
        limit: int | None,
        current: bool | None,
    ) -> list[MemoryItem]:
        """``items`` through the filters of ``items()``, in Python."""
        kept = [
            item
            for item in items
            if (kinds is None or item.kind in kinds)
            and (pinned is None or item.pinned is (pinned == "only"))
            and (unexpired_on is None or not item.is_expired(unexpired_on))
            and (current is None or item.is_current is current)
        ]
        if newest_first:  # a stable sort: equal times keep their order
            kept.sort(key=lambda item: item.created_at, reverse=True)
        return kept if limit is None else kept[:limit]

    @staticmethod
    def _repeat(item: MemoryItem, stored: MemoryItem) -> bool:
        """What ``add`` does when ``stored`` already has ``item``'s ID: returns ``False`` or raises ``ValueError``.

        The same content (as stored, as JSON) is a repeat, so ``False``;
        different content raises, since two items cannot share an ID.
        """
        if stored.model_dump_json() == item.model_dump_json():
            return False
        raise ValueError(
            f"another item with id_ {item.id_!r} is already stored for owner {item.owner_id!r}"
        )

    @staticmethod
    def _missing(owner_id: str, item_ids: list[str], found: set[str]) -> None:
        """Raise ``ValueError`` naming the ``item_ids`` not ``found``, if any."""
        missing = [item_id for item_id in item_ids if item_id not in found]
        if missing:
            raise ValueError(f"items {missing!r} are not stored for owner {owner_id!r}")
