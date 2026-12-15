"""Storage that keeps memory items in memory; lost when the process ends."""

from collections.abc import Iterable
from datetime import date
from .base import BaseStorage, PinnedFilter
from ..schemas import MemoryItem, MemoryKind
from ..words import Words
from ....utility import Checks


class InMemoryStorage(BaseStorage):
    """Keeps each owner's items in a dict by ID, which also keeps them in the order they were added.

    Items are copied on the way in and out, so changing one you hold changes
    nothing stored until ``update``, as with a storage that writes to disk.
    """

    def __init__(self, *, language: str | None = None) -> None:
        """Start with no owners; ``language`` is the memories' language, for ``search`` (see ``Words``)."""
        self.words = Words(language)
        # One dict per owner, ID -> item; an owner appears with its first item.
        self._owners: dict[str, dict[str, MemoryItem]] = {}
        # Each owner's read log: the keys of the sources read.
        self._reads: dict[str, set[str]] = {}

    def add(self, item: MemoryItem) -> bool:
        owned = self._owners.setdefault(item.owner_id, {})
        if item.id_ in owned:
            return self._repeat(item, owned[item.id_])
        owned[item.id_] = item.model_copy()
        return True

    def get(self, owner_id: str, item_ids: list[str]) -> list[MemoryItem]:
        owned = self._owned(owner_id)
        self._missing(owner_id, item_ids, set(owned))
        return [owned[item_id].model_copy() for item_id in item_ids]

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
        # Filter the stored items, then copy only what is returned.
        found = super().items(
            owner_id,
            kinds=kinds,
            pinned=pinned,
            unexpired_on=unexpired_on,
            current=current,
            newest_first=newest_first,
            limit=limit,
        )
        return [item.model_copy() for item in found]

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
        found = super().search(
            owner_id,
            query,
            limit=limit,
            kinds=kinds,
            pinned=pinned,
            unexpired_on=unexpired_on,
            current=current,
        )
        return [item.model_copy() for item in found]

    def _all(self, owner_id: str) -> list[MemoryItem]:
        return list(self._owned(owner_id).values())

    def update(self, item: MemoryItem) -> None:
        owned = self._owned(item.owner_id)
        self._missing(item.owner_id, [item.id_], set(owned))
        owned[item.id_] = item.model_copy()

    def remove(self, owner_id: str, item_id: str) -> None:
        owned = self._owned(owner_id)
        self._missing(owner_id, [item_id], set(owned))
        del owned[item_id]

    def clear(self, owner_id: str) -> None:
        self._owners.pop(Checks.non_empty_string(owner_id, "owner_id"), None)
        self._reads.pop(owner_id, None)

    def unread(self, owner_id: str, keys: list[str]) -> list[str]:
        read = self._reads.get(owner_id, set())
        return [key for key in self._keys(owner_id, keys) if key not in read]

    def mark_read(self, owner_id: str, keys: list[str]) -> None:
        keys = self._keys(owner_id, keys)
        if keys:
            self._reads.setdefault(owner_id, set()).update(keys)

    # No I/O, so the async twins run directly, without a worker thread.

    async def add_async(self, item: MemoryItem) -> bool:
        return self.add(item)

    async def get_async(self, owner_id: str, item_ids: list[str]) -> list[MemoryItem]:
        return self.get(owner_id, item_ids)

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
        return self.items(
            owner_id,
            kinds=kinds,
            pinned=pinned,
            unexpired_on=unexpired_on,
            current=current,
            newest_first=newest_first,
            limit=limit,
        )

    async def update_async(self, item: MemoryItem) -> None:
        self.update(item)

    async def remove_async(self, owner_id: str, item_id: str) -> None:
        self.remove(owner_id, item_id)

    async def clear_async(self, owner_id: str) -> None:
        self.clear(owner_id)

    async def unread_async(self, owner_id: str, keys: list[str]) -> list[str]:
        return self.unread(owner_id, keys)

    async def mark_read_async(self, owner_id: str, keys: list[str]) -> None:
        self.mark_read(owner_id, keys)

    def _owned(self, owner_id: str) -> dict[str, MemoryItem]:
        """The owner's items by ID; empty for an owner nothing was added to."""
        return self._owners.get(Checks.non_empty_string(owner_id, "owner_id"), {})
