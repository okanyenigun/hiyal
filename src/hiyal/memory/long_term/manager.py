"""The long-term memory manager: the one thing the app talks to; it calls the components in order."""

from collections.abc import Collection, Iterable
from typing import Any
from datetime import date
from .extractors import BaseExtractor, Content
from .presenter import Presenter
from .profile import Profiler, ProfileVersion
from .reconciler import Consolidator, Plan, Reconciler
from .schemas import EndReason, MemoryItem, MemoryKind, MemoryOrigin
from .search import BaseSource, CandidateSearch, MeaningSearch, RecentSearch, WordSearch
from .selectors import BaseSelector
from .storage import BaseStorage, BaseVectorStorage, PinnedFilter
from ..short_term.schemas import Entry
from pydantic import JsonValue
from ...utility import Checks


class LongTermMemoryManager:
    """Manages one owner's long-term memory, calling the components that do the work.

    ==============  ==========================================================
    Component       Its job here
    ==============  ==========================================================
    storage         keeps the memories (required)
    extractor       finds memories in content, for ``remember``
    reconciler      fits new memories with the stored ones: adds, confirms,
                    ends; without one, new memories are simply added
    sources         how ``recall`` finds candidates; by default words (30),
                    meaning (30, on a vector storage) and the newest (10)
    selector        judges the candidates; without one, ``recall`` returns
                    the pinned ones and the first ``recall_limit`` others
    presenter       writes recalled memories for the model
    consolidator    tidies up the stored memories, for ``consolidate``
    profiler        keeps the owner's typed profile, for ``update_profile``;
                    ``recall_entry`` shows it above the recalled memories
                    (``show_profile``)
    ==============  ==========================================================

    One manager serves one owner, such as one user, so two owners' memories
    cannot be mixed by mistake. It decides only the order of the steps;
    *when* to remember or recall, and where the recalled text goes in the
    prompt, are the app's.

    Nothing is deleted except by ``forget`` and ``forget_all``: memories that
    stop being true are ended by the reconciler and kept as history.

    **Reading once.** ``remember`` reads only what the storage's read log does
    not hold yet, and adds it to the log after writing. So the app can give
    it the whole conversation after every turn: only the new entries are
    read, and the same content given again costs no LLM call. The
    ``remember_context`` entries read just before the new ones are shown to
    the extractor too, only to understand them.

    Every method has an ``_async`` twin, using the components' async twins.
    """

    def __init__(
        self,
        storage: BaseStorage,
        owner_id: str,
        *,
        extractor: BaseExtractor | None = None,
        reconciler: Reconciler | None = None,
        sources: list[BaseSource] | None = None,
        selector: BaseSelector | None = None,
        presenter: Presenter | None = None,
        consolidator: Consolidator | None = None,
        profiler: Profiler | None = None,
        show_profile: bool = True,
        profile_memories: int = 200,
        recall_limit: int = 10,
        remember_context: int = 4,
    ) -> None:
        """Manage ``owner_id``'s memories in ``storage``, with the components given (see the class).

        ``profile_memories`` is how many of the newest memories
        ``update_profile`` reads, and ``remember_context`` how many entries
        read before the new ones ``remember`` shows as context (0 for none).

        Raises ``TypeError`` for a component of the wrong type, and
        ``ValueError`` for a blank owner, a reconciler that writes to another
        storage, a ``recall_limit`` or ``profile_memories`` that is not a
        positive integer, or a negative ``remember_context``.
        """
        if not isinstance(storage, BaseStorage):
            raise TypeError(
                f"storage must be a BaseStorage, got {type(storage).__name__}"
            )
        for name, value, kind in (
            ("extractor", extractor, BaseExtractor),
            ("reconciler", reconciler, Reconciler),
            ("selector", selector, BaseSelector),
            ("presenter", presenter, Presenter),
            ("consolidator", consolidator, Consolidator),
            ("profiler", profiler, Profiler),
        ):
            if value is not None and not isinstance(value, kind):
                raise TypeError(
                    f"{name} must be a {kind.__name__}, got {type(value).__name__}"
                )
        for name, part in (("reconciler", reconciler), ("consolidator", consolidator)):
            if part is not None and part.storage is not storage:
                raise ValueError(f"the {name} must write to this manager's storage")
        self.storage = storage
        self.owner_id = Checks.non_empty_string(owner_id, "owner_id")
        self.extractor = extractor
        self.reconciler = reconciler
        self.selector = selector
        self.presenter = presenter or Presenter()
        self.consolidator = consolidator
        self.profiler = profiler
        self.show_profile = show_profile
        self.profile_memories = Checks.positive_int(
            profile_memories, "profile_memories"
        )
        self.recall_limit = Checks.positive_int(recall_limit, "recall_limit")
        self.remember_context = Checks.non_negative_int(
            remember_context, "remember_context"
        )
        self.search = CandidateSearch(storage, self._sources(storage, sources))

    @staticmethod
    def _sources(
        storage: BaseStorage, sources: list[BaseSource] | None
    ) -> list[BaseSource]:
        """The sources given, or the defaults: words, meaning on a vector storage, and the newest."""
        if sources is not None:
            return list(sources)
        defaults: list[BaseSource] = [WordSearch(30)]
        if isinstance(storage, BaseVectorStorage):
            defaults.append(MeaningSearch(30))
        defaults.append(RecentSearch(10))
        return defaults

    # ------------------------------------------------------------------ writing

    def remember(
        self,
        content: Content,
        *,
        session_id: str | None = None,
        content_date: date | None = None,
        origin: MemoryOrigin | str | None = None,
    ) -> Plan:
        """Find the memories in the new part of ``content``, fit them with the stored ones, and write them; returns the plan written.

        ``content`` is a text, an ``LLMResponse`` or short-term entries. Only
        what was not read before is read (see the class); with nothing new,
        the plan is empty and no LLM is called. ``session_id``,
        ``content_date`` and ``origin`` are the extractor's. What was read is
        added to the read log only after the write, so a failure leaves it
        to be read again. Raises ``ValueError`` without an extractor.
        """
        extractor = self._extractor()
        keys = self.storage.unread(self.owner_id, extractor.sources(content))
        new, context = self._new_part(extractor, content, keys)
        if new is None:
            return Plan()
        found = extractor.extract(
            new,
            self.owner_id,
            context=context,
            session_id=session_id,
            content_date=content_date,
            origin=origin,
        )
        plan = self._write(found)
        self.storage.mark_read(self.owner_id, keys)
        return plan

    async def remember_async(
        self,
        content: Content,
        *,
        session_id: str | None = None,
        content_date: date | None = None,
        origin: MemoryOrigin | str | None = None,
    ) -> Plan:
        """``remember``, through the components' async twins."""
        extractor = self._extractor()
        keys = await self.storage.unread_async(
            self.owner_id, extractor.sources(content)
        )
        new, context = self._new_part(extractor, content, keys)
        if new is None:
            return Plan()
        found = await extractor.extract_async(
            new,
            self.owner_id,
            context=context,
            session_id=session_id,
            content_date=content_date,
            origin=origin,
        )
        plan = await self._write_async(found)
        await self.storage.mark_read_async(self.owner_id, keys)
        return plan

    def add(
        self,
        content: str,
        kind: MemoryKind | str,
        *,
        origin: MemoryOrigin | str = MemoryOrigin.APP,
        pinned: bool = False,
        expires_on: date | None = None,
        expires_when: str | None = None,
        author: str = "app",
        session_id: str | None = None,
    ) -> Plan:
        """Store one memory written directly, fitted with the stored ones; returns the plan written.

        ``author`` names the part of the system writing it: the app by default.
        ``session_id`` is the short-term session it comes from, when there is one.
        """
        item = self._item(
            content, kind, origin, pinned, expires_on, expires_when, author, session_id
        )
        return self._write([item])

    async def add_async(
        self,
        content: str,
        kind: MemoryKind | str,
        *,
        origin: MemoryOrigin | str = MemoryOrigin.APP,
        pinned: bool = False,
        expires_on: date | None = None,
        expires_when: str | None = None,
        author: str = "app",
        session_id: str | None = None,
    ) -> Plan:
        """``add``, through the components' async twins."""
        item = self._item(
            content, kind, origin, pinned, expires_on, expires_when, author, session_id
        )
        return await self._write_async([item])

    def end(
        self, item_id: str, reason: EndReason | str = EndReason.WRONG
    ) -> MemoryItem:
        """End one memory for ``reason`` (wrong by default): kept as history, no longer recalled; returns it ended.

        Raises ``ValueError`` if the owner has no memory with ``item_id``, or
        it is already ended.
        """
        (item,) = self.storage.get(self.owner_id, [item_id])
        ended = self._ended(item, reason)
        self.storage.update(ended)
        return ended

    async def end_async(
        self, item_id: str, reason: EndReason | str = EndReason.WRONG
    ) -> MemoryItem:
        """``end``, through the storage's async twins."""
        (item,) = await self.storage.get_async(self.owner_id, [item_id])
        ended = self._ended(item, reason)
        await self.storage.update_async(ended)
        return ended

    def consolidate(self, *, today: date | None = None) -> Plan:
        """Tidy up the owner's stored memories: merge, end, conclude; returns the plan written.

        When to run it, such as nightly, is the app's. Raises ``ValueError``
        without a consolidator.
        """
        return self._consolidator().consolidate(self.owner_id, today=today)

    async def consolidate_async(self, *, today: date | None = None) -> Plan:
        """``consolidate``, through the components' async twins."""
        return await self._consolidator().consolidate_async(self.owner_id, today=today)

    def forget(self, item_id: str) -> None:
        """Delete one memory; raises ``ValueError`` if the owner has none with ``item_id``."""
        self.storage.remove(self.owner_id, item_id)

    async def forget_async(self, item_id: str) -> None:
        """``forget``, through the storage's async twin."""
        await self.storage.remove_async(self.owner_id, item_id)

    def forget_all(self) -> None:
        """Delete every memory of the owner."""
        self.storage.clear(self.owner_id)

    async def forget_all_async(self) -> None:
        """``forget_all``, through the storage's async twin."""
        await self.storage.clear_async(self.owner_id)

    # ------------------------------------------------------------------ reading

    def recall(
        self,
        query: str,
        *,
        exclude: Collection[str] = (),
        unexpired_on: date | None = None,
    ) -> list[MemoryItem]:
        """The memories that help with ``query``: candidate search, then the selector.

        ``exclude`` holds the IDs of memories already in use, such as those in
        the conversation; ``unexpired_on`` is the day to judge expiry on,
        today by default.
        """
        found = self.search.find(
            self.owner_id, query, unexpired_on=unexpired_on, exclude=exclude
        )
        if self.selector is not None:
            return self.selector.select(query, found)
        return self._capped(found)

    async def recall_async(
        self,
        query: str,
        *,
        exclude: Collection[str] = (),
        unexpired_on: date | None = None,
    ) -> list[MemoryItem]:
        """``recall``, through the components' async twins."""
        found = await self.search.find_async(
            self.owner_id, query, unexpired_on=unexpired_on, exclude=exclude
        )
        if self.selector is not None:
            return await self.selector.select_async(query, found)
        return self._capped(found)

    def recall_entry(
        self,
        query: str,
        *,
        exclude: Collection[str] = (),
        unexpired_on: date | None = None,
    ) -> Entry | None:
        """``recall``, written by the presenter as a short-term ``Context`` entry; ``None`` when nothing helps.

        With a profiler and ``show_profile``, the profile comes first.
        """
        picked = self.recall(query, exclude=exclude, unexpired_on=unexpired_on)
        profile = self.profile() if self.show_profile else None
        return self.presenter.entry(picked, today=unexpired_on, profile=profile)

    async def recall_entry_async(
        self,
        query: str,
        *,
        exclude: Collection[str] = (),
        unexpired_on: date | None = None,
    ) -> Entry | None:
        """``recall_entry``, through the components' async twins."""
        picked = await self.recall_async(
            query, exclude=exclude, unexpired_on=unexpired_on
        )
        profile = await self.profile_async() if self.show_profile else None
        return self.presenter.entry(picked, today=unexpired_on, profile=profile)

    # ------------------------------------------------------------------ profile

    def profile(self) -> Any:
        """The owner's typed profile, in the profiler's schema; ``None`` without a profiler or before the first version."""
        return None if self.profiler is None else self.profiler.current(self.owner_id)

    async def profile_async(self) -> Any:
        """``profile``, through the storage's async twins."""
        return (
            None
            if self.profiler is None
            else await self.profiler.current_async(self.owner_id)
        )

    def profile_history(self) -> list[ProfileVersion]:
        """Every version of the owner's profile, oldest first; raises ``ValueError`` without a profiler."""
        return self._profiler().history(self.owner_id)

    async def profile_history_async(self) -> list[ProfileVersion]:
        """``profile_history``, through the storage's async twins."""
        return await self._profiler().history_async(self.owner_id)

    def update_profile(self) -> ProfileVersion | None:
        """Update the owner's profile from their newest current memories; returns the version.

        It reads at most ``profile_memories`` of them. When to run it, such
        as after ``remember`` or nightly, is the app's. Raises ``ValueError``
        without a profiler.
        """
        profiler = self._profiler()
        memories = self.items(
            current=True, newest_first=True, limit=self.profile_memories
        )
        return profiler.update(self.owner_id, memories)

    async def update_profile_async(self) -> ProfileVersion | None:
        """``update_profile``, through the components' async twins."""
        profiler = self._profiler()
        memories = await self.items_async(
            current=True, newest_first=True, limit=self.profile_memories
        )
        return await profiler.update_async(self.owner_id, memories)

    def set_profile(self, field: str, value: JsonValue) -> ProfileVersion:
        """Set one field of the owner's profile directly.

        Raises ``ValueError`` without a profiler, or for a field or value that
        does not fit the schema.
        """
        return self._profiler().set(self.owner_id, field, value)

    async def set_profile_async(self, field: str, value: JsonValue) -> ProfileVersion:
        """``set_profile``, through the storage's async twins."""
        return await self._profiler().set_async(self.owner_id, field, value)

    def items(
        self,
        *,
        kinds: Iterable[MemoryKind | str] | None = None,
        pinned: PinnedFilter | None = None,
        unexpired_on: date | None = None,
        current: bool | None = None,
        newest_first: bool = False,
        limit: int | None = None,
    ) -> list[MemoryItem]:
        """The owner's memories, with the storage's filters: what is remembered about them."""
        return self.storage.items(
            self.owner_id,
            kinds=kinds,
            pinned=pinned,
            unexpired_on=unexpired_on,
            current=current,
            newest_first=newest_first,
            limit=limit,
        )

    async def items_async(
        self,
        *,
        kinds: Iterable[MemoryKind | str] | None = None,
        pinned: PinnedFilter | None = None,
        unexpired_on: date | None = None,
        current: bool | None = None,
        newest_first: bool = False,
        limit: int | None = None,
    ) -> list[MemoryItem]:
        """``items``, through the storage's async twin."""
        return await self.storage.items_async(
            self.owner_id,
            kinds=kinds,
            pinned=pinned,
            unexpired_on=unexpired_on,
            current=current,
            newest_first=newest_first,
            limit=limit,
        )

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _ended(item: MemoryItem, reason: EndReason | str) -> MemoryItem:
        """``item`` ended today for ``reason``; raises ``ValueError`` if it is ended already."""
        if not item.is_current:
            raise ValueError(
                f"memory {item.id_!r} is already ended ({item.end_reason.value})"
            )
        return item.ended(reason)

    def _profiler(self) -> Profiler:
        """The profiler; raises ``ValueError`` without one."""
        if self.profiler is None:
            raise ValueError("this manager has no profiler; give one to keep a profile")
        return self.profiler

    def _consolidator(self) -> Consolidator:
        """The consolidator; raises ``ValueError`` without one."""
        if self.consolidator is None:
            raise ValueError(
                "this manager has no consolidator; give one to consolidate"
            )
        return self.consolidator

    def _extractor(self) -> BaseExtractor:
        """The extractor; raises ``ValueError`` without one."""
        if self.extractor is None:
            raise ValueError(
                "this manager has no extractor; give one to remember content"
            )
        return self.extractor

    def _item(
        self,
        content: str,
        kind: MemoryKind | str,
        origin: MemoryOrigin | str,
        pinned: bool,
        expires_on: date | None,
        expires_when: str | None,
        author: str,
        session_id: str | None,
    ) -> MemoryItem:
        """The memory item written directly: this owner's, by ``author``."""
        return MemoryItem(
            content=content,
            kind=kind,
            origin=origin,
            owner_id=self.owner_id,
            author=author,
            pinned=pinned,
            expires_on=expires_on,
            expires_when=expires_when,
            session_id=session_id,
        )

    def _new_part(
        self, extractor: BaseExtractor, content: Content, unread: list[str]
    ) -> tuple[Content | None, list[Entry]]:
        """The part of ``content`` with the ``unread`` keys, and the entries read just before it; ``None`` for nothing new."""
        if not unread:
            return None, []
        if not isinstance(content, list):
            return content, []
        readable = set(extractor.sources(content))
        entries = [entry for entry in content if entry.id_ in readable]
        fresh = set(unread)
        new = [entry for entry in entries if entry.id_ in fresh]
        first = entries.index(new[0])
        return new, entries[max(0, first - self.remember_context) : first]

    def _write(self, found: list[MemoryItem]) -> Plan:
        """Fit ``found`` with the stored memories and write; without a reconciler, add them as they are."""
        if self.reconciler is not None:
            return self.reconciler.reconcile(found)
        for item in found:
            self.storage.add(item)
        return Plan(add=list(found))

    async def _write_async(self, found: list[MemoryItem]) -> Plan:
        """``_write``, through the components' async twins."""
        if self.reconciler is not None:
            return await self.reconciler.reconcile_async(found)
        for item in found:
            await self.storage.add_async(item)
        return Plan(add=list(found))

    def _capped(self, found: list[MemoryItem]) -> list[MemoryItem]:
        """Without a selector: the pinned candidates, then the first ``recall_limit`` others."""
        pinned = [item for item in found if item.pinned]
        others = [item for item in found if not item.pinned]
        return pinned + others[: self.recall_limit]
