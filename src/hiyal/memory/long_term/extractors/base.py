"""The extractor interface: content in, memory items out."""

import asyncio
import hashlib
from abc import ABC, abstractmethod
from datetime import date
from ..schemas import RECALLED, Memory, MemoryItem, MemoryKind, MemoryOrigin
from ...short_term.schemas import Context, Entry, EntryKind
from ....models.schemas import LLMResponse
from ....prompts.hub import hub
from ....utility import Checks

# What an extractor reads: a plain text, one response, or short-term memory entries.
Content = str | LLMResponse | list[Entry]


class BaseExtractor(ABC):
    """Turns a content into memory items for one owner. It stores nothing.

    The content is a plain text, one ``LLMResponse``, or short-term memory
    entries (e.g. ``manager.entries``). A subclass only decides what is worth
    remembering in the text (``_extract``); the items' owner, author, IDs,
    times and sources are set here. ``author`` names which part of the system
    wrote them.

    **Sources.** Each item records what it was read from (``source_ids``): the
    IDs of the entries read, the response's ID, or the text's hash
    (``sources``). Every item of one call names all of them, so none is
    missed. It also records the session (``session_id``) and the day the
    content is from (``source_date``).

    Of short-term entries, three kinds are not read: system prompts (the
    app's instructions, not something learned), pin records, and memories
    recalled from long-term memory, which would be learned all over again.

    **Only the user can teach a way of doing things.** A procedural memory
    whose origin is not the user is dropped: it is followed as an instruction
    later, so a line in a file, a tool result or the model's own words must
    not become one. An app that wants such a how-to writes the item itself.
    The rule rests on the origin, so state ``origin`` when you know it.
    """

    author: str = "extractor"

    def extract(
        self,
        content: Content,
        owner_id: str,
        *,
        context: list[Entry] | None = None,
        session_id: str | None = None,
        content_date: date | None = None,
        origin: MemoryOrigin | None = None,
    ) -> list[MemoryItem]:
        """The new memory items found in ``content``, for ``owner_id``; often none.

        ``context`` holds entries read before, such as the messages just
        before ``content``: they are shown so that a reply like "yes, keep
        that in mind" can be understood, but nothing is learned from them.

        ``session_id`` is the short-term session the content is from, and
        ``content_date`` the day it is from, so that "yesterday" can be
        remembered as a date; today by default. Give it when extracting from
        an older conversation or document.

        ``origin`` says where the whole content came from, and then every item
        has it. Give it for a single document or tool result, so that nothing
        written inside can pass as the user. Without it, the origin of each
        memory is judged from the content.

        A content with nothing to read gives none without calling
        ``_extract``. Raises ``TypeError`` for another type of content.
        """
        text, origin, content_date = self._prepare(
            content, owner_id, context, session_id, content_date, origin
        )
        if not text:
            return []
        found = self._extract(text, content_date, origin)
        return self._items(found, owner_id, origin, content, session_id, content_date)

    async def extract_async(
        self,
        content: Content,
        owner_id: str,
        *,
        context: list[Entry] | None = None,
        session_id: str | None = None,
        content_date: date | None = None,
        origin: MemoryOrigin | None = None,
    ) -> list[MemoryItem]:
        """``extract``, for async code: runs ``_extract_async``."""
        text, origin, content_date = self._prepare(
            content, owner_id, context, session_id, content_date, origin
        )
        if not text:
            return []
        found = await self._extract_async(text, content_date, origin)
        return self._items(found, owner_id, origin, content, session_id, content_date)

    @classmethod
    def sources(cls, content: Content) -> list[str]:
        """The keys of what ``extract`` reads in ``content``, as its items record them in ``source_ids``.

        An entry's ID for each entry it reads, a response's ID, or
        ``"sha256:"`` and the hash of a text. Raises ``TypeError`` for another
        type of content.
        """
        if isinstance(content, str):
            return [cls.text_key(content)] if content.strip() else []
        if isinstance(content, LLMResponse):
            return [content.id_]
        return [entry.id_ for entry in cls._entries(content) if cls._read(entry)]

    @staticmethod
    def text_key(text: str) -> str:
        """The key of a plain text: ``"sha256:"`` and its hash, so the same text has the same key."""
        return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _prepare(
        self,
        content: Content,
        owner_id: str,
        context: list[Entry] | None,
        session_id: str | None,
        content_date: date | None,
        origin: MemoryOrigin | None,
    ) -> tuple[str, MemoryOrigin | None, date]:
        """Check the arguments; the text to read (empty for nothing), the origin and the day."""
        Checks.non_empty_string(owner_id, "owner_id")
        if session_id is not None:
            Checks.non_empty_string(session_id, "session_id")
        origin = None if origin is None else MemoryOrigin(origin)
        content_date = content_date or date.today()
        text = self._text(content)
        if not text.strip():
            return "", origin, content_date
        earlier = self._text(self._entries(context or []))
        if earlier.strip():
            text = hub.get("memory/extract_context", "v1").format(
                earlier=earlier, new=text
            )
        return text, origin, content_date

    @abstractmethod
    def _extract(
        self, text: str, content_date: date, origin: MemoryOrigin | None
    ) -> list[Memory]:
        """What is worth remembering in ``text``, which is from ``content_date`` and, when known, ``origin``."""

    async def _extract_async(
        self, text: str, content_date: date, origin: MemoryOrigin | None
    ) -> list[Memory]:
        """``_extract``, in a worker thread by default."""
        return await asyncio.to_thread(self._extract, text, content_date, origin)

    @classmethod
    def _text(cls, content: Content) -> str:
        """The ``content`` as the text to read, showing who said what."""
        if isinstance(content, str):
            return content
        if isinstance(content, LLMResponse):
            return content.to_text()
        return "\n\n".join(e.to_text() for e in cls._entries(content) if cls._read(e))

    @staticmethod
    def _entries(content: object) -> list[Entry]:
        """``content`` as a list of short-term entries; raises ``TypeError`` when it is something else."""
        if isinstance(content, list) and all(isinstance(e, Entry) for e in content):
            return content
        raise TypeError(
            "content must be a str, an LLMResponse or a list of short-term memory "
            f"entries, got {type(content).__name__}"
        )

    @staticmethod
    def _read(entry: Entry) -> bool:
        """Whether there is something to learn from ``entry``."""
        if entry.kind in (EntryKind.SYSTEM_PROMPT, EntryKind.PIN):
            return False
        return not (
            isinstance(entry.payload, Context) and entry.payload.source == RECALLED
        )

    def _items(
        self,
        found: list[Memory],
        owner_id: str,
        origin: MemoryOrigin | None,
        content: Content,
        session_id: str | None,
        content_date: date,
    ) -> list[MemoryItem]:
        """A memory item for each memory ``found``: its fields, plus the owner, the author, a new ID, the time now and the sources.

        A given ``origin`` replaces the one found. Procedural memories not
        from the user are left out (see the class).
        """
        sources = self.sources(content)
        items = [
            MemoryItem(
                **{
                    **memory.model_dump(include=set(Memory.model_fields)),
                    **({} if origin is None else {"origin": origin}),
                },
                owner_id=owner_id,
                author=self.author,
                source_date=content_date,
                session_id=session_id,
                source_ids=sources,
            )
            for memory in found
        ]
        return [
            item
            for item in items
            if item.kind is not MemoryKind.PROCEDURAL
            or item.origin is MemoryOrigin.USER
        ]
