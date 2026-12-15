"""LLMSelector: an LLM picks the memories that help with the query."""

import asyncio
from .base import BaseSelector
from ..schemas import MemoryItem, PickedMemories
from ....models.bases import BaseLLM
from ....prompts.hub import hub
from ....utility import Checks, Extraction


class LLMSelector(BaseSelector):
    """Asks an LLM which memories help with the query, by meaning.

    The LLM sees each memory's kind, origin, date and content under a number,
    and answers with numbers, so it cannot make a memory up. It returns up to
    ``max_items``, the most useful first. Pinned memories never reach it (see
    ``BaseSelector``) and do not count towards the limit.

    Up to ``batch_size`` memories are judged in one call. More are read in
    batches, each batch picking its best, until the picks fit one call, which
    chooses among them. That last call matters: it orders the result, and
    drops an old fact that another batch's newer one replaces::

        250 memories   [100][100][50]   3 calls, each picks up to 10
        30 picks       [30]             1 call chooses the final 10

    With no memories or a blank query it picks nothing, without calling the
    LLM. A failed or unreadable answer raises,
    so it is not taken for "nothing is relevant". ``select_async`` needs an
    LLM with an async client, and reads the batches of a round at the same
    time.

    Give it candidates from a search, so it reads only what could be picked::

        LLMSelector(llm).select(query, search.find("user-42", query))
    """

    def __init__(
        self,
        llm: BaseLLM,
        *,
        max_items: int = 10,
        batch_size: int = 100,
        instructions: str | None = None,
        prompt_name: str = "memory/select",
        prompt_version: str = "v1",
    ) -> None:
        """Pick with ``llm``, following ``instructions``, or else the hub prompt ``prompt_name`` at ``prompt_version``.

        Raises ``ValueError`` unless ``max_items`` and ``batch_size`` are
        positive integers with ``max_items`` the smaller, so that a round of
        batches always leaves fewer memories than it read.
        """
        self.llm = llm
        self.max_items = Checks.positive_int(max_items, "max_items")
        self.batch_size = Checks.positive_int(batch_size, "batch_size")
        if max_items >= batch_size:
            raise ValueError(
                f"max_items ({max_items}) must be smaller than batch_size ({batch_size})"
            )
        instructions = (
            hub.get(prompt_name, prompt_version)
            if instructions is None
            else Checks.non_empty_string(instructions, "instructions")
        )
        limit = hub.get("memory/select_limit", "v1").format(max_items=max_items)
        self.instructions = f"{instructions}\n\n{limit}"

    def _pick(self, query: str, items: list[MemoryItem]) -> list[MemoryItem]:
        if not query.strip():
            return self._without_query(items)
        while len(items) > self.batch_size:
            items = [
                picked
                for batch in self._batches(items)
                for picked in self._ask(query, batch)
            ]
        return self._ask(query, items)

    async def _pick_async(
        self, query: str, items: list[MemoryItem]
    ) -> list[MemoryItem]:
        if not query.strip():
            return self._without_query(items)
        while len(items) > self.batch_size:
            picks = await asyncio.gather(
                *(self._ask_async(query, batch) for batch in self._batches(items))
            )
            items = [picked for batch in picks for picked in batch]
        return await self._ask_async(query, items)

    def _without_query(self, items: list[MemoryItem]) -> list[MemoryItem]:
        """What a blank query gets: nothing, as nothing can be relevant to it."""
        return []

    def _batches(self, items: list[MemoryItem]) -> list[list[MemoryItem]]:
        """``items`` in order, ``batch_size`` at a time."""
        return [
            items[start : start + self.batch_size]
            for start in range(0, len(items), self.batch_size)
        ]

    def _ask(self, query: str, items: list[MemoryItem]) -> list[MemoryItem]:
        """What one call picks from ``items``; none, without a call, from none."""
        if not items:
            return []
        text = self._text(query, items)
        answer = Extraction.extract(self.llm, self.instructions, text, PickedMemories)
        return self._picked(answer, items)

    async def _ask_async(self, query: str, items: list[MemoryItem]) -> list[MemoryItem]:
        """``_ask``, on the LLM's async client."""
        if not items:
            return []
        text = self._text(query, items)
        answer = await Extraction.extract_async(
            self.llm, self.instructions, text, PickedMemories
        )
        return self._picked(answer, items)

    @staticmethod
    def _text(query: str, items: list[MemoryItem]) -> str:
        """The request and the numbered memories, one per line.

        A memory's content is joined into its line, so that a line break in it
        cannot start what looks like another memory.
        """
        lines = [
            f"{number}. [{item.kind.value} · from {item.origin.value} · "
            f"remembered {item.source_date.isoformat()}] {' '.join(item.content.split())}"
            for number, item in enumerate(items, start=1)
        ]
        return f"Request:\n{query}\n\nMemories:\n" + "\n".join(lines)

    def _picked(
        self, answer: PickedMemories, items: list[MemoryItem]
    ) -> list[MemoryItem]:
        """The items the answer numbers, each once, up to ``max_items``; raises ``ValueError`` for a number not in the list."""
        numbers = list(dict.fromkeys(answer.numbers))
        unknown = [n for n in numbers if not 1 <= n <= len(items)]
        if unknown:
            raise ValueError(
                f"the answer picks numbers {unknown} of {len(items)} memories"
            )
        return [items[n - 1] for n in numbers[: self.max_items]]
