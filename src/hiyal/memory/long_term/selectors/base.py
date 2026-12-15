"""The selector: one step in judging which candidates help with a request, linked to the next one in a chain."""

from abc import ABC, abstractmethod
from typing import Self
from ..schemas import MemoryItem


class BaseSelector(ABC):
    """One step in judging candidates; steps link into a chain, each judging what the previous one kept.

    Reading memory is two steps. **Search** finds candidates in a storage,
    fast and rough (``CandidateSearch``). **Selection** judges them, slow and
    careful: which really help with the request, and in what order. Selectors
    work on the items they are given, never on a storage::

        candidates = search.find("user-42", query)
        picked = LLMSelector(llm).select(query, candidates)

    ``select`` on the first step runs the chain in the order written. A step
    only picks: it returns some of the items it was given, in any order (e.g.
    the most useful first), never new ones. It changes nothing.

    **Pinned memories are always picked.** They skip the steps and lead the
    result, so no step can drop one.

    In async code, ``select_async`` runs the chain the same way, calling each
    step's ``_pick_async``. By default that runs ``_pick`` directly; a step
    that waits on something, such as an LLM, overrides it.
    """

    _next: "BaseSelector | None" = None

    def then(self, step: "BaseSelector") -> Self:
        """Link ``step``, and the steps after it, at the end of this chain; returns this step.

        It returns the chain's first step, so calls can be stacked and the
        result is the selector to call. Raises ``TypeError`` for something
        that is not a selector, and ``ValueError`` for a step already in the
        chain, which would make the chain loop.
        """
        if not isinstance(step, BaseSelector):
            raise TypeError(f"a chain links selectors, not a {type(step).__name__}")
        chain = self._chain()
        linked = {id(member) for member in chain}
        if any(id(member) in linked for member in step._chain()):
            raise ValueError("a selector can be in a chain only once")
        chain[-1]._next = step
        return self

    def select(self, query: str, items: list[MemoryItem]) -> list[MemoryItem]:
        """The memories of ``items`` that help with ``query``: the pinned ones first, then what the chain picked.

        The query is a plain text that the caller prepares: it knows what is
        being asked. Raises ``TypeError`` for a query that is not a string,
        and ``ValueError`` when a step returns something it was not given.
        """
        pinned, others = self._split(query, items)
        for step in self._chain():
            others = step._checked(others, step._pick(query, list(others)))
        return pinned + others

    async def select_async(
        self, query: str, items: list[MemoryItem]
    ) -> list[MemoryItem]:
        """``select``, for async code: each step runs ``_pick_async``."""
        pinned, others = self._split(query, items)
        for step in self._chain():
            others = step._checked(others, await step._pick_async(query, list(others)))
        return pinned + others

    @abstractmethod
    def _pick(self, query: str, items: list[MemoryItem]) -> list[MemoryItem]:
        """This step's one job: which of ``items`` to keep for ``query``; ``items`` may be empty."""

    async def _pick_async(
        self, query: str, items: list[MemoryItem]
    ) -> list[MemoryItem]:
        """``_pick``, run directly by default."""
        return self._pick(query, items)

    @staticmethod
    def _split(
        query: str, items: list[MemoryItem]
    ) -> tuple[list[MemoryItem], list[MemoryItem]]:
        """The pinned items and the others; raises ``TypeError`` unless ``query`` is a string."""
        if not isinstance(query, str):
            raise TypeError(f"query must be a str, got {type(query).__name__}")
        return [i for i in items if i.pinned], [i for i in items if not i.pinned]

    def _checked(
        self, given: list[MemoryItem], kept: list[MemoryItem]
    ) -> list[MemoryItem]:
        """``kept``, when each is one of ``given``, once; raises ``ValueError`` otherwise."""
        left = {id(item) for item in given}
        for item in kept:
            if id(item) not in left:
                raise ValueError(
                    f"{type(self).__name__} returned a memory it was not given, or one twice; "
                    "a selector only picks"
                )
            left.remove(id(item))
        return kept

    def _chain(self) -> list["BaseSelector"]:
        """This step and every step after it, in order."""
        chain: list[BaseSelector] = []
        step: BaseSelector | None = self
        while step is not None:
            chain.append(step)
            step = step._next
        return chain
