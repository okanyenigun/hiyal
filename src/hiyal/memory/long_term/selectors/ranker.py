"""LLMRanker: an LLM orders the memories by how useful they are for the query."""

from .llm import LLMSelector
from ..schemas import MemoryItem, PickedMemories


class LLMRanker(LLMSelector):
    """Orders the memories by usefulness and keeps the top ``max_items``.

    Where ``LLMSelector`` decides *which* memories help, and may pick none,
    this decides their *order*: it never drops one for being irrelevant, so it
    returns ``max_items`` whenever it was given that many. Use it on the
    candidates a search found::

        LLMRanker(llm, max_items=5).select(query, search.find("user-42", query))

    Anything the answer leaves out follows in the order it was given. With a
    blank query the order is kept. Batches work as in ``LLMSelector``.
    """

    def __init__(
        self,
        llm,
        *,
        max_items: int = 10,
        batch_size: int = 100,
        max_concurrency: int = 4,
        instructions: str | None = None,
        prompt_name: str = "memory/rank",
        prompt_version: str = "v1",
    ) -> None:
        super().__init__(
            llm,
            max_items=max_items,
            batch_size=batch_size,
            max_concurrency=max_concurrency,
            instructions=instructions,
            prompt_name=prompt_name,
            prompt_version=prompt_version,
        )

    def _without_query(self, items: list[MemoryItem]) -> list[MemoryItem]:
        return items[: self.max_items]

    def _picked(
        self, answer: PickedMemories, items: list[MemoryItem]
    ) -> list[MemoryItem]:
        ranked = super()._picked(answer, items)
        chosen = {id(item) for item in ranked}
        rest = [item for item in items if id(item) not in chosen]
        return (ranked + rest)[: self.max_items]
