"""CandidateSearch: several searches of a storage, merged into one list of candidates for the selectors."""

import asyncio
from collections.abc import Collection
from datetime import date
from .sources import BaseSource
from ..schemas import MemoryItem
from ..storage import BaseStorage


class CandidateSearch:
    """Finds the candidates for a query in a storage: a few dozen out of millions, for the selectors to judge.

    Each source finds its own candidates (``WordSearch``, ``MeaningSearch``,
    ``RecentSearch``), and their lists are merged::

        search = CandidateSearch(storage, [WordSearch(30), MeaningSearch(30), RecentSearch(10)])
        candidates = search.find("user-42", "Plan a trip to Vienna.")
        picked = LLMSelector(llm).select("Plan a trip to Vienna.", candidates)

    - **Merging** is by reciprocal rank fusion: an item gets
      ``1 / (rank_constant + its place)`` from each list it is in, places
      counted from 1, and the items are sorted by their total. So an item
      found by several sources comes first, and each appears once. Equal
      totals keep the order the sources found them in.
    - **Pinned items** always come first, unless expired: selectors keep
      them anyway, so no source spends its limit on them.
    - **Expired items** are left out: those expired before ``unexpired_on``,
      today by default. So are **ended** ones (see ``MemoryItem.ended``).

    It only reads the storage, and changes nothing.
    """

    def __init__(
        self,
        storage: BaseStorage,
        sources: list[BaseSource],
        *,
        rank_constant: int = 60,
    ) -> None:
        """Search ``storage`` with ``sources``; ``rank_constant`` softens the lead of the first places (60 is the usual value).

        Raises ``TypeError`` for something that is not a storage or a
        source, or a source that cannot search this storage, and
        ``ValueError`` for no sources or a ``rank_constant`` below 0.
        """
        if not isinstance(storage, BaseStorage):
            raise TypeError(
                f"storage must be a BaseStorage, got {type(storage).__name__}"
            )
        sources = list(sources)
        if not sources:
            raise ValueError("candidate search needs at least one source")
        for source in sources:
            if not isinstance(source, BaseSource):
                raise TypeError(
                    f"sources must be BaseSource objects, got {type(source).__name__}"
                )
            source.check(storage)
        if (
            isinstance(rank_constant, bool)
            or not isinstance(rank_constant, int)
            or rank_constant < 0
        ):
            raise ValueError(
                f"rank_constant must be a whole number of 0 or more, got {rank_constant!r}"
            )
        self.storage = storage
        self.sources = sources
        self.rank_constant = rank_constant

    def find(
        self,
        owner_id: str,
        query: str,
        *,
        unexpired_on: date | None = None,
        exclude: Collection[str] = (),
        current: bool | None = True,
    ) -> list[MemoryItem]:
        """The owner's candidates for ``query``: the pinned items, then the merged finds of the sources.

        ``exclude`` holds the IDs of items to leave out, such as those
        already in the conversation. Ended items are left out too; with
        ``current=None`` they are found as well (the reconciler wants them).

        Raises ``TypeError`` for a query that is not a string or an
        ``exclude`` given as one string.
        """
        day = self._check(query, unexpired_on, exclude)
        pinned = self.storage.items(
            owner_id, pinned="only", unexpired_on=day, current=current
        )
        found = [
            source.find(self.storage, owner_id, query, day, current)
            for source in self.sources
        ]
        return self._merged(pinned, found, exclude)

    async def find_async(
        self,
        owner_id: str,
        query: str,
        *,
        unexpired_on: date | None = None,
        exclude: Collection[str] = (),
        current: bool | None = True,
    ) -> list[MemoryItem]:
        """``find``, for async code: the sources search at the same time."""
        day = self._check(query, unexpired_on, exclude)
        pinned, *found = await asyncio.gather(
            self.storage.items_async(
                owner_id, pinned="only", unexpired_on=day, current=current
            ),
            *(
                source.find_async(self.storage, owner_id, query, day, current)
                for source in self.sources
            ),
        )
        return self._merged(pinned, found, exclude)

    @staticmethod
    def _check(query: str, unexpired_on: date | None, exclude: Collection[str]) -> date:
        """The day to judge expiry on; raises ``TypeError`` for a bad query or ``exclude``."""
        if not isinstance(query, str):
            raise TypeError(f"query must be a str, got {type(query).__name__}")
        if isinstance(exclude, str):  # "abc" would read as the IDs "a", "b", "c"
            raise TypeError("exclude must be a collection of IDs, not a str")
        return unexpired_on or date.today()

    def _merged(
        self,
        pinned: list[MemoryItem],
        found: list[list[MemoryItem]],
        exclude: Collection[str],
    ) -> list[MemoryItem]:
        """The pinned items, then the sources' finds merged by reciprocal rank fusion, without ``exclude``."""
        left_out = set(exclude)
        scores: dict[str, float] = {}
        items: dict[str, MemoryItem] = {}  # in the order first found
        for ranked in found:
            for place, item in enumerate(ranked, start=1):
                items.setdefault(item.id_, item)
                scores[item.id_] = scores.get(item.id_, 0.0) + 1 / (
                    self.rank_constant + place
                )
        merged = sorted(items.values(), key=lambda item: -scores[item.id_])  # stable
        return [item for item in [*pinned, *merged] if item.id_ not in left_out]
