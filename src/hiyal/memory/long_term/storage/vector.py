"""The vector storage interface: a storage that also finds memories by meaning."""

import asyncio
from abc import abstractmethod
from collections.abc import Iterable
from datetime import date
from .base import BaseStorage, PinnedFilter
from ..schemas import MemoryItem, MemoryKind
from ....utility import Checks, Embed, Embeddings


class BaseVectorStorage(BaseStorage):
    """A storage that keeps a vector for each item, so ``similar`` finds items by meaning.

    The embedding model is the app's: ``embed`` takes a list of texts and
    returns one vector for each, e.g. with OpenAI::

        def embed(texts):
            response = client.embeddings.create(model="text-embedding-3-small", input=texts)
            return [row.embedding for row in response.data]

    An item is embedded when it is added or updated (its content), and a
    query when it is searched. Texts go to ``embed`` at most
    ``embed_batch_size`` at a time.

    **One model per storage.** Vectors from different models cannot be
    compared: when you change the model, start a new storage.
    """

    embed: Embed
    embed_batch_size: int

    def _set_embed(self, embed: Embed, embed_batch_size: int) -> None:
        """Keep ``embed``; raises ``TypeError`` if it cannot be called, ``ValueError`` for a bad ``embed_batch_size``."""
        if not callable(embed):
            raise TypeError(f"embed must be callable, got {type(embed).__name__}")
        self.embed = embed
        self.embed_batch_size = Checks.positive_int(
            embed_batch_size, "embed_batch_size"
        )

    def _vectors(self, texts: list[str]) -> list[list[float]]:
        """``embed``'s vectors for ``texts``, asked ``embed_batch_size`` at a time."""
        return Embeddings.in_batches(self.embed, texts, self.embed_batch_size)

    @abstractmethod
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
        """The owner's items closest in meaning to ``query``, the closest first, up to ``limit``.

        Unlike ``search``, it returns the closest ones, related or not;
        judging them is the selectors' job. ``min_similarity``, from 0 to 1,
        leaves out those less similar than that (cosine similarity): a good
        value depends on the embedding model. ``kinds``, ``pinned`` and
        ``unexpired_on`` filter as in ``items``. A blank query finds nothing,
        without calling ``embed``.

        Raises ``TypeError`` for a query that is not a string, and
        ``ValueError`` for bad filters, a ``limit`` that is not a positive
        integer, or a ``min_similarity`` outside 0 to 1.
        """

    async def similar_async(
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
        """``similar``, in a worker thread by default."""
        return await asyncio.to_thread(
            lambda: self.similar(
                owner_id,
                query,
                limit=limit,
                kinds=kinds,
                pinned=pinned,
                unexpired_on=unexpired_on,
                current=current,
                min_similarity=min_similarity,
            )
        )

    @staticmethod
    def check_similarity(value: object) -> float | None:
        """``value`` as a least similarity, from 0 to 1, or ``None``; raises ``ValueError`` otherwise."""
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
            raise ValueError(f"min_similarity must be a number from 0 to 1, got {value!r}")
        return float(value)
