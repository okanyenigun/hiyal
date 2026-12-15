"""Embeddings: the app's function that turns texts into vectors, called a batch at a time."""

from collections.abc import Callable, Sequence

# Turns texts into vectors, one for each, in order.
Embed = Callable[[list[str]], Sequence[Sequence[float]]]


class Embeddings:
    """Helpers for calling an app's ``Embed`` function."""

    @staticmethod
    def in_batches(
        embed: Embed, texts: list[str], batch_size: int
    ) -> list[list[float]]:
        """``embed``'s vectors for ``texts``, asked at most ``batch_size`` texts at a time.

        Embedding APIs limit how many texts one request takes. Raises
        ``ValueError`` unless there is one vector for each text, all of the same
        length.
        """
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            answer = [[float(number) for number in vector] for vector in embed(batch)]
            if len(answer) != len(batch):
                raise ValueError(
                    f"embed returned {len(answer)} vectors for {len(batch)} texts"
                )
            vectors += answer
        if len({len(vector) for vector in vectors}) > 1:
            raise ValueError("embed returned vectors of different lengths")
        return vectors
