"""Words: splitting texts into words in any language, and ranking memories by the words they share with a query."""

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from stop_words import StopWordError, get_stop_words
from .schemas import MemoryItem


class Words:
    """How the texts of one language are split into words, and which of them to ignore.

    It works for any language that puts spaces between words (not, for
    example, Chinese or Japanese). Name the ``language`` to ignore its common
    words, from the ``stop-words`` package. Without it no word is ignored, and
    common words such as "the" count, only for little. Those lists are broad
    (English leaves out "work", "home" and "never"), so leave ``language``
    unset if such words must match.

    ``rank`` scores with BM25, whose two settings are ``k1`` and ``b``.
    """

    def __init__(
        self,
        language: str | None = None,
        stop_words: Iterable[str] = (),
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        """``language`` is a code or name, such as ``"tr"`` or ``"turkish"``; ``stop_words`` are your own, ignored too.

        ``k1`` and ``b`` are BM25's settings, at their usual values by default:
        ``k1`` is how soon a word repeated in a memory stops adding to its
        score (0: once is as good as many times), and ``b``, from 0 to 1, how
        much a long memory is discounted (0: not at all).

        Raises ``ValueError`` when there is no stop word list for ``language``,
        a negative ``k1``, or a ``b`` outside 0 to 1.
        """
        if isinstance(k1, bool) or not isinstance(k1, (int, float)) or k1 < 0:
            raise ValueError(f"k1 must be a number of 0 or more, got {k1!r}")
        if isinstance(b, bool) or not isinstance(b, (int, float)) or not 0 <= b <= 1:
            raise ValueError(f"b must be a number from 0 to 1, got {b!r}")
        self.k1 = float(k1)
        self.b = float(b)
        self.language = language
        self.turkish = language in ("tr", "turkish")  # its capital I is a dotless ı
        try:
            listed = [] if language is None else get_stop_words(language)
        except StopWordError as error:
            raise ValueError(str(error)) from error
        self.stop_words = frozenset(
            word for given in [*listed, *stop_words] for word in self.tokens(given)
        )

    def tokens(self, text: str) -> list[str]:
        """Every word of ``text``, in lower case.

        "İ" is made a plain "i" first: lowered as it is, it would carry a
        separate dot that cuts its word in two.
        """
        text = unicodedata.normalize("NFC", text).replace("İ", "i")
        if self.turkish:
            text = text.replace("I", "ı")
        return re.findall(r"\w+", text.casefold())

    def terms(self, text: str) -> list[str]:
        """The words of ``text`` worth matching: in lower case, without the stop words."""
        return [word for word in self.tokens(text) if word not in self.stop_words]

    def rank(
        self, query: str, items: list[MemoryItem], limit: int | None = None
    ) -> list[MemoryItem]:
        """The ``items`` sharing words with ``query``, the best match first (BM25), up to ``limit``.

        A word rare among the items counts for more. An item sharing no word
        is left out.
        """
        wanted = set(self.terms(query))
        if not wanted or not items:
            return []
        texts = [Counter(self.terms(item.content)) for item in items]
        average = sum(sum(text.values()) for text in texts) / len(texts) or 1
        rarity = {}
        for word in wanted:
            holding = sum(word in text for text in texts)
            rarity[word] = math.log(1 + (len(texts) - holding + 0.5) / (holding + 0.5))
        scored = []
        for item, text in zip(items, texts):
            length = self.k1 * (1 - self.b + self.b * sum(text.values()) / average)
            score = sum(
                rarity[word] * text[word] * (self.k1 + 1) / (text[word] + length)
                for word in wanted
                if word in text
            )
            if score > 0:
                scored.append((score, item))
        scored.sort(
            key=lambda pair: pair[0], reverse=True
        )  # stable: ties keep their order
        ranked = [item for _, item in scored]
        return ranked if limit is None else ranked[:limit]
