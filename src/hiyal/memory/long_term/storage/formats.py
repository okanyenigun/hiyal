"""How a ``FileStorage`` lays memory items out in its file, one format per extension.

Every format is lossless: each item is kept as its JSON record, so it can be
read back exactly. ``.txt`` and ``.md`` also show each item's content, so a
person can read the file; that text is ignored when reading. A file holds
many owners, and each record names its own (``owner_id``).
"""

import json
from abc import ABC, abstractmethod
from typing import Any
from ..schemas import MemoryItem

# The line breaks str.splitlines() finds that JSON does not escape, with their JSON escapes:
# a record holding one raw would be split in two when the file is read.
# Written as escapes, not raw characters, so no editor can strip them as "unusual line terminators".
LINE_BREAK_ESCAPES = {"\x85": "\\u0085", "\u2028": "\\u2028", "\u2029": "\\u2029"}


class FileFormat(ABC):
    """Writes items as blocks of text, and finds their records again.

    Each block holds the item's JSON record (``_encode``); a format only
    decides how the record is laid out around it, and how to find it again
    (``_find``).
    """

    @abstractmethod
    def block(self, item: MemoryItem) -> str:
        """The text appended to the file for ``item``, ending with a newline."""

    @abstractmethod
    def _find(self, text: str) -> list[str]:
        """The JSON records found in the file's ``text``, in file order."""

    def records(self, text: str) -> list[dict[str, Any]]:
        """Every item's JSON in the file's ``text``, in file order, without rebuilding the items."""
        return [json.loads(record) for record in self._find(text)]

    @staticmethod
    def _encode(item: MemoryItem) -> str:
        """The item as JSON on one line.

        JSON escapes most line breaks but not U+0085, U+2028 and U+2029,
        which ``str.splitlines()`` also breaks at; they are written as their
        JSON escapes (``LINE_BREAK_ESCAPES``), which read back as the same
        characters.
        """
        record = item.model_dump_json()
        for character, escape in LINE_BREAK_ESCAPES.items():
            record = record.replace(character, escape)
        return record

    @staticmethod
    def _title(item: MemoryItem) -> list[str]:
        """The item's kind, owner and ID for a heading, each kept on one line.

        A line break in an ID could otherwise start a line that reads as a record.
        """
        return [
            " ".join(part.splitlines())
            for part in (item.kind.value, item.owner_id, item.id_)
        ]


class JsonLinesFormat(FileFormat):
    """``.jsonl``: one record per line, nothing else."""

    def block(self, item: MemoryItem) -> str:
        return self._encode(item) + "\n"

    def _find(self, text: str) -> list[str]:
        return [line for line in (raw.strip() for raw in text.splitlines()) if line]


class TextFormat(FileFormat):
    """``.txt``: a header, the content indented, then the record.

    ::

        === semantic · user-42 · 7de59230-... ===
            The user prefers train travel over short flights.
        @item {"id_":"7de59230-...", ...}

    The content lines are indented, so none can start with ``@item``.
    """

    PREFIX = "@item "

    def block(self, item: MemoryItem) -> str:
        readable = "\n".join(f"    {line}" for line in item.content.splitlines())
        header = " · ".join(self._title(item))
        return f"=== {header} ===\n{readable}\n{self.PREFIX}{self._encode(item)}\n\n"

    def _find(self, text: str) -> list[str]:
        return [
            line[len(self.PREFIX) :]
            for line in text.splitlines()
            if line.startswith(self.PREFIX)
        ]


class MarkdownFormat(FileFormat):
    """``.md``: a heading, the content as a quote, then the record in a comment.

    ::

        ## semantic · user-42 · `7de59230-...`

        > The user prefers train travel over short flights.

        <!-- hiyal-item {"id_":"7de59230-...", ...} -->

    The comment hides the record when the Markdown is rendered. Every ``>``
    in the record is written as ``\\u003e`` (the same character in JSON), so
    it cannot close the comment early. The content lines are quoted, so none
    can start with the comment marker.
    """

    START = "<!-- hiyal-item "
    END = " -->"

    def block(self, item: MemoryItem) -> str:
        readable = "\n".join(
            f"> {line}" if line else ">" for line in item.content.splitlines()
        )
        kind, owner_id, item_id = self._title(item)
        record = self._encode(item).replace(">", "\\u003e")
        return f"## {kind} · {owner_id} · `{item_id}`\n\n{readable}\n\n{self.START}{record}{self.END}\n\n"

    def _find(self, text: str) -> list[str]:
        return [
            line[len(self.START) : -len(self.END)]
            for line in text.splitlines()
            if line.startswith(self.START) and line.endswith(self.END)
        ]


# The format for each supported file extension.
FORMATS: dict[str, FileFormat] = {
    ".jsonl": JsonLinesFormat(),
    ".txt": TextFormat(),
    ".md": MarkdownFormat(),
}
