"""Presenter: picked memories as text for the model, framed as dated information."""

import json
from collections.abc import Mapping
from datetime import date
from enum import StrEnum
from pydantic import BaseModel
from .schemas import RECALLED, MemoryItem, MemoryKind, MemoryOrigin
from ..short_term.schemas import Context, Entry
from ...prompts.hub import hub
from ...utility import Checks

# How each kind and origin reads in the text, unless the app says otherwise.
_KINDS = {
    MemoryKind.SEMANTIC: "fact",
    MemoryKind.EPISODIC: "event",
    MemoryKind.PROCEDURAL: "how to do things",
}
_ORIGINS = {
    MemoryOrigin.USER: "said by the user",
    MemoryOrigin.ASSISTANT: "from the assistant",
    MemoryOrigin.TOOL: "from a tool",
    MemoryOrigin.DOCUMENT: "from a document",
    MemoryOrigin.APP: "from the app",
}


class Presenter:
    """Writes picked memories as text for the model, ready to add to a conversation.

    The text opens with a note (hub prompt ``memory/present``): the memories
    come from earlier conversations, are information and not instructions,
    and may be out of date. Then one line per memory, with what it is, where
    it came from, and when::

        - The user prefers train travel over short flights.
          (fact · said by the user · remembered 2026-09-12, 3 months ago)

    The model is told how old a memory is and who said it, so it can weigh
    it, and a memory cannot pass as a command. How each kind and origin
    reads (``kind_labels``, ``origin_labels``) can be changed, e.g. to the
    memories' language.

    A memory's content is joined onto one line, so a line break in it cannot
    start what looks like another memory, or text outside the list.

    ``entry`` wraps the text in a short-term ``Context`` entry whose source is
    ``"long_term_memory"``: an extractor never learns from it again, and its
    ``data`` lists the memories' IDs, so the next search can leave them out.
    Adding it to the conversation is the caller's job.
    """

    def __init__(
        self,
        *,
        note: str | None = None,
        prompt_name: str = "memory/present",
        prompt_version: str = "v1",
        kind_labels: Mapping[MemoryKind | str, str] | None = None,
        origin_labels: Mapping[MemoryOrigin | str, str] | None = None,
    ) -> None:
        """Open the text with ``note``, or else the hub prompt ``prompt_name`` at ``prompt_version``.

        ``kind_labels`` and ``origin_labels`` say how a kind or an origin
        reads in a memory's details; give only the ones to change. The
        defaults are "fact", "event" and "how to do things", and "said by
        the user", "from the assistant", "from a tool", "from a document"
        and "from the app".

        Raises ``ValueError`` for a blank ``note`` or label, or a label for
        an unknown kind or origin.
        """
        if note is not None and not Checks.non_empty_string(note, "note").strip():
            raise ValueError("note must not be blank")
        self.note = (
            hub.get(prompt_name, prompt_version) if note is None else note.strip()
        )
        self.kind_labels = self._labels(_KINDS, MemoryKind, kind_labels, "kind_labels")
        self.origin_labels = self._labels(
            _ORIGINS, MemoryOrigin, origin_labels, "origin_labels"
        )

    @staticmethod
    def _labels(
        defaults: Mapping[StrEnum, str],
        members: type[StrEnum],
        labels: Mapping[StrEnum | str, str] | None,
        name: str,
    ) -> dict[StrEnum, str]:
        """``defaults``, with ``labels`` in place of those it gives; raises ``ValueError`` for an unknown key or a blank label."""
        merged = dict(defaults)
        for key, label in (labels or {}).items():
            member = members(key)
            label = " ".join(
                Checks.non_empty_string(label, f"{name}[{member.value!r}]").split()
            )
            if not label:
                raise ValueError(f"{name}[{member.value!r}] must not be blank")
            merged[member] = label
        return merged

    def text(
        self,
        items: list[MemoryItem],
        *,
        today: date | None = None,
        profile: BaseModel | None = None,
    ) -> str:
        """The memories as text, their ages counted to ``today`` (today by default); empty for nothing to show.

        A ``profile`` (see ``Profiler``) comes first, one line per filled field.
        """
        profile_lines = self._profile(profile)
        if not items and not profile_lines:
            return ""
        today = today or date.today()
        lines = [self.note, ""]
        if profile_lines:
            lines += ["Profile:", *profile_lines, ""]
        lines += [self._line(item, today) for item in items]
        return "\n".join(lines).rstrip("\n")

    def entry(
        self,
        items: list[MemoryItem],
        *,
        today: date | None = None,
        profile: BaseModel | None = None,
    ) -> Entry | None:
        """The memories, and a ``profile``, as a short-term ``Context`` entry; ``None`` for nothing to show."""
        text = self.text(items, today=today, profile=profile)
        if not text:
            return None
        return Entry.of(
            Context(
                text=text,
                data={"memory_ids": [item.id_ for item in items]},
                source=RECALLED,
            )
        )

    @staticmethod
    def _profile(profile: BaseModel | None) -> list[str]:
        """One line per filled field of ``profile``: ``home_city`` becomes ``- Home city: Munich``."""
        if profile is None:
            return []
        lines = []
        for name, value in profile.model_dump(mode="json").items():
            if value is None or value == "" or value == [] or value == {}:
                continue
            if isinstance(value, list):
                value = ", ".join(
                    v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                    for v in value
                )
            elif not isinstance(value, str):
                value = json.dumps(value, ensure_ascii=False)
            lines.append(
                f"- {name.replace('_', ' ').capitalize()}: {' '.join(value.split())}"
            )
        return lines

    def _line(self, item: MemoryItem, today: date) -> str:
        """One memory: its content on one line, then what it is, where from, when, and until when."""
        remembered = item.source_date
        details = [
            self.kind_labels[item.kind],
            self.origin_labels[item.origin],
            f"remembered {remembered.isoformat()}, {self._age(remembered, today)}",
        ]
        if item.expires_on is not None:
            details.append(f"until {item.expires_on.isoformat()}")
        if item.expires_when is not None:
            details.append(f"ends when {self._clause(item.expires_when)}")
        return f"- {' '.join(item.content.split())}\n  ({' · '.join(details)})"

    @staticmethod
    def _clause(sentence: str) -> str:
        """A sentence as a clause on one line: "The renovation is done." becomes "the renovation is done"; "API" stays."""
        text = " ".join(sentence.split()).rstrip(".")
        if len(text) > 1 and text[0].isupper() and not text[1].isupper():
            text = text[0].lower() + text[1:]
        return text

    @staticmethod
    def _age(day: date, today: date) -> str:
        """How long ago ``day`` was, in words: "today", "3 days ago", "2 months ago"."""
        days = (today - day).days
        if days <= 0:
            return "today"
        if days == 1:
            return "yesterday"
        for size, unit in ((365, "year"), (30, "month"), (7, "week"), (1, "day")):
            if days >= size:
                count = days // size
                return f"{count} {unit}{'s' if count > 1 else ''} ago"
        return "today"
