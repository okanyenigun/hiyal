"""The schemas of long-term memory: a memory, the item it is kept as, and what an extractor, a selector, a reconciler and a consolidator answer.

``Memory`` is what is remembered, which is what an extractor's LLM decides.
Its class docstring and field descriptions, and ``ExtractedMemories``', are
sent to the LLM as part of the JSON schema, so changing them changes what is
extracted. The long ones live in the prompt hub (``memory/kinds``,
``memory/expiry``, ``memory/expiry_condition``, ``memory/origin``).
"""

from datetime import date, datetime, timezone
from enum import StrEnum
from typing import Annotated, Any, Literal, Self
from uuid import uuid4
from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)
from ....prompts.hub import hub


# The source of a short-term ``Context`` entry holding recalled memories: the
# presenter sets it, and an extractor skips such entries, so recalled memories
# are not learned again as if they were new.
RECALLED = "long_term_memory"


class MemoryKind(StrEnum):
    """What sort of thing a memory is."""

    SEMANTIC = "semantic"  # a fact: "The user prefers train travel."
    EPISODIC = "episodic"  # an event: "The first proposal was rejected."
    PROCEDURAL = "procedural"  # a way of doing: "Start reports with a summary."


class MemoryOrigin(StrEnum):
    """Where the information in a memory came from."""

    USER = "user"  # the user said it
    ASSISTANT = "assistant"  # the model produced it
    TOOL = "tool"  # a tool returned it
    DOCUMENT = "document"  # a file or document holds it
    APP = "app"  # the application's code wrote it; an LLM cannot answer this


# Whose word weighs more: a memory is ended only by one that weighs at least as much.
_WEIGHT = {
    MemoryOrigin.USER: 2,
    MemoryOrigin.APP: 2,
    MemoryOrigin.ASSISTANT: 1,
    MemoryOrigin.TOOL: 1,
    MemoryOrigin.DOCUMENT: 1,
}


class Memory(BaseModel):
    """One thing worth remembering, as a short statement that makes sense on its own."""

    # Memories are changed and written back, so a change is checked too.
    model_config = ConfigDict(validate_assignment=True)

    content: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] = (
        Field(
            description="The statement to remember, understandable on its own.",
            examples=["The user prefers train travel over short flights."],
        )
    )
    kind: MemoryKind = Field(description=hub.get("memory/kinds", "v1"))
    origin: Literal[
        MemoryOrigin.USER,
        MemoryOrigin.ASSISTANT,
        MemoryOrigin.TOOL,
        MemoryOrigin.DOCUMENT,
    ] = Field(description=hub.get("memory/origin", "v1"))
    expires_on: date | None = Field(
        default=None, description=hub.get("memory/expiry", "v1")
    )
    expires_when: str | None = Field(
        default=None, description=hub.get("memory/expiry_condition", "v1")
    )

    @field_validator("expires_on", "expires_when", mode="before")
    @classmethod
    def _blank_is_none(cls, value: Any) -> Any:
        """Read a blank text as no expiry: an LLM asked for every field may leave it empty."""
        return None if isinstance(value, str) and not value.strip() else value

    def is_expired(self, on: date | None = None) -> bool:
        """Whether the memory's last day is before ``on``; today by default.

        Only the date is checked. Whether ``expires_when`` has happened takes
        judging newer information, which a memory cannot do by itself.
        """
        return self.expires_on is not None and (on or date.today()) > self.expires_on


def _day(created: Any) -> date:
    """The day of ``created``, the item's creation time; today (UTC) when it is not a valid time."""
    if isinstance(created, datetime):
        return created.date()
    return datetime.now(timezone.utc).date()


class EndReason(StrEnum):
    """Why a memory stopped being current."""

    REPLACED = "replaced"  # a newer memory took its place: "moved to Munich"
    WRONG = "wrong"  # it was never true: "that was my colleague"
    OVER = "over"  # its end condition happened: "the renovation is finished"


class MemoryItem(Memory):
    """A ``Memory`` that is kept: it has an ID, an owner, an author and a time.

    The app or the code sets these; an LLM never does. A new field belongs
    here when the code decides it, and in ``Memory`` when the LLM does.

    An item is not a conversation, a summary or a document: it is the small
    piece kept from one of those, found, changed or removed on its own.

    **Ending, not deleting.** A memory that is no longer true is *ended*
    (``ended``): it stays stored, as history, with the day and the reason,
    and searches leave it out. A wrong memory kept this way is also not
    learned again. Use ``ended`` and ``confirmed`` to get the changed copy:
    the end fields go together, so they are not set one by one.
    """

    # Required of an LLM; an item your own code writes is from the app unless you say otherwise.
    origin: MemoryOrigin = Field(
        default=MemoryOrigin.APP, description="Where the information came from."
    )
    author: str = Field(
        default="app",
        min_length=1,
        description="Which part of the system wrote the memory.",
        examples=["app", "extractor", "research-agent"],
    )
    pinned: bool = Field(
        default=False,
        description=(
            "Whether the memory is always recalled, whatever the request. Only "
            "the app sets it: a pinned memory reaches every prompt."
        ),
    )
    id_: str = Field(
        default_factory=lambda: str(uuid4()),
        min_length=1,
        description="Item ID, generated automatically. Never empty.",
    )
    owner_id: str = Field(
        min_length=1,
        description="Whose memory it is, such as a user ID.",
        examples=["user-42"],
    )
    created_at: AwareDatetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="When it was remembered, with a time zone; now (UTC) by default.",
    )
    source_date: date = Field(
        default_factory=lambda data: _day(data.get("created_at")),
        description=(
            "The day its source is from, such as the day of the conversation it "
            "was learned in; the day of created_at by default. Its age is "
            "counted from this day."
        ),
    )
    session_id: str | None = Field(
        default=None,
        min_length=1,
        description="The short-term session it was learned in; None when not known.",
    )
    source_ids: list[str] = Field(
        default_factory=list,
        description=(
            "What it was read from: short-term entry IDs, a response's ID, or a "
            "text's hash (see BaseExtractor.sources). Empty for a memory written "
            "directly, merged or concluded."
        ),
    )
    confirmed_on: date | None = Field(
        default=None,
        description="The last day it was learned again; None when it never was.",
    )
    ended_on: date | None = Field(
        default=None, description="The day it stopped being current; None while it is."
    )
    end_reason: EndReason | None = Field(
        default=None, description="Why it stopped being current; set with ended_on."
    )
    replaced_by: str | None = Field(
        default=None,
        min_length=1,
        description="The ID of the memory that replaced it, when the reason is replaced.",
    )
    concluded_from: list[str] = Field(
        default_factory=list,
        description="The IDs of the events this fact was concluded from; empty for any other memory.",
    )

    @model_validator(mode="after")
    def _end_fields_fit(self) -> Self:
        """``ended_on`` and ``end_reason`` go together; ``replaced_by`` only with ``replaced``."""
        if (self.ended_on is None) != (self.end_reason is None):
            raise ValueError(
                "ended_on and end_reason go together: give both or neither"
            )
        if self.replaced_by is not None and self.end_reason is not EndReason.REPLACED:
            raise ValueError(
                "replaced_by is only for a memory whose end_reason is replaced"
            )
        return self

    @property
    def is_current(self) -> bool:
        """Whether the memory is still current: not ended."""
        return self.ended_on is None

    def may_end(self, other: "MemoryItem") -> bool:
        """Whether this memory's source weighs enough to end ``other``.

        What the user or the app said is not ended by the assistant, a tool
        or a document; otherwise any source may end another's memory. The
        reconciler and the consolidator enforce it, whatever their LLM
        answers.
        """
        return _WEIGHT[self.origin] >= _WEIGHT[other.origin]

    def may_replace(self, other: "MemoryItem") -> bool:
        """Whether this memory may take ``other``'s place: ``may_end``, and only a fact replaces a fact.

        An event says that something happened, not what is true now, so it
        does not replace a fact: "moved to Berlin" leaves no fact saying
        where the user lives. It can still end one whose end condition it
        is, or show that one was wrong.
        """
        if other.kind is MemoryKind.SEMANTIC and self.kind is not MemoryKind.SEMANTIC:
            return False
        return self.may_end(other)

    def ended(
        self,
        reason: EndReason | str,
        *,
        on: date | None = None,
        replaced_by: str | None = None,
    ) -> "MemoryItem":
        """A copy ended on ``on`` (today by default) for ``reason``; ``replaced_by`` names its successor."""
        return MemoryItem.model_validate(
            {
                **self.model_dump(),
                "ended_on": on or date.today(),
                "end_reason": EndReason(reason),
                "replaced_by": replaced_by,
            }
        )

    def confirmed(self, on: date | None = None) -> "MemoryItem":
        """A copy confirmed again on ``on``, today by default."""
        return MemoryItem.model_validate(
            {**self.model_dump(), "confirmed_on": on or date.today()}
        )


class ExtractedMemories(BaseModel):
    """Everything worth remembering in one content; an empty list when there is nothing."""

    memories: list[Memory] = Field(
        description="The memories found; an empty list when there is nothing to remember."
    )


class PickedMemories(BaseModel):
    """The memories that help with a request."""

    numbers: list[int] = Field(
        description="The numbers of the chosen memories, the most useful first; an empty list when none helps."
    )


class Judgement(BaseModel):
    """How one new memory relates to the stored ones. Numbers are those of the lists the LLM was given."""

    new: int = Field(description="The number of the new memory: 1 for N1.")
    keep: bool = Field(description="Whether to store the new memory.")
    confirms: list[int] = Field(
        description="Stored memories (1 for S1) that say the same thing."
    )
    replaces: list[int] = Field(
        description="Stored memories no longer true because of it."
    )
    corrects: list[int] = Field(description="Stored memories it shows were never true.")
    ends: list[int] = Field(
        description="Stored memories whose end condition it says has happened."
    )


class Judgements(BaseModel):
    """One judgement for each new memory."""

    judgements: list[Judgement] = Field(
        description="One judgement for each new memory."
    )


class Merge(BaseModel):
    """Two or more memories of a group that become one."""

    sources: list[int] = Field(
        description="The numbers of the memories merged, two or more."
    )
    memory: Memory = Field(
        description="The merged memory, keeping every detail of its sources."
    )


class Ending(BaseModel):
    """A memory of a group that a more recent one contradicts."""

    ended: int = Field(description="The number of the memory that is no longer true.")
    by: int = Field(
        description="The number of the more recent memory that contradicts it."
    )


class Conclusion(BaseModel):
    """A fact that several events of a group clearly support; the events stay."""

    sources: list[int] = Field(description="The numbers of the events, two or more.")
    memory: Memory = Field(description="The fact they support.")


class Consolidation(BaseModel):
    """What changes in one group of memories; empty lists when nothing should."""

    merges: list[Merge] = Field(description="Memories that become one.")
    endings: list[Ending] = Field(description="Memories no longer true.")
    conclusions: list[Conclusion] = Field(
        description="New facts drawn from repeated events."
    )
