"""Consolidator: a periodic tidy-up of the stored memories; it merges, ends and concludes, and never deletes."""

from collections.abc import Iterator
from datetime import date
from .plan import Plan, write_plan, write_plan_async
from ..schemas import (
    Consolidation,
    EndReason,
    Memory,
    MemoryItem,
    MemoryKind,
    MemoryOrigin,
)
from ..search import CandidateSearch
from ....models.bases import BaseLLM
from ....prompts.hub import hub
from ....utility import Checks, Extraction


class Consolidator:
    """Tidies up one owner's stored memories, group by group: what the reconciler can't see at write time.

    A run picks a current memory, finds its related ones with ``search``, and
    asks the LLM, once per group, what should change:

    - **merges:** memories that say the same thing become one; the sources
      end as replaced by it. Events are never merged.
    - **endings:** a memory a more recent one contradicts ends as replaced.
    - **conclusions:** a fact that several of the user's events support; the
      events stay.

    Every current memory leads a group of its own, unless it was merged or
    ended in this run: first those no group has read yet, then those that only
    filled another's group, as their own related ones may differ. A group
    already judged within a larger one is not asked again. The run stops after
    ``max_groups`` LLM calls. A memory is merged or ended at most once per
    run::

        plan = consolidator.plan("user-42")   # decide only
        consolidator.apply(plan)              # write
        consolidator.consolidate("user-42")   # both

    **It never deletes and never edits in place**, and a changed memory gets
    no more weight than its sources. The code enforces, whatever the answer:

    - Only memories of the same origin merge, and the result keeps it.
    - Events (episodic) never merge: each is its own evidence of what happened.
    - A conclusion needs two or more of the user's own events, and is kept
      as a fact (semantic) that records them (``concluded_from``). An event
      supports one fact, ever: not the same fact again on a later run, nor
      one that was since ended, such as a fact found wrong. A merged fact
      keeps its sources' events.
    - A way of doing things comes only from the user, as with the extractor.
    - A memory is ended only by one that weighs as much (the user's and the
      app's words weigh more than the assistant's, a tool's or a document's),
      and never when it is pinned. A merge with a pinned memory is pinned.
    - A decision that breaks these, or reuses a memory, is left out. Numbers
      outside the group raise, before anything is written.
    """

    def __init__(
        self,
        llm: BaseLLM,
        search: CandidateSearch,
        *,
        group_size: int = 10,
        max_groups: int = 50,
        instructions: str | None = None,
        prompt_name: str = "memory/consolidate",
        prompt_version: str = "v1",
    ) -> None:
        """Judge with ``llm``, grouping with ``search``, whose storage is read and written.

        ``group_size`` is the most memories one call reads, ``max_groups`` the
        most calls one run makes. Raises ``TypeError`` when ``search`` is not
        a ``CandidateSearch``, ``ValueError`` for a size that is not a
        positive integer, or a ``group_size`` below 2.
        """
        if not isinstance(search, CandidateSearch):
            raise TypeError(
                f"search must be a CandidateSearch, got {type(search).__name__}"
            )
        if Checks.positive_int(group_size, "group_size") < 2:
            raise ValueError("group_size must be at least 2")
        self.llm = llm
        self.search = search
        self.storage = search.storage
        self.group_size = group_size
        self.max_groups = Checks.positive_int(max_groups, "max_groups")
        self.instructions = (
            hub.get(prompt_name, prompt_version)
            if instructions is None
            else Checks.non_empty_string(instructions, "instructions")
        )

    # ------------------------------------------------------------------ public

    def plan(self, owner_id: str, *, today: date | None = None) -> Plan:
        """Decide what changes in ``owner_id``'s memories; nothing is written."""
        today = today or date.today()
        plan, calls = Plan(), 0
        concluded = self._supporting(self.storage.items(owner_id))
        read: set[str] = set()  # memories some group has read
        led: set[str] = set()  # memories that had a group of their own
        judged: list[set[str]] = []  # the groups the LLM was asked about
        for seed in self._seeds(self.storage.items(owner_id, current=True), read, led):
            if calls == self.max_groups:
                break
            led.add(seed.id_)
            changed = {item.id_ for item in plan.end}
            if seed.id_ in changed:
                continue
            related = self.search.find(
                owner_id, seed.content, exclude=changed | {seed.id_}
            )
            group = self._group(seed, related)
            if not self._is_new(group, judged):
                continue
            read.update(item.id_ for item in group)
            answer = Extraction.extract(
                self.llm, self.instructions, self._text(group), Consolidation
            )
            calls += 1
            self._add(plan, group, answer, owner_id, today, concluded)
        return plan

    async def plan_async(self, owner_id: str, *, today: date | None = None) -> Plan:
        """``plan``, for async code; the groups are judged one after another."""
        today = today or date.today()
        plan, calls = Plan(), 0
        concluded = self._supporting(await self.storage.items_async(owner_id))
        read: set[str] = set()
        led: set[str] = set()
        judged: list[set[str]] = []
        for seed in self._seeds(
            await self.storage.items_async(owner_id, current=True), read, led
        ):
            if calls == self.max_groups:
                break
            led.add(seed.id_)
            changed = {item.id_ for item in plan.end}
            if seed.id_ in changed:
                continue
            related = await self.search.find_async(
                owner_id, seed.content, exclude=changed | {seed.id_}
            )
            group = self._group(seed, related)
            if not self._is_new(group, judged):
                continue
            read.update(item.id_ for item in group)
            answer = await Extraction.extract_async(
                self.llm, self.instructions, self._text(group), Consolidation
            )
            calls += 1
            self._add(plan, group, answer, owner_id, today, concluded)
        return plan

    def apply(self, plan: Plan) -> None:
        """Write ``plan``: the new memories first, then the ended ones."""
        write_plan(self.storage, plan)

    async def apply_async(self, plan: Plan) -> None:
        """``apply``, through the storage's async twins."""
        await write_plan_async(self.storage, plan)

    def consolidate(self, owner_id: str, *, today: date | None = None) -> Plan:
        """``plan``, then ``apply``; returns the plan that was written."""
        plan = self.plan(owner_id, today=today)
        self.apply(plan)
        return plan

    async def consolidate_async(
        self, owner_id: str, *, today: date | None = None
    ) -> Plan:
        """``consolidate``, for async code."""
        plan = await self.plan_async(owner_id, today=today)
        await self.apply_async(plan)
        return plan

    # ------------------------------------------------------------------ steps

    @staticmethod
    def _supporting(memories: list[MemoryItem]) -> set[str]:
        """The IDs of the events that already support a fact among ``memories``, ended facts too."""
        return {event for memory in memories for event in memory.concluded_from}

    @staticmethod
    def _seeds(
        memories: list[MemoryItem], read: set[str], led: set[str]
    ) -> Iterator[MemoryItem]:
        """The memories to lead a group, in turn: those not yet read, then those that never led one.

        ``read`` and ``led`` are read as the run goes, so they may grow meanwhile.
        """
        yield from (memory for memory in memories if memory.id_ not in read)
        yield from (memory for memory in memories if memory.id_ not in led)

    def _group(self, seed: MemoryItem, related: list[MemoryItem]) -> list[MemoryItem]:
        """The seed and its related current memories, up to ``group_size``.

        Pinned ones go last: a search returns them whatever the seed, so they
        would otherwise crowd the related ones out.
        """
        others = sorted(
            (item for item in related if item.is_current), key=lambda item: item.pinned
        )
        group = list({item.id_: item for item in [seed, *others]}.values())
        return group[: self.group_size]

    @staticmethod
    def _is_new(group: list[MemoryItem], judged: list[set[str]]) -> bool:
        """Whether ``group`` is worth a call: two or more memories not all judged together already; notes it if so."""
        ids = {item.id_ for item in group}
        if len(ids) < 2 or any(ids <= other for other in judged):
            return False
        judged.append(ids)
        return True

    @staticmethod
    def _text(group: list[MemoryItem]) -> str:
        """The numbered group, one memory per line, as the LLM reads it."""
        lines = []
        for n, item in enumerate(group, start=1):
            details = [
                item.kind.value,
                f"from {item.origin.value}",
                f"remembered {item.source_date.isoformat()}",
            ]
            if item.expires_on is not None:
                details.append(f"until {item.expires_on.isoformat()}")
            if item.expires_when is not None:
                details.append(f"ends when: {' '.join(item.expires_when.split())}")
            lines.append(
                f"{n}. [{' · '.join(details)}] {' '.join(item.content.split())}"
            )
        return "Memories:\n" + "\n".join(lines)

    def _add(
        self,
        plan: Plan,
        group: list[MemoryItem],
        answer: Consolidation,
        owner_id: str,
        today: date,
        concluded: set[str],
    ) -> None:
        """Check the answer for one group, and add what the rules allow to ``plan``.

        ``concluded`` holds the IDs of events that already support a fact,
        from earlier runs and groups; those a new conclusion uses are added.
        """
        self._check_numbers(answer, len(group))
        used: set[int] = set()  # memories already merged or ended in this group

        for merge in answer.merges:
            numbers = sorted(set(merge.sources))
            sources = [group[n - 1] for n in numbers]
            origins = {item.origin for item in sources}
            if len(numbers) < 2 or used & set(numbers) or len(origins) != 1:
                continue
            if any(item.kind is MemoryKind.EPISODIC for item in sources):
                continue
            (origin,) = origins
            merged = self._new(
                merge.memory,
                owner_id,
                origin,
                any(i.pinned for i in sources),
                concluded_from=list(
                    dict.fromkeys(e for i in sources for e in i.concluded_from)
                ),
                source_date=max(i.source_date for i in sources),
            )
            if merged is None:
                continue
            used.update(numbers)
            plan.add.append(merged)
            plan.end.extend(
                item.ended(EndReason.REPLACED, on=today, replaced_by=merged.id_)
                for item in sources
            )

        for ending in answer.endings:
            old, new = group[ending.ended - 1], group[ending.by - 1]
            if (
                ending.ended == ending.by
                or ending.ended in used
                or old.pinned
                or not new.may_replace(old)
            ):
                continue
            used.add(ending.ended)
            plan.end.append(
                old.ended(EndReason.REPLACED, on=today, replaced_by=new.id_)
            )

        supporting: set[str] = set()
        for conclusion in answer.conclusions:
            events = [group[n - 1] for n in sorted(set(conclusion.sources))]
            if any(
                e.kind is not MemoryKind.EPISODIC or e.origin is not MemoryOrigin.USER
                for e in events
            ):
                continue
            fresh = [e.id_ for e in events if e.id_ not in concluded]
            if len(fresh) < 2:
                continue
            fact = conclusion.memory.model_copy(update={"kind": MemoryKind.SEMANTIC})
            plan.add.append(
                self._new(
                    fact,
                    owner_id,
                    MemoryOrigin.USER,
                    False,
                    concluded_from=fresh,
                    source_date=max(e.source_date for e in events),
                )
            )
            supporting.update(fresh)
        concluded.update(supporting)

    @staticmethod
    def _new(
        memory: Memory,
        owner_id: str,
        origin: MemoryOrigin,
        pinned: bool,
        *,
        concluded_from: list[str],
        source_date: date,
    ) -> MemoryItem | None:
        """The memory as a new item of ``origin``, by the consolidator; ``None`` for a way of doing things not from the user.

        ``source_date`` is the newest of its sources': it is as recent as they are.
        """
        if memory.kind is MemoryKind.PROCEDURAL and origin is not MemoryOrigin.USER:
            return None
        return MemoryItem(
            **{**memory.model_dump(include=set(Memory.model_fields)), "origin": origin},
            owner_id=owner_id,
            author="consolidator",
            pinned=pinned,
            concluded_from=concluded_from,
            source_date=source_date,
        )

    @staticmethod
    def _check_numbers(answer: Consolidation, size: int) -> None:
        """Raise ``ValueError`` for a number outside the group."""
        named = [n for m in answer.merges for n in m.sources]
        named += [n for e in answer.endings for n in (e.ended, e.by)]
        named += [n for c in answer.conclusions for n in c.sources]
        unknown = sorted({n for n in named if not 1 <= n <= size})
        if unknown:
            raise ValueError(
                f"the answer names memories {unknown} of a group of {size}"
            )
