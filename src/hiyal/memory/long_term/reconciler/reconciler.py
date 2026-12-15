"""Reconciler: how new memories fit with the stored ones; it adds, confirms and ends, and never deletes."""

import asyncio
from datetime import date
from .plan import Plan, write_plan, write_plan_async
from ..schemas import EndReason, Judgement, Judgements, MemoryItem
from ..search import CandidateSearch
from ....models.bases import BaseLLM
from ....prompts.hub import hub
from ....utility import Checks, Extraction

# When one stored memory is ended for two reasons, the strongest wins.
_STRENGTH = {EndReason.WRONG: 3, EndReason.REPLACED: 2, EndReason.OVER: 1}


class Reconciler:
    """Decides how new memories fit with the stored ones, and writes it.

    For each new item, its related stored items are found with ``search``
    (ended ones too, so a memory found wrong is not learned again). One LLM
    call reads all the new items and their related ones, numbered, and
    judges each new item: whether to keep it, and which stored items it
    confirms, replaces, corrects (were never true) or ends (their end
    condition happened). The answer uses numbers, so it cannot name a memory
    that was not shown. Code then checks it and turns it into a ``Plan``::

        plan = reconciler.plan(new_items)   # decide only
        reconciler.apply(plan)              # write
        reconciler.reconcile(new_items)     # both

    **A weaker source ends nothing stronger.** What the user or the app
    said is not replaced, corrected or ended by a memory from the assistant,
    a tool or a document, whatever the answer (see ``MemoryItem.may_end``).
    The new item is still stored if the answer keeps it, beside the one it
    could not end; its origin tells them apart.

    **Only a fact replaces a fact.** An event or a way of doing things does
    not take a fact's place (see ``MemoryItem.may_replace``).

    **It never deletes.** A stored item that is no longer true is ended:
    kept, with the day and the reason (see ``MemoryItem.ended``). A new item
    that replaces a pinned one is pinned too, as the app pinned what it
    replaces. A new item that only confirms stored ones is not added, even if
    the answer says to keep it; one that replaces any is always added. A new
    item the answer leaves out is kept, so nothing is lost.
    A failed or unreadable answer raises before anything is written.
    """

    def __init__(
        self,
        llm: BaseLLM,
        search: CandidateSearch,
        *,
        instructions: str | None = None,
        prompt_name: str = "memory/reconcile",
        prompt_version: str = "v1",
    ) -> None:
        """Judge with ``llm``, finding related items with ``search``, whose storage is written to.

        ``instructions`` replace the hub prompt ``prompt_name`` at
        ``prompt_version``. Raises ``TypeError`` when ``search`` is not a
        ``CandidateSearch``.
        """
        if not isinstance(search, CandidateSearch):
            raise TypeError(
                f"search must be a CandidateSearch, got {type(search).__name__}"
            )
        self.llm = llm
        self.search = search
        self.storage = search.storage
        self.instructions = (
            hub.get(prompt_name, prompt_version)
            if instructions is None
            else Checks.non_empty_string(instructions, "instructions")
        )

    # ------------------------------------------------------------------ public

    def plan(self, items: list[MemoryItem], *, today: date | None = None) -> Plan:
        """Decide how ``items``, new and of one owner, fit with the stored ones; nothing is written.

        Raises ``ValueError`` for items of several owners, or an answer that
        cannot be used.
        """
        owner_id = self._owner(items)
        if owner_id is None:
            return Plan()
        stored = self._related(owner_id, items)
        if not stored:
            return Plan(add=list(items))
        answer = Extraction.extract(
            self.llm, self.instructions, self._text(items, stored), Judgements
        )
        return self._plan(items, stored, answer, today or date.today())

    async def plan_async(
        self, items: list[MemoryItem], *, today: date | None = None
    ) -> Plan:
        """``plan``, for async code; the related items are found at the same time."""
        owner_id = self._owner(items)
        if owner_id is None:
            return Plan()
        stored = await self._related_async(owner_id, items)
        if not stored:
            return Plan(add=list(items))
        answer = await Extraction.extract_async(
            self.llm, self.instructions, self._text(items, stored), Judgements
        )
        return self._plan(items, stored, answer, today or date.today())

    def apply(self, plan: Plan) -> None:
        """Write ``plan`` to the storage: the new items first, then the ended and confirmed ones."""
        write_plan(self.storage, plan)

    async def apply_async(self, plan: Plan) -> None:
        """``apply``, through the storage's async twins."""
        await write_plan_async(self.storage, plan)

    def reconcile(self, items: list[MemoryItem], *, today: date | None = None) -> Plan:
        """``plan``, then ``apply``; returns the plan that was written."""
        plan = self.plan(items, today=today)
        self.apply(plan)
        return plan

    async def reconcile_async(
        self, items: list[MemoryItem], *, today: date | None = None
    ) -> Plan:
        """``reconcile``, for async code."""
        plan = await self.plan_async(items, today=today)
        await self.apply_async(plan)
        return plan

    # ------------------------------------------------------------------ steps

    @staticmethod
    def _owner(items: list[MemoryItem]) -> str | None:
        """The one owner of ``items``; ``None`` for no items. Raises ``ValueError`` for several."""
        owners = {item.owner_id for item in items}
        if len(owners) > 1:
            raise ValueError(f"a reconciliation is for one owner, got {sorted(owners)}")
        return owners.pop() if owners else None

    def _related(self, owner_id: str, items: list[MemoryItem]) -> list[MemoryItem]:
        """The stored items related to any of ``items``, ended ones too, each once."""
        found = [
            self.search.find(owner_id, item.content, current=None) for item in items
        ]
        return self._unique(found, items)

    async def _related_async(
        self, owner_id: str, items: list[MemoryItem]
    ) -> list[MemoryItem]:
        """``_related``, for async code: every search at the same time."""
        found = await asyncio.gather(
            *(self.search.find_async(owner_id, i.content, current=None) for i in items)
        )
        return self._unique(list(found), items)

    @staticmethod
    def _unique(
        found: list[list[MemoryItem]], items: list[MemoryItem]
    ) -> list[MemoryItem]:
        """The ``found`` items each once, in order, without the new ``items`` themselves."""
        new = {item.id_ for item in items}
        unique: dict[str, MemoryItem] = {}
        for item in (one for batch in found for one in batch):
            if item.id_ not in new:
                unique.setdefault(item.id_, item)
        return list(unique.values())

    @staticmethod
    def _text(items: list[MemoryItem], stored: list[MemoryItem]) -> str:
        """The numbered new and stored memories, one per line, as the LLM reads them."""

        def line(prefix: str, number: int, item: MemoryItem, when: bool) -> str:
            details = [item.kind.value, f"from {item.origin.value}"]
            if when:
                details.append(f"remembered {item.source_date.isoformat()}")
            if item.expires_on is not None:
                details.append(f"until {item.expires_on.isoformat()}")
            if item.expires_when is not None:
                details.append(f"ends when: {' '.join(item.expires_when.split())}")
            if item.end_reason is not None:
                details.append(f"ended: {item.end_reason.value}")
            return f"{prefix}{number}. [{' · '.join(details)}] {' '.join(item.content.split())}"

        return "\n".join(
            [
                "New memories:",
                *(line("N", n, item, False) for n, item in enumerate(items, start=1)),
                "",
                "Stored memories:",
                *(line("S", n, item, True) for n, item in enumerate(stored, start=1)),
            ]
        )

    def _plan(
        self,
        items: list[MemoryItem],
        stored: list[MemoryItem],
        answer: Judgements,
        today: date,
    ) -> Plan:
        """Check the answer and turn it into a plan; raises ``ValueError`` for a number not shown."""
        judged: dict[int, Judgement] = {}
        for judgement in answer.judgements:
            self._check_numbers(judgement, len(items), len(stored))
            judged.setdefault(judgement.new, judgement)
        endings: dict[int, tuple[EndReason, str | None]] = {}
        confirmed: set[int] = set()
        add, skip = [], []
        for number, item in enumerate(items, start=1):
            judgement = judged.get(number)
            if judgement is None:  # left out of the answer: keep it, so nothing is lost
                add.append(item)
                continue
            # Replacing means keeping; confirming, without replacing, means it adds nothing.
            keep = bool(judgement.replaces) or (
                judgement.keep and not judgement.confirms
            )
            if keep:
                replaced = [
                    stored[n - 1]
                    for n in judgement.replaces
                    if item.may_replace(stored[n - 1])
                ]
                if any(one.pinned and one.is_current for one in replaced):
                    item = MemoryItem.model_validate(
                        {**item.model_dump(), "pinned": True}
                    )
                add.append(item)
            else:
                skip.append(item)
            for reason, numbers in (
                (EndReason.WRONG, judgement.corrects),
                (EndReason.REPLACED, judgement.replaces),
                (EndReason.OVER, judgement.ends),
            ):
                for n in numbers:
                    allowed = (
                        item.may_replace
                        if reason is EndReason.REPLACED
                        else item.may_end
                    )
                    if not allowed(stored[n - 1]):
                        continue
                    successor = item.id_ if reason is EndReason.REPLACED else None
                    if n not in endings or _STRENGTH[reason] > _STRENGTH[endings[n][0]]:
                        endings[n] = (reason, successor)
            confirmed.update(judgement.confirms)
        end = [
            stored[n - 1].ended(reason, on=today, replaced_by=successor)
            for n, (reason, successor) in sorted(endings.items())
            if stored[n - 1].is_current
        ]
        confirm = [
            stored[n - 1].confirmed(today)
            for n in sorted(confirmed)
            if n not in endings and stored[n - 1].is_current
        ]
        return Plan(add=add, end=end, confirm=confirm, skip=skip)

    @staticmethod
    def _check_numbers(judgement: Judgement, new: int, stored: int) -> None:
        """Raise ``ValueError`` for a number outside the lists the LLM was shown."""
        if not 1 <= judgement.new <= new:
            raise ValueError(f"the answer judges new memory {judgement.new} of {new}")
        named = [
            *judgement.confirms,
            *judgement.replaces,
            *judgement.corrects,
            *judgement.ends,
        ]
        unknown = sorted({n for n in named if not 1 <= n <= stored})
        if unknown:
            raise ValueError(f"the answer names stored memories {unknown} of {stored}")
