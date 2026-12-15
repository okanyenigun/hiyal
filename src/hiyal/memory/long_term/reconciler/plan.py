"""Plan: the changes to long-term memory that were decided, and writing them."""

from dataclasses import dataclass, field
from ..schemas import MemoryItem
from ..storage import BaseStorage


@dataclass(frozen=True)
class Plan:
    """What a reconciliation decided, before or after it was written.

    - ``add``: new items to store.
    - ``end``: stored items, as their ended copies.
    - ``confirm``: stored items, as their confirmed copies.
    - ``skip``: new items not stored, because they add nothing.
    """

    add: list[MemoryItem] = field(default_factory=list)
    end: list[MemoryItem] = field(default_factory=list)
    confirm: list[MemoryItem] = field(default_factory=list)
    skip: list[MemoryItem] = field(default_factory=list)


def write_plan(storage: BaseStorage, plan: Plan) -> None:
    """Write ``plan`` to ``storage``: the new items first, then the ended and confirmed ones."""
    for item in plan.add:
        storage.add(item)
    for item in [*plan.end, *plan.confirm]:
        storage.update(item)


async def write_plan_async(storage: BaseStorage, plan: Plan) -> None:
    """``write_plan``, through the storage's async twins."""
    for item in plan.add:
        await storage.add_async(item)
    for item in [*plan.end, *plan.confirm]:
        await storage.update_async(item)
