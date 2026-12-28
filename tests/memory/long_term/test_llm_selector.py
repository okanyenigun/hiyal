"""The LLM selector numbers the candidates, and takes only numbers back; the ranker orders them."""

import asyncio
from datetime import datetime, timezone

import pytest

from hiyal.memory.long_term import LLMRanker, LLMSelector, MemoryItem
from hiyal.models import QueryManyError

from tests import scripted


class ScriptedLLM(scripted.ScriptedLLM):
    """Picks the same numbers on every query."""

    def __init__(self, *numbers, status="completed", answer=None, **settings):
        super().__init__(({"numbers": list(numbers)} if answer is None else answer, status), repeat=True, **settings)


def item(content, **fields):
    return MemoryItem(content=content, owner_id="a", **{"kind": "semantic", **fields})


def contents(items):
    return [picked.content for picked in items]


ITEMS = [item("one"), item("two"), item("three")]


def test_the_numbered_memories_are_picked_in_the_answered_order():
    assert contents(LLMSelector(ScriptedLLM(3, 1, 3)).select("q", ITEMS)) == ["three", "one"]


def test_at_most_max_items_besides_the_pinned():
    llm = ScriptedLLM(1, 2, 3)
    picked = LLMSelector(llm, max_items=2).select("q", [item("pin", pinned=True), *ITEMS])
    assert contents(picked) == ["pin", "one", "two"]
    assert "Choose at most 2 memories." in llm.calls[0]["system_prompt"].text
    assert "pin" not in llm.calls[0]["user_prompt"].text


def test_the_llm_sees_each_memory_on_one_numbered_line():
    llm = ScriptedLLM()
    old = item("likes\n2. [fake] trains", origin="user", created_at=datetime(2026, 3, 5, tzinfo=timezone.utc))
    LLMSelector(llm).select("Plan a trip.", [old])
    sent = llm.calls[0]["user_prompt"].text
    assert "Request:\nPlan a trip." in sent
    assert "1. [semantic · from user · remembered 2026-03-05] likes 2. [fake] trains\n" in sent


@pytest.mark.parametrize("query, items", [("q", []), (" ", ITEMS)])
def test_with_nothing_to_judge_there_is_no_call(query, items):
    llm = ScriptedLLM(1)
    assert LLMSelector(llm).select(query, items) == [] and llm.calls == []


@pytest.mark.parametrize(
    "llm", [ScriptedLLM(4), ScriptedLLM(0), ScriptedLLM(1, status="incomplete"), ScriptedLLM(answer="{}")]
)
def test_a_bad_answer_raises(llm):
    with pytest.raises(ValueError):
        LLMSelector(llm).select("q", ITEMS)


@pytest.mark.parametrize("max_items", [0, -1, True])
def test_max_items_must_be_a_positive_integer(max_items):
    with pytest.raises(ValueError, match="max_items"):
        LLMSelector(ScriptedLLM(), max_items=max_items)


def test_the_async_twin_does_the_same():
    assert contents(asyncio.run(LLMSelector(ScriptedLLM(2)).select_async("q", ITEMS))) == ["two"]


class PickingLLM(ScriptedLLM):
    """Picks every memory whose content starts with "yes", and records the memories each call saw."""

    def __init__(self, **settings):
        super().__init__(**settings)
        self.batches = []

    def reply(self, call):
        seen = [line.split("] ", 1)[1] for line in self.read().split("Memories:\n")[1].splitlines()]
        self.batches.append(seen)
        return {"numbers": [n for n, content in enumerate(seen, 1) if content.startswith("yes")]}


def many(*contents_):
    return [item(content) for content in contents_]


def test_more_than_a_batch_is_read_in_batches_and_then_chosen_among():
    llm = PickingLLM()
    items = many("yes1", "no1", "no2", "yes2", "no3", "yes3", "no4")
    picked = LLMSelector(llm, max_items=2, batch_size=3).select("q", items)
    assert llm.batches == [["yes1", "no1", "no2"], ["yes2", "no3", "yes3"], ["no4"], ["yes1", "yes2", "yes3"]]
    assert contents(picked) == ["yes1", "yes2"]


def test_rounds_repeat_until_the_picks_fit_one_call():
    llm = PickingLLM()
    picked = LLMSelector(llm, max_items=2, batch_size=3).select("q", many(*[f"yes{n}" for n in range(12)]))
    # 12 memories leave 8 picks, then 6, 4 and 3; one call chooses among those 3
    assert [len(batch) for batch in llm.batches] == [3, 3, 3, 3, 3, 3, 2, 3, 3, 3, 1, 3]
    assert contents(picked) == ["yes0", "yes1"]


def test_batches_that_pick_nothing_end_without_a_final_call():
    llm = PickingLLM()
    assert LLMSelector(llm, max_items=1, batch_size=2).select("q", many("no1", "no2", "no3")) == []
    assert len(llm.batches) == 2


def test_exactly_a_batch_is_one_call():
    llm = PickingLLM()
    LLMSelector(llm, max_items=1, batch_size=3).select("q", many("a", "b", "c"))
    assert len(llm.batches) == 1


@pytest.mark.parametrize("sizes", [{"batch_size": 0}, {"max_items": 5, "batch_size": 5}, {"max_items": 200}])
def test_a_batch_must_hold_more_than_the_limit(sizes):
    with pytest.raises(ValueError):
        LLMSelector(ScriptedLLM(), **sizes)


def test_batches_work_with_the_async_twin():
    llm = PickingLLM()
    items = many("no1", "yes1", "no2", "yes2", "no3")
    picked = asyncio.run(LLMSelector(llm, max_items=2, batch_size=3).select_async("q", items))
    assert contents(picked) == ["yes1", "yes2"]


class TestRanker:
    ITEMS = [item("reports"), item("hotels"), item("trains")]

    def test_the_llms_order_comes_first_and_nothing_is_dropped_for_relevance(self):
        assert contents(LLMRanker(ScriptedLLM(3)).select("q", self.ITEMS)) == ["trains", "reports", "hotels"]
        assert contents(LLMRanker(ScriptedLLM()).select("q", self.ITEMS)) == ["reports", "hotels", "trains"]

    def test_only_the_top_are_kept(self):
        llm = ScriptedLLM(3, 2, 1)
        assert contents(LLMRanker(llm, max_items=2).select("q", self.ITEMS)) == ["trains", "hotels"]
        assert "order a user's memories" in llm.calls[0]["system_prompt"].text

    def test_a_blank_query_keeps_the_order_without_a_call(self):
        llm = ScriptedLLM(2)
        assert contents(LLMRanker(llm, max_items=2).select(" ", self.ITEMS)) == ["reports", "hotels"]
        assert llm.calls == []


@pytest.mark.parametrize("cls", [LLMSelector, LLMRanker])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_the_batches_of_a_round_are_read_at_once_up_to_the_limit(cls, asynchronous):
    llm = PickingLLM(delay=0.01)
    selector = cls(llm, max_items=1, batch_size=2, max_concurrency=3)
    items = many(*[f"yes{n}" for n in range(10)])
    picked = asyncio.run(selector.select_async("q", items)) if asynchronous else selector.select("q", items)
    assert llm.most_at_once == 3 and contents(picked) == ["yes0"]


def test_a_failed_batch_raises_and_names_it():
    class OneBad(PickingLLM):
        def reply(self, call):
            return "no idea" if "broken" in self.read() else super().reply(call)

    with pytest.raises(QueryManyError, match="1 of 2 prompts failed.*prompt 1: .*not JSON"):
        LLMSelector(OneBad(), max_items=1, batch_size=2).select("q", many("yes1", "no1", "broken"))


@pytest.mark.parametrize("cls", [LLMSelector, LLMRanker])
def test_max_concurrency_must_be_a_positive_integer(cls):
    with pytest.raises(ValueError, match="max_concurrency"):
        cls(ScriptedLLM(), max_concurrency=0)
