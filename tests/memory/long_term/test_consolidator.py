"""The consolidator tidies up stored memories group by group: it merges, ends and concludes, and never deletes."""

import asyncio
import json
from datetime import date, datetime, timezone

import pytest

from hiyal.memory.long_term import (
    CandidateSearch,
    Consolidator,
    EndReason,
    InMemoryStorage,
    LongTermMemoryManager,
    MemoryItem,
    WordSearch,
)
from hiyal.models.schemas import LLMResponse

TODAY = date(2026, 12, 11)


def memory(content, kind="semantic", origin="user"):
    return {"content": content, "kind": kind, "origin": origin}


def answer(merges=(), endings=(), conclusions=()):
    return {"merges": list(merges), "endings": list(endings), "conclusions": list(conclusions)}


class ScriptedLLM:
    """Gives the next answer to each query (the last one again when they run out) and records the calls."""

    def __init__(self, *answers):
        self.answers = [json.dumps(one) for one in answers] or [json.dumps(answer())]
        self.calls = []

    def query(self, **parameters):
        self.calls.append(parameters)
        text = self.answers[min(len(self.calls), len(self.answers)) - 1]
        return LLMResponse(text=text, messages=[], provider="openai", id_="r", model="m",
                           created_at=datetime(2026, 1, 1, tzinfo=timezone.utc), status="completed")

    async def query_async(self, **parameters):
        return self.query(**parameters)

    def read(self, call=0):
        return self.calls[call]["user_prompt"].text.split("\n\nJSON schema:")[0].removeprefix("Text:\n")


def item(content, month=1, **fields):
    created = datetime(2026, month, 1, tzinfo=timezone.utc)
    return MemoryItem(content=content, owner_id="u", created_at=created, **{"kind": "semantic", "origin": "user", **fields})


@pytest.fixture
def storage():
    return InMemoryStorage()


def consolidator(storage, llm, **settings):
    return Consolidator(llm, CandidateSearch(storage, [WordSearch()]), **settings)


def stored(storage, *items):
    for one in items:
        storage.add(one)
    return items


def current(storage):
    return sorted(one.content for one in storage.items("u", current=True))


def test_duplicates_merge_and_their_sources_end_as_replaced(storage):
    first, second = stored(storage, item("likes trains"), item("likes trains a lot", 2))
    llm = ScriptedLLM(answer(merges=[{"sources": [1, 2], "memory": memory("likes trains a lot")}]))
    plan = consolidator(storage, llm).consolidate("u", today=TODAY)
    (merged,) = plan.add
    assert (merged.author, merged.origin.value, merged.owner_id) == ("consolidator", "user", "u")
    assert {one.id_ for one in plan.end} == {first.id_, second.id_}
    assert all(one.replaced_by == merged.id_ and one.ended_on == TODAY for one in plan.end)
    assert current(storage) == ["likes trains a lot"] and len(storage.items("u")) == 3


def test_the_llm_reads_the_group_numbered(storage):
    stored(storage, item("likes trains"), item("likes trains\na lot", 2, origin="document"))
    llm = ScriptedLLM()
    consolidator(storage, llm).plan("u", today=TODAY)
    assert llm.read() == ("Memories:\n1. [semantic · from user · remembered 2026-01-01] likes trains\n"
                          "2. [semantic · from document · remembered 2026-02-01] likes trains a lot")


def test_the_llm_sees_when_a_memory_ends(storage):
    stored(storage, item("stays with parents", expires_on=date(2030, 1, 1), expires_when="The renovation is finished."),
           item("stays with parents still", 2))
    llm = ScriptedLLM()
    consolidator(storage, llm).plan("u", today=TODAY)
    assert "· until 2030-01-01 · ends when: The renovation is finished.]" in llm.read()


def test_memories_of_different_origins_do_not_merge(storage):
    stored(storage, item("likes trains"), item("likes trains a lot", origin="document"))
    llm = ScriptedLLM(answer(merges=[{"sources": [1, 2], "memory": memory("likes trains")}]))
    assert consolidator(storage, llm).plan("u", today=TODAY).add == []


def test_a_merge_with_a_pinned_memory_is_pinned(storage):
    stored(storage, item("allergic to nuts", pinned=True), item("allergic to nuts and peanuts"))
    llm = ScriptedLLM(answer(merges=[{"sources": [1, 2], "memory": memory("allergic to nuts, peanuts too")}]))
    assert consolidator(storage, llm).plan("u", today=TODAY).add[0].pinned


def test_a_contradicted_memory_ends_but_not_a_pinned_one_or_by_a_weaker_origin(storage):
    old, new = stored(storage, item("works remotely", 3), item("works in the office remotely no more", 10))
    llm = ScriptedLLM(answer(endings=[{"ended": 1, "by": 2}]))
    (ended,) = consolidator(storage, llm).plan("u", today=TODAY).end
    assert (ended.id_, ended.end_reason, ended.replaced_by) == (old.id_, EndReason.REPLACED, new.id_)

    pinned = InMemoryStorage()
    stored(pinned, item("works remotely", pinned=True), item("works in the office"))
    assert consolidator(pinned, ScriptedLLM(answer(endings=[{"ended": 1, "by": 2}]))).plan("u").end == []

    weaker = InMemoryStorage()
    stored(weaker, item("works remotely"), item("works in the office", origin="document"))
    assert consolidator(weaker, ScriptedLLM(answer(endings=[{"ended": 1, "by": 2}]))).plan("u").end == []


def test_a_conclusion_needs_two_of_the_users_events_and_keeps_them(storage):
    stored(storage, item("draft rejected for charts", kind="episodic"), item("second draft rejected for charts", kind="episodic"))
    concluded = {"sources": [1, 2], "memory": memory("prefers text over charts")}
    plan = consolidator(storage, ScriptedLLM(answer(conclusions=[concluded]))).consolidate("u", today=TODAY)
    assert [one.content for one in plan.add] == ["prefers text over charts"] and plan.end == []
    assert len(storage.items("u", current=True)) == 3

    for events in ([item("draft rejected for charts", kind="episodic", origin="document"),
                    item("second draft rejected for charts", kind="episodic", origin="document")],
                   [item("draft rejected for charts", kind="episodic"), item("charts are fine")]):
        other = InMemoryStorage()
        stored(other, *events)
        assert consolidator(other, ScriptedLLM(answer(conclusions=[concluded]))).plan("u").add == []


def test_a_how_to_comes_only_from_the_user(storage):
    stored(storage, item("send invoices to Eve", origin="tool"), item("send invoices to Eve monthly", origin="tool"))
    merged = {"sources": [1, 2], "memory": memory("send invoices to Eve monthly", kind="procedural")}
    assert consolidator(storage, ScriptedLLM(answer(merges=[merged]))).plan("u").add == []


def test_a_memory_is_used_by_one_decision_only(storage):
    stored(storage, item("lives in Berlin"), item("lives in Berlin city"), item("lives in Munich", 10))
    llm = ScriptedLLM(answer(merges=[{"sources": [1, 2], "memory": memory("lives in Berlin")}],
                             endings=[{"ended": 1, "by": 3}]))
    plan = consolidator(storage, llm).plan("u", today=TODAY)
    assert len(plan.end) == 2 and all(one.replaced_by == plan.add[0].id_ for one in plan.end)


def test_a_number_outside_the_group_raises_and_nothing_is_written(storage):
    stored(storage, item("likes trains"), item("likes trains a lot"))
    llm = ScriptedLLM(answer(endings=[{"ended": 1, "by": 3}]))
    with pytest.raises(ValueError, match="names memories"):
        consolidator(storage, llm).consolidate("u")
    assert len(storage.items("u", current=True)) == 2


def test_each_memory_is_in_one_group_and_alone_ones_cost_no_call(storage):
    stored(storage, item("likes trains"), item("likes trains a lot"), item("vegetarian"), item("cat named Pixel"))
    llm = ScriptedLLM()
    consolidator(storage, llm).plan("u")
    assert len(llm.calls) == 1


def chain(storage, **fields):
    """Three memories where the middle one is related to both, and the outer two are not to each other."""
    return stored(storage, item("alpha beta", **fields), item("beta gamma", 2, **fields), item("gamma delta", 3, **fields))


def test_a_memory_that_only_filled_a_group_leads_its_own(storage):
    chain(storage)
    llm = ScriptedLLM()
    consolidator(storage, llm).plan("u")
    # alpha's group, then gamma's (not read yet), then beta's own, which holds what neither did
    assert len(llm.calls) == 3
    assert all(content in llm.read(2) for content in ("alpha beta", "beta gamma", "gamma delta"))


def test_a_memory_merged_or_ended_leads_no_group_and_joins_none(storage):
    chain(storage)
    llm = ScriptedLLM(answer(merges=[{"sources": [1, 2], "memory": memory("alpha beta gamma")}]), answer())
    consolidator(storage, llm).plan("u")
    assert len(llm.calls) == 1  # alpha and beta are gone, so gamma has nothing to be compared with


def test_pinned_memories_do_not_crowd_the_related_ones_out_of_a_group(storage):
    stored(storage, item("likes trains"), item("nuts", pinned=True), item("pollen", pinned=True), item("likes trains a lot"))
    llm = ScriptedLLM()
    consolidator(storage, llm, group_size=3).plan("u")
    assert "likes trains a lot" in llm.read(0)


def test_an_event_supports_one_conclusion_a_run_and_it_is_a_fact(storage):
    chain(storage, kind="episodic")
    llm = ScriptedLLM(answer(conclusions=[{"sources": [1, 2], "memory": memory("a pattern", kind="episodic")}]))
    plan = consolidator(storage, llm).plan("u", today=TODAY)
    assert len(llm.calls) == 3
    assert [(one.content, one.kind.value) for one in plan.add] == [("a pattern", "semantic")]


def events(storage, *contents):
    return stored(storage, *(item(content, month, kind="episodic") for month, content in enumerate(contents, start=1)))


def conclude(content, *sources):
    return ScriptedLLM(answer(conclusions=[{"sources": list(sources), "memory": memory(content)}]))


class ConcludesFromEveryEvent(ScriptedLLM):
    """Concludes ``content`` from all the events of whatever group it is shown."""

    def __init__(self, content):
        super().__init__()
        self.content = content

    def query(self, **parameters):
        self.calls.append(parameters)
        lines = self.read(len(self.calls) - 1).splitlines()[1:]
        sources = [number for number, line in enumerate(lines, start=1) if "[episodic" in line]
        self.answers = [json.dumps(answer(conclusions=[{"sources": sources, "memory": memory(self.content)}]))]
        self.calls.pop()
        return super().query(**parameters)


def test_events_are_never_merged(storage):
    events(storage, "draft rejected for charts", "draft rejected for charts again")
    llm = ScriptedLLM(answer(merges=[{"sources": [1, 2], "memory": memory("drafts rejected", kind="episodic")}]))
    plan = consolidator(storage, llm).plan("u", today=TODAY)
    assert plan.add == [] and plan.end == []


def test_a_fact_records_its_events_and_they_support_no_other(storage):
    first, second = events(storage, "draft rejected for charts", "second draft rejected for charts")
    (fact,) = consolidator(storage, conclude("prefers text", 1, 2)).consolidate("u", today=TODAY).add
    assert fact.concluded_from == [first.id_, second.id_]
    assert storage.get("u", [fact.id_])[0].concluded_from == fact.concluded_from
    for _ in range(2):  # a later run draws nothing from the same events again
        assert consolidator(storage, conclude("likes text", 1, 2)).consolidate("u", today=TODAY).add == []


def test_the_events_of_a_fact_found_wrong_do_not_bring_it_back(storage):
    events(storage, "draft rejected for charts", "second draft rejected for charts")
    (fact,) = consolidator(storage, conclude("prefers text", 1, 2)).consolidate("u", today=TODAY).add
    storage.update(fact.ended("wrong"))
    assert consolidator(storage, conclude("prefers text", 1, 2)).plan("u", today=TODAY).add == []


def test_new_events_can_still_show_something(storage):
    events(storage, "draft rejected for charts", "second draft rejected for charts")
    consolidator(storage, conclude("prefers text", 1, 2)).consolidate("u", today=TODAY)
    third, fourth = item("draft rejected as too long", 3, kind="episodic"), item("draft rejected as long", 4, kind="episodic")
    stored(storage, third, fourth)
    # all four events are offered; only the two new ones count
    plan = consolidator(storage, ConcludesFromEveryEvent("prefers short drafts")).plan("u", today=TODAY)
    assert [sorted(one.concluded_from) for one in plan.add] == [sorted([third.id_, fourth.id_])]


def test_a_merged_fact_keeps_its_events(storage):
    stored(storage, item("prefers text over charts", concluded_from=["e1", "e2"]),
           item("prefers text to charts", concluded_from=["e2", "e3"]))
    llm = ScriptedLLM(answer(merges=[{"sources": [1, 2], "memory": memory("prefers text over charts")}]))
    (merged,) = consolidator(storage, llm).plan("u", today=TODAY).add
    assert merged.concluded_from == ["e1", "e2", "e3"]


def test_max_groups_limits_the_calls(storage):
    stored(storage, item("likes trains"), item("likes trains a lot"), item("cat named Pixel"), item("cat named Pixel too"))
    llm = ScriptedLLM()
    consolidator(storage, llm, max_groups=1).plan("u")
    assert len(llm.calls) == 1


def test_planning_writes_nothing(storage):
    stored(storage, item("likes trains"), item("likes trains a lot"))
    consolidator(storage, ScriptedLLM(answer(merges=[{"sources": [1, 2], "memory": memory("x")}]))).plan("u")
    assert len(storage.items("u")) == 2


@pytest.mark.parametrize("settings", [{"group_size": 1}, {"group_size": 0}, {"max_groups": 0}])
def test_bad_settings_are_refused(storage, settings):
    with pytest.raises(ValueError):
        consolidator(storage, ScriptedLLM(), **settings)


def test_the_manager_consolidates_with_its_own_storage(storage):
    stored(storage, item("likes trains"), item("likes trains a lot"))
    llm = ScriptedLLM(answer(merges=[{"sources": [1, 2], "memory": memory("likes trains a lot")}]))
    manager = LongTermMemoryManager(storage, "u", consolidator=consolidator(storage, llm))
    manager.consolidate(today=TODAY)
    assert current(storage) == ["likes trains a lot"]
    with pytest.raises(ValueError, match="no consolidator"):
        LongTermMemoryManager(storage, "u").consolidate()
    with pytest.raises(ValueError, match="consolidator must write"):
        LongTermMemoryManager(InMemoryStorage(), "u", consolidator=consolidator(storage, llm))


def test_the_async_twin(storage):
    stored(storage, item("likes trains"), item("likes trains a lot"))
    llm = ScriptedLLM(answer(merges=[{"sources": [1, 2], "memory": memory("likes trains a lot")}]))
    asyncio.run(consolidator(storage, llm).consolidate_async("u", today=TODAY))
    assert current(storage) == ["likes trains a lot"]


def test_an_event_does_not_end_a_fact(storage):
    stored(storage, item("lives in Munich"), item("moved to Berlin, not lives in Munich", 2, kind="episodic"))
    llm = ScriptedLLM(answer(endings=[{"ended": 1, "by": 2}]))
    assert consolidator(storage, llm).plan("u", today=TODAY).end == []


def test_a_merge_or_a_conclusion_is_as_recent_as_its_newest_source(storage):
    stored(storage, item("likes trains", source_date=date(2026, 3, 1)), item("likes trains a lot", source_date=date(2026, 5, 1)))
    llm = ScriptedLLM(answer(merges=[{"sources": [1, 2], "memory": memory("likes trains a lot")}]))
    (merged,) = consolidator(storage, llm).plan("u", today=TODAY).add
    assert merged.source_date == date(2026, 5, 1) and merged.source_ids == [] and merged.session_id is None

    events = InMemoryStorage()
    stored(events, item("draft rejected for charts", kind="episodic", source_date=date(2026, 2, 1)),
           item("second draft rejected for charts", kind="episodic", source_date=date(2026, 4, 1)))
    concluded = {"sources": [1, 2], "memory": memory("prefers text over charts")}
    (fact,) = consolidator(events, ScriptedLLM(answer(conclusions=[concluded]))).plan("u", today=TODAY).add
    assert fact.source_date == date(2026, 4, 1)


def test_the_llm_sees_the_day_of_the_source(storage):
    stored(storage, item("likes trains", 6, source_date=date(2025, 2, 3)), item("likes trains a lot", 6))
    llm = ScriptedLLM()
    consolidator(storage, llm).plan("u", today=TODAY)
    assert "remembered 2025-02-03] likes trains" in llm.read()
