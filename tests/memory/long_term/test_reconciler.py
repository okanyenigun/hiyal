"""The reconciler fits new memories with the stored ones: it adds, confirms and ends, and never deletes."""

import asyncio
import json
from datetime import date, datetime, timezone

import pytest

from hiyal.memory.long_term import (
    CandidateSearch,
    EndReason,
    InMemoryStorage,
    MemoryItem,
    Plan,
    Reconciler,
    WordSearch,
)
from hiyal.models.schemas import LLMResponse

TODAY = date(2026, 12, 11)


def judgement(new, keep=True, confirms=(), replaces=(), corrects=(), ends=()):
    return {"new": new, "keep": keep, "confirms": list(confirms), "replaces": list(replaces),
            "corrects": list(corrects), "ends": list(ends)}


class ScriptedLLM:
    """Gives the same judgements to every query and records the calls."""

    def __init__(self, *judgements, answer=None):
        self.answer = json.dumps({"judgements": list(judgements)}) if answer is None else answer
        self.calls = []

    def query(self, **parameters):
        self.calls.append(parameters)
        return LLMResponse(text=self.answer, messages=[], provider="openai", id_="r", model="m",
                           created_at=datetime(2026, 1, 1, tzinfo=timezone.utc), status="completed")

    async def query_async(self, **parameters):
        return self.query(**parameters)

    def read(self):
        return self.calls[-1]["user_prompt"].text.split("\n\nJSON schema:")[0].removeprefix("Text:\n")


def item(content, **fields):
    return MemoryItem(content=content, owner_id="u", **{"kind": "semantic", "origin": "user", **fields})


@pytest.fixture
def storage():
    return InMemoryStorage()


def reconciler(storage, llm):
    return Reconciler(llm, CandidateSearch(storage, [WordSearch()]))


def stored(storage, *items):
    for one in items:
        storage.add(one)
    return items


def by_content(storage):
    return {one.content: one for one in storage.items("u")}


def test_with_nothing_related_everything_is_added_without_a_call(storage):
    llm = ScriptedLLM()
    new = [item("likes trains"), item("vegetarian")]
    plan = reconciler(storage, llm).reconcile(new, today=TODAY)
    assert plan == Plan(add=new) and llm.calls == []
    assert len(storage.items("u")) == 2


def test_a_change_ends_the_old_one_as_replaced(storage):
    (berlin,) = stored(storage, item("lives in Berlin"))
    munich = item("lives in Munich")
    plan = reconciler(storage, ScriptedLLM(judgement(1, replaces=[1]))).reconcile([munich], today=TODAY)
    assert plan.add == [munich] and [one.id_ for one in plan.end] == [berlin.id_]
    old = by_content(storage)["lives in Berlin"]
    assert (old.ended_on, old.end_reason, old.replaced_by) == (TODAY, EndReason.REPLACED, munich.id_)
    assert [one.content for one in storage.items("u", current=True)] == ["lives in Munich"]


def test_a_repeat_is_skipped_and_confirms_the_stored_one(storage):
    stored(storage, item("likes trains"))
    plan = reconciler(storage, ScriptedLLM(judgement(1, keep=False, confirms=[1]))).reconcile(
        [item("likes trains a lot")], today=TODAY)
    assert plan.add == [] and len(plan.skip) == 1
    assert by_content(storage)["likes trains"].confirmed_on == TODAY


def test_a_correction_ends_the_old_one_as_wrong(storage):
    stored(storage, item("works at Northstar"))
    reconciler(storage, ScriptedLLM(judgement(1, keep=False, corrects=[1]))).reconcile(
        [item("never worked at Northstar; that was a colleague")], today=TODAY)
    assert by_content(storage)["works at Northstar"].end_reason is EndReason.WRONG
    assert storage.items("u", current=True) == []


def test_a_condition_that_happened_ends_the_old_one_as_over(storage):
    stored(storage, item("works from the parents' house", expires_when="The renovation is finished."))
    reconciler(storage, ScriptedLLM(judgement(1, ends=[1]))).reconcile(
        [item("the renovation of the house is finished", kind="episodic")], today=TODAY)
    assert by_content(storage)["works from the parents' house"].end_reason is EndReason.OVER


def test_the_llm_sees_when_a_memory_ends(storage):
    stored(storage, item("works from the parents' house", expires_on=date(2030, 1, 1),
                         expires_when="The renovation\nis finished."))
    llm = ScriptedLLM(judgement(1, keep=False))
    reconciler(storage, llm).plan([item("the renovation is finished")], today=TODAY)
    assert "· until 2030-01-01 · ends when: The renovation is finished.]" in llm.read()


def test_an_exception_keeps_both(storage):
    stored(storage, item("prefers short reports"))
    reconciler(storage, ScriptedLLM(judgement(1))).reconcile([item("wants this reports detailed")], today=TODAY)
    assert len(storage.items("u", current=True)) == 2


def test_the_llm_sees_numbered_lines_ended_ones_marked(storage):
    stored(storage, item("lives in Berlin", created_at=datetime(2025, 2, 1, tzinfo=timezone.utc)).ended("wrong"))
    llm = ScriptedLLM(judgement(1, keep=False))
    reconciler(storage, llm).plan([item("lives in\\nBerlin", origin="document")], today=TODAY)
    assert llm.read() == (
        "New memories:\nN1. [semantic · from document] lives in\\nBerlin\n\n"
        "Stored memories:\nS1. [semantic · from user · remembered 2025-02-01 · ended: wrong] lives in Berlin"
    )


def test_an_ended_memory_is_not_ended_again_or_confirmed(storage):
    stored(storage, item("lives in Berlin").ended("wrong", on=date(2026, 1, 1)))
    plan = reconciler(storage, ScriptedLLM(judgement(1, keep=False, confirms=[1], corrects=[1]))).plan(
        [item("lives in Berlin")], today=TODAY)
    assert plan.end == [] and plan.confirm == []


def test_the_strongest_reason_wins(storage):
    stored(storage, item("lives in Berlin"))
    plan = reconciler(storage, ScriptedLLM(judgement(1, replaces=[1]), judgement(2, keep=False, corrects=[1]))).plan(
        [item("lives in Munich"), item("never lived in Berlin")], today=TODAY)
    assert [(one.end_reason, one.replaced_by) for one in plan.end] == [(EndReason.WRONG, None)]


def test_what_replaces_a_pinned_memory_is_pinned(storage):
    stored(storage, item("allergic to nuts", pinned=True))
    plan = reconciler(storage, ScriptedLLM(judgement(1, replaces=[1]))).plan(
        [item("allergic to nuts and sesame")], today=TODAY)
    assert plan.add[0].pinned


@pytest.mark.parametrize("source", ["assistant", "tool", "document"])
@pytest.mark.parametrize("ending", ["replaces", "corrects", "ends"])
def test_a_weaker_source_ends_nothing_the_user_said(storage, source, ending):
    stored(storage, item("lives in Munich", origin="user", pinned=True))
    new = item("lives in Hamburg", origin=source)
    plan = reconciler(storage, ScriptedLLM(judgement(1, **{ending: [1]}))).reconcile([new], today=TODAY)
    assert plan.end == []
    assert by_content(storage)["lives in Munich"].is_current
    assert [one.content for one in plan.add] == ["lives in Hamburg"]  # kept beside it
    assert not plan.add[0].pinned  # it replaced nothing, so it takes no pin


@pytest.mark.parametrize("new, old", [("user", "document"), ("app", "user"), ("tool", "assistant"), ("user", "user")])
def test_a_source_that_weighs_as_much_may_end_a_memory(storage, new, old):
    stored(storage, item("lives in Munich", origin=old))
    plan = reconciler(storage, ScriptedLLM(judgement(1, replaces=[1]))).reconcile(
        [item("lives in Hamburg", origin=new)], today=TODAY)
    assert [one.content for one in plan.end] == ["lives in Munich"]


def test_replacing_means_keeping(storage):
    stored(storage, item("lives in Berlin"))
    plan = reconciler(storage, ScriptedLLM(judgement(1, keep=False, replaces=[1]))).plan(
        [item("lives in Munich")], today=TODAY)
    assert len(plan.add) == 1 and plan.end[0].replaced_by == plan.add[0].id_


def test_a_new_memory_left_out_of_the_answer_is_kept(storage):
    stored(storage, item("lives in Berlin"))
    plan = reconciler(storage, ScriptedLLM(judgement(1, keep=False))).plan(
        [item("lives in Munich"), item("lives near a park")], today=TODAY)
    assert [one.content for one in plan.add] == ["lives near a park"]


@pytest.mark.parametrize("bad", [judgement(2), judgement(1, replaces=[2]), judgement(1, ends=[0])])
def test_a_number_not_shown_raises_and_nothing_is_written(storage, bad):
    stored(storage, item("lives in Berlin"))
    with pytest.raises(ValueError, match="the answer"):
        reconciler(storage, ScriptedLLM(bad)).reconcile([item("lives in Munich")], today=TODAY)
    assert len(storage.items("u")) == 1 and storage.items("u")[0].is_current


def test_planning_writes_nothing(storage):
    stored(storage, item("lives in Berlin"))
    reconciler(storage, ScriptedLLM(judgement(1, replaces=[1]))).plan([item("lives in Munich")], today=TODAY)
    assert [one.content for one in storage.items("u", current=True)] == ["lives in Berlin"]


def test_one_owner_at_a_time(storage):
    with pytest.raises(ValueError, match="one owner"):
        reconciler(storage, ScriptedLLM()).plan([item("a"), MemoryItem(content="b", kind="semantic", owner_id="v")])
    assert reconciler(storage, ScriptedLLM()).plan([]) == Plan()


def test_search_must_be_a_candidate_search(storage):
    with pytest.raises(TypeError, match="CandidateSearch"):
        Reconciler(ScriptedLLM(), storage)


def test_the_async_twin(storage):
    stored(storage, item("lives in Berlin"))
    plan = asyncio.run(reconciler(storage, ScriptedLLM(judgement(1, replaces=[1]))).reconcile_async(
        [item("lives in Munich")], today=TODAY))
    assert len(plan.end) == 1
    assert [one.content for one in storage.items("u", current=True)] == ["lives in Munich"]


def test_confirming_without_replacing_adds_nothing(storage):
    stored(storage, item("likes trains"))
    plan = reconciler(storage, ScriptedLLM(judgement(1, keep=True, confirms=[1]))).plan([item("loves trains")], today=TODAY)
    assert plan.add == [] and len(plan.skip) == 1 and len(plan.confirm) == 1


@pytest.mark.parametrize("kind", ["episodic", "procedural"])
def test_only_a_fact_replaces_a_fact(storage, kind):
    (munich,) = stored(storage, item("lives in Munich", pinned=True))
    moved = item("the user moved, lives elsewhere now", kind=kind)
    plan = reconciler(storage, ScriptedLLM(judgement(1, replaces=[1]))).reconcile([moved], today=TODAY)
    assert plan.add == [moved] and plan.end == []  # kept, not pinned in the fact's place
    assert by_content(storage)["lives in Munich"].is_current


def test_an_event_may_still_show_a_fact_was_wrong(storage):
    stored(storage, item("lives in Munich"))
    plan = reconciler(storage, ScriptedLLM(judgement(1, corrects=[1]))).reconcile(
        [item("the user never lived in Munich", kind="episodic")], today=TODAY)
    assert [one.end_reason for one in plan.end] == [EndReason.WRONG]
