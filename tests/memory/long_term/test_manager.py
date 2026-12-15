"""The manager calls the components in order, for one owner; it adds no logic of its own."""

import asyncio
import json
from datetime import date, datetime, timezone

import pytest

from hiyal.memory.long_term import (
    BaseExtractor,
    BaseSelector,
    CandidateSearch,
    EndReason,
    InMemoryStorage,
    LongTermMemoryManager,
    MeaningSearch,
    Memory,
    MemoryOrigin,
    Plan,
    Reconciler,
    RecentSearch,
    SQLiteVectorStorage,
    WordSearch,
)
from hiyal.memory.short_term import Entry
from hiyal.models.schemas import LLMResponse
from hiyal.prompts import UserPrompt
from tests.memory.long_term.fakes import Embedder


class LineExtractor(BaseExtractor):
    """Remembers each line of the text as a semantic memory from the user."""

    def _extract(self, text, content_date, origin):
        return [Memory(content=line, kind="semantic", origin="user") for line in text.splitlines() if line.strip()]


class Shortest(BaseSelector):
    """Keeps the shortest candidate."""

    def _pick(self, query, items):
        return sorted(items, key=lambda item: len(item.content))[:1]


class ScriptedLLM:
    def __init__(self, judgements):
        self.answer = json.dumps({"judgements": judgements})

    def query(self, **parameters):
        return LLMResponse(text=self.answer, messages=[], provider="openai", id_="r", model="m",
                           created_at=datetime(2026, 1, 1, tzinfo=timezone.utc), status="completed")

    async def query_async(self, **parameters):
        return self.query(**parameters)


@pytest.fixture
def storage():
    return InMemoryStorage()


def manager(storage, **parts):
    return LongTermMemoryManager(storage, "u", **parts)


def contents(items):
    return [one.content for one in items]


def test_remember_extracts_and_stores_for_its_owner(storage):
    plan = manager(storage, extractor=LineExtractor()).remember("likes trains\nvegetarian")
    assert contents(plan.add) == ["likes trains", "vegetarian"]
    assert contents(storage.items("u")) == ["likes trains", "vegetarian"]
    assert storage.items("other") == []


def test_remember_needs_an_extractor(storage):
    with pytest.raises(ValueError, match="no extractor"):
        manager(storage).remember("likes trains")


def test_remember_goes_through_the_reconciler(storage):
    manager(storage).add("lives in Berlin", "semantic", origin="user")
    judgements = [{"new": 1, "keep": True, "confirms": [], "replaces": [1], "corrects": [], "ends": []}]
    reconciler = Reconciler(ScriptedLLM(judgements), CandidateSearch(storage, [WordSearch()]))
    manager(storage, extractor=LineExtractor(), reconciler=reconciler).remember("lives in Munich")
    assert contents(storage.items("u", current=True)) == ["lives in Munich"]
    assert storage.items("u", current=False)[0].end_reason is EndReason.REPLACED


def test_the_reconciler_must_write_to_the_same_storage(storage):
    other = Reconciler(ScriptedLLM([]), CandidateSearch(InMemoryStorage(), [WordSearch()]))
    with pytest.raises(ValueError, match="same|this manager's storage"):
        manager(storage, reconciler=other)


def test_the_app_adds_its_own_memories(storage):
    plan = manager(storage).add("allergic to nuts", "semantic", pinned=True)
    (stored,) = storage.items("u")
    assert plan == Plan(add=[stored])
    assert (stored.origin, stored.author, stored.pinned) == (MemoryOrigin.APP, "app", True)


def test_an_added_memory_can_name_its_session(storage):
    manager(storage).add("allergic to nuts", "semantic", session_id="s-1")
    (stored,) = storage.items("u")
    assert (stored.session_id, stored.source_ids, stored.source_date) == ("s-1", [], date.today())


def test_recall_without_a_selector_gives_the_pinned_and_the_first_others(storage):
    memory = manager(storage, recall_limit=1)
    memory.add("allergic to nuts", "semantic", pinned=True)
    memory.add("trip to Rome", "semantic")
    memory.add("trip to Oslo", "semantic")
    assert contents(memory.recall("trip")) == ["allergic to nuts", "trip to Rome"]


def test_recall_with_a_selector_lets_it_judge(storage):
    memory = manager(storage, selector=Shortest())
    for text in ["a long trip to Rome", "trip to Oslo"]:
        memory.add(text, "semantic")
    assert contents(memory.recall("trip")) == ["trip to Oslo"]


def test_recall_leaves_out_the_excluded_and_the_expired(storage):
    memory = manager(storage)
    memory.add("trip to Rome", "semantic", expires_on=date(2026, 1, 1))
    memory.add("trip to Oslo", "semantic")
    oslo = storage.items("u")[1]
    assert memory.recall("trip", exclude=[oslo.id_], unexpired_on=date(2026, 1, 1)) == [storage.items("u")[0]]
    assert memory.recall("trip", exclude=[oslo.id_], unexpired_on=date(2026, 1, 2)) == []


def test_recall_entry_is_presented_or_none(storage):
    memory = manager(storage)
    assert memory.recall_entry("trip") is None
    memory.add("trip to Oslo", "semantic")
    entry = memory.recall_entry("trip")
    assert entry.payload.source == "long_term_memory" and "trip to Oslo" in entry.payload.text


def test_forget_deletes_one_and_forget_all_every_one(storage):
    memory = manager(storage)
    memory.add("a", "semantic")
    memory.add("b", "semantic")
    memory.forget(storage.items("u")[0].id_)
    assert contents(memory.items()) == ["b"]
    memory.forget_all()
    assert memory.items() == []


def test_default_sources_follow_the_storage(storage, tmp_path):
    assert [type(s) for s in manager(storage).search.sources] == [WordSearch, RecentSearch]
    vectors = SQLiteVectorStorage(tmp_path / "m.db", Embedder())
    assert [type(s) for s in manager(vectors).search.sources] == [WordSearch, MeaningSearch, RecentSearch]
    vectors.close()


@pytest.mark.parametrize(
    "parts, error",
    [({"extractor": "llm"}, TypeError), ({"selector": Shortest}, TypeError), ({"recall_limit": 0}, ValueError)],
)
def test_bad_parts_are_refused(storage, parts, error):
    with pytest.raises(error):
        manager(storage, **parts)


def test_a_blank_owner_is_refused(storage):
    with pytest.raises(ValueError):
        LongTermMemoryManager(storage, "")


def test_the_async_twins(storage):
    async def run():
        memory = manager(storage, extractor=LineExtractor(), selector=Shortest())
        await memory.remember_async("a long trip to Rome\ntrip to Oslo")
        await memory.add_async("allergic to nuts", "semantic", pinned=True)
        picked = await memory.recall_async("trip")
        entry = await memory.recall_entry_async("trip")
        assert contents(picked) == ["allergic to nuts", "trip to Oslo"]
        assert "trip to Oslo" in entry.payload.text
        await memory.forget_async(storage.items("u")[0].id_)
        assert len(await memory.items_async()) == 2
        await memory.forget_all_async()
        assert await memory.items_async() == []

    asyncio.run(run())


# ---------------------------------------------------------------------- reading once


class CountingExtractor(LineExtractor):
    """A LineExtractor that records every text it is given, and can be made to fail."""

    def __init__(self):
        self.texts, self.fail = [], False

    def _extract(self, text, content_date, origin):
        self.texts.append(text)
        if self.fail:
            raise ValueError("the LLM failed")
        new_part = text.split("</earlier>")[-1]  # as the prompt asks: nothing from the context
        return [Memory(content=line.removeprefix("User: "), kind="semantic", origin="user")
                for line in new_part.splitlines() if line.startswith("User: ")]


def said(text):
    return Entry.of(UserPrompt(text=text))


def test_the_same_content_is_read_once(storage):
    extractor = CountingExtractor()
    memory = manager(storage, extractor=extractor)
    memory.remember("User: likes trains")
    assert memory.remember("User: likes trains") == Plan() and len(extractor.texts) == 1
    assert contents(storage.items("u")) == ["likes trains"]


def test_a_growing_conversation_is_read_one_new_part_at_a_time(storage):
    extractor = CountingExtractor()
    memory = manager(storage, extractor=extractor, remember_context=1)
    conversation = [said("likes trains"), said("vegetarian")]
    memory.remember(conversation, session_id="s-1")
    conversation += [said("lives in Oslo")]
    plan = memory.remember(conversation, session_id="s-1")
    assert contents(plan.add) == ["lives in Oslo"]
    assert plan.add[0].source_ids == [conversation[2].id_] and plan.add[0].session_id == "s-1"
    earlier, new = extractor.texts[1].split("</earlier>")
    assert "User: vegetarian" in earlier and "likes trains" not in earlier and "User: lives in Oslo" in new


def test_without_context_only_the_new_part_is_shown(storage):
    extractor = CountingExtractor()
    memory = manager(storage, extractor=extractor, remember_context=0)
    conversation = [said("likes trains")]
    memory.remember(conversation)
    memory.remember(conversation + [said("vegetarian")])
    assert extractor.texts[1] == "User: vegetarian"


def test_a_failure_leaves_the_content_to_be_read_again(storage):
    extractor = CountingExtractor()
    extractor.fail = True
    memory = manager(storage, extractor=extractor)
    with pytest.raises(ValueError):
        memory.remember("User: likes trains")
    extractor.fail = False
    assert contents(memory.remember("User: likes trains").add) == ["likes trains"]


def test_a_failed_write_leaves_the_content_to_be_read_again(storage):
    reconciler = Reconciler(ScriptedLLM([{"new": 9}]), CandidateSearch(storage, [WordSearch()]))
    manager(storage).add("likes trains", "semantic", origin="user")
    memory = manager(storage, extractor=CountingExtractor(), reconciler=reconciler)
    with pytest.raises(ValueError):
        memory.remember("User: likes trains a lot")
    assert storage.unread("u", [BaseExtractor.text_key("User: likes trains a lot")]) != []


def test_forget_keeps_the_read_log_and_forget_all_clears_it(storage):
    extractor = CountingExtractor()
    memory = manager(storage, extractor=extractor)
    memory.remember("User: likes trains")
    memory.forget(storage.items("u")[0].id_)
    assert memory.remember("User: likes trains") == Plan()
    memory.forget_all()
    assert contents(memory.remember("User: likes trains").add) == ["likes trains"]


def test_a_negative_context_is_refused(storage):
    with pytest.raises(ValueError, match="remember_context"):
        manager(storage, remember_context=-1)


def test_reading_once_in_async_code(storage):
    async def run():
        extractor = CountingExtractor()
        memory = manager(storage, extractor=extractor)
        conversation = [said("likes trains")]
        await memory.remember_async(conversation)
        assert await memory.remember_async(conversation) == Plan()
        plan = await memory.remember_async(conversation + [said("vegetarian")])
        assert contents(plan.add) == ["vegetarian"] and len(extractor.texts) == 2

    asyncio.run(run())
