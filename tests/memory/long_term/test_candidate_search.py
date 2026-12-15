"""Candidate search merges several searches of a storage into one list, pinned items first."""

import asyncio
from datetime import date, datetime, timezone

import pytest

from hiyal.memory.long_term import (
    BaseSource,
    CandidateSearch,
    InMemoryStorage,
    MeaningSearch,
    MemoryItem,
    RecentSearch,
    SQLiteVectorStorage,
    WordSearch,
)
from tests.memory.long_term.fakes import Embedder

VECTORS = {"trip": [1, 0], "rail journeys": [0.95, 0.05], "hotel bookings": [0.6, 0.4],
           "trip notes": [0.3, 0.7], "budget": [0, 1], "cat named pixel": [0.1, 0.9],
           "trip insurance": [0.5, 0.5], "trip to rome": [0.8, 0.2], "trip to oslo": [0.8, 0.2],
           "trip checklist": [0.9, 0.1]}


def item(content, day=1, **fields):
    created = datetime(2026, 1, day, tzinfo=timezone.utc)
    return MemoryItem(content=content, kind="semantic", owner_id="a", created_at=created, **fields)


def contents(items):
    return [found.content for found in items]


@pytest.fixture
def storage(tmp_path, request):
    storage = SQLiteVectorStorage(tmp_path / "m.db", Embedder(VECTORS))
    request.addfinalizer(storage.close)
    for one in [
        item("rail journeys", 1),
        item("hotel bookings", 2),
        item("trip notes", 3),
        item("budget", 4),
        item("cat named pixel", 5),
    ]:
        storage.add(one)
    return storage


class Listed(BaseSource):
    """A source returning the given contents, in order, from the storage."""

    def __init__(self, *names):
        super().__init__()
        self.names = names

    def find(self, storage, owner_id, query, unexpired_on, current=True):
        by_content = {one.content: one for one in storage.items(owner_id)}
        return [by_content[name] for name in self.names]


def test_each_source_finds_its_own_candidates(storage):
    assert contents(CandidateSearch(storage, [WordSearch()]).find("a", "trip")) == ["trip notes"]
    assert contents(CandidateSearch(storage, [MeaningSearch(2)]).find("a", "trip")) == ["rail journeys", "hotel bookings"]
    assert contents(CandidateSearch(storage, [RecentSearch(2)]).find("a", "anything")) == ["cat named pixel", "budget"]


def test_a_candidate_found_by_several_sources_comes_first(storage):
    search = CandidateSearch(storage, [Listed("budget", "trip notes"), Listed("hotel bookings", "trip notes")])
    assert contents(search.find("a", "q")) == ["trip notes", "budget", "hotel bookings"]


def test_words_and_meaning_together(storage):
    search = CandidateSearch(storage, [WordSearch(5), MeaningSearch(2)])
    assert contents(search.find("a", "trip")) == ["trip notes", "rail journeys", "hotel bookings"]


def test_pinned_ones_come_first_and_are_not_found_twice(storage):
    storage.add(item("trip insurance", pinned=True))
    found = CandidateSearch(storage, [WordSearch(), RecentSearch(1)]).find("a", "trip")
    assert contents(found) == ["trip insurance", "trip notes", "cat named pixel"]


def test_expired_ones_are_left_out_pinned_too(storage):
    storage.add(item("trip to rome", pinned=True, expires_on=date(2026, 1, 9)))
    storage.add(item("trip to oslo", expires_on=date(2026, 1, 9)))
    search = CandidateSearch(storage, [WordSearch()])
    assert "trip to oslo" in contents(search.find("a", "trip", unexpired_on=date(2026, 1, 9)))
    assert contents(search.find("a", "trip", unexpired_on=date(2026, 1, 10))) == ["trip notes"]
    assert contents(search.find("a", "trip")) == ["trip notes"]  # judged today by default


def test_excluded_ones_are_left_out(storage):
    pin = item("trip insurance", pinned=True)
    storage.add(pin)
    notes = storage.search("a", "notes")[0]
    found = CandidateSearch(storage, [WordSearch()]).find("a", "trip", exclude={pin.id_, notes.id_})
    assert found == []


def test_meaning_needs_a_vector_storage():
    with pytest.raises(TypeError, match="needs a vector storage"):
        CandidateSearch(InMemoryStorage(), [MeaningSearch()])


@pytest.mark.parametrize(
    "sources, error",
    [([], ValueError), (["words"], TypeError)],
)
def test_bad_sources_are_refused(sources, error):
    with pytest.raises(error):
        CandidateSearch(InMemoryStorage(), sources)


def test_bad_arguments_are_refused(storage):
    with pytest.raises(TypeError, match="storage must be"):
        CandidateSearch("db", [WordSearch()])
    with pytest.raises(ValueError, match="rank_constant"):
        CandidateSearch(storage, [WordSearch()], rank_constant=-1)
    with pytest.raises(ValueError, match="limit"):
        WordSearch(0)
    search = CandidateSearch(storage, [WordSearch()])
    with pytest.raises(TypeError, match="query must be"):
        search.find("a", None)
    with pytest.raises(TypeError, match="exclude must be"):
        search.find("a", "trip", exclude="abc")


def test_the_async_twin_searches_the_sources_together(storage):
    search = CandidateSearch(storage, [WordSearch(5), MeaningSearch(2)])
    assert contents(asyncio.run(search.find_async("a", "trip"))) == ["trip notes", "rail journeys", "hotel bookings"]


def test_any_storage_works_for_words_and_recency():
    storage = InMemoryStorage()
    storage.add(item("trip notes", 1))
    storage.add(item("budget", 2))
    assert contents(CandidateSearch(storage, [WordSearch(), RecentSearch(1)]).find("a", "trip")) == ["trip notes", "budget"]


def test_a_source_can_keep_to_some_kinds(storage):
    storage.add(MemoryItem(content="trip checklist", kind="procedural", owner_id="a"))
    found = CandidateSearch(storage, [WordSearch(kinds="procedural"), RecentSearch(5, kinds=["procedural"])]).find("a", "trip")
    assert contents(found) == ["trip checklist"]
    with pytest.raises(ValueError):
        WordSearch(kinds=[])
