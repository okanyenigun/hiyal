"""A memory that is no longer true is ended, not deleted: it stays as history, and searches leave it out."""

from datetime import date

import pytest

from hiyal.memory.long_term import (
    CandidateSearch,
    EndReason,
    MeaningSearch,
    MemoryItem,
    RecentSearch,
    WordSearch,
)
from tests.memory.long_term.test_storages import storage  # noqa: F401  (the storage fixture, on every storage)


def item(content, **fields):
    return MemoryItem(content=content, kind="semantic", owner_id="a", **fields)


def contents(items):
    return [found.content for found in items]


class TestItem:
    def test_ending_gives_a_copy_with_the_day_and_the_reason(self):
        berlin = item("lives in Berlin")
        ended = berlin.ended("replaced", on=date(2026, 12, 1), replaced_by="munich-id")
        assert berlin.is_current and not ended.is_current
        assert (ended.ended_on, ended.end_reason, ended.replaced_by) == (date(2026, 12, 1), EndReason.REPLACED, "munich-id")
        assert ended.id_ == berlin.id_

    def test_confirming_gives_a_copy_with_the_day(self):
        assert item("x").confirmed(date(2026, 12, 2)).confirmed_on == date(2026, 12, 2)

    @pytest.mark.parametrize(
        "fields",
        [{"ended_on": date(2026, 1, 1)}, {"end_reason": "wrong"},
         {"ended_on": date(2026, 1, 1), "end_reason": "wrong", "replaced_by": "x"}],
    )
    def test_the_end_fields_must_fit(self, fields):
        with pytest.raises(ValueError):
            item("x", **fields)

    def test_an_unknown_reason_is_refused(self):
        with pytest.raises(ValueError):
            item("x").ended("forgotten")


def test_storages_filter_by_current(storage):  # noqa: F811
    current, ended = item("lives in Munich"), item("lives in Berlin").ended("replaced")
    storage.add(current)
    storage.add(ended)
    assert contents(storage.items("a", current=True)) == ["lives in Munich"]
    assert contents(storage.items("a", current=False)) == ["lives in Berlin"]
    assert len(storage.items("a")) == 2
    assert contents(storage.search("a", "lives", current=True)) == ["lives in Munich"]


def test_ending_a_stored_item_takes_it_out_of_current_searches(storage):  # noqa: F811
    berlin = item("lives in Berlin")
    storage.add(berlin)
    storage.update(berlin.ended("wrong"))
    assert storage.items("a", current=True) == []
    assert storage.items("a", current=False)[0].end_reason is EndReason.WRONG


def test_candidate_search_leaves_ended_ones_out_unless_asked(storage):  # noqa: F811
    storage.add(item("lives in Munich"))
    storage.add(item("lives in Berlin", pinned=True).ended("replaced"))
    sources = [WordSearch(), RecentSearch(5)]
    if hasattr(storage, "similar"):
        sources.append(MeaningSearch(5))
    search = CandidateSearch(storage, sources)
    assert contents(search.find("a", "lives")) == ["lives in Munich"]
    assert sorted(contents(search.find("a", "lives", current=None))) == ["lives in Berlin", "lives in Munich"]
