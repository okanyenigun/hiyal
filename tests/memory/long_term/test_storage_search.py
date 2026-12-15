"""Every storage searches an owner's items by the words of a query; SQLite does it on a word index."""

import asyncio
import sqlite3
from datetime import date

import pytest

from hiyal.memory.long_term import (
    FileStorage,
    InMemoryStorage,
    MemoryItem,
    MemoryKind,
    QdrantStorage,
    SQLiteStorage,
    SQLiteVectorStorage,
)
from tests.memory.long_term.fakes import Embedder


@pytest.fixture(params=["memory", "jsonl", "sqlite", "sqlite-words", "sqlite-vector", "qdrant"])
def make(request, tmp_path):
    """Opens the storage under test with a ``language``; opening it again reads what was stored (except in memory)."""

    def opened(language=None):
        if request.param == "memory":
            return InMemoryStorage(language=language)
        if request.param == "jsonl":
            return FileStorage(tmp_path / "memory.jsonl", exist_ok=True, language=language)
        tokenizer = "words" if request.param == "sqlite-words" else "trigram"
        if request.param == "qdrant":
            return QdrantStorage(Embedder(), path=tmp_path / "qdrant", language=language)
        if request.param == "sqlite-vector":
            storage = SQLiteVectorStorage(tmp_path / "memory.db", Embedder(), language=language)
        else:
            storage = SQLiteStorage(tmp_path / "memory.db", language=language, tokenizer=tokenizer)
        request.addfinalizer(storage.close)
        return storage

    return opened


@pytest.fixture
def storage(make):
    return make()


def item(content, owner_id="a", **fields):
    return MemoryItem(content=content, owner_id=owner_id, **{"kind": "semantic", **fields})


def contents(items):
    return [found.content for found in items]


PROJECTS = [
    "The user works with Project Horizon.",
    "Project Horizon was completed in September.",
    "The user prefers train travel.",
    "Atlas is another project.",
]


def fill(storage, texts=PROJECTS, owner_id="a"):
    for text in texts:
        storage.add(item(text, owner_id))


def test_the_best_matches_come_first_and_others_are_left_out(storage):
    fill(storage)
    found = storage.search("a", "When was Horizon COMPLETED?")
    assert contents(found)[0] == "Project Horizon was completed in September."
    assert "The user prefers train travel." not in contents(found)


def test_a_rare_word_counts_for_more(storage):
    fill(storage)
    assert contents(storage.search("a", "atlas project", limit=1)) == ["Atlas is another project."]


def test_only_the_owners_items_are_searched(storage):
    fill(storage, ["Horizon is mine."], "a")
    fill(storage, ["Horizon is theirs."], "b")
    assert contents(storage.search("a", "horizon")) == ["Horizon is mine."]


def test_filters_and_a_limit(storage):
    storage.add(item("horizon pinned", pinned=True))
    storage.add(item("horizon event", kind=MemoryKind.EPISODIC))
    storage.add(item("horizon over", expires_on=date(2026, 1, 1)))
    storage.add(item("horizon fact"))
    assert contents(storage.search("a", "horizon", pinned="only")) == ["horizon pinned"]
    assert contents(storage.search("a", "horizon", kinds=["episodic"])) == ["horizon event"]
    assert "horizon over" not in contents(storage.search("a", "horizon", unexpired_on=date(2026, 1, 2)))
    assert len(storage.search("a", "horizon", limit=2)) == 2


def test_changes_reach_the_search(storage):
    first, second = item("Lives in Berlin."), item("Likes Berlin trains.")
    storage.add(first)
    storage.add(second)
    first.content = "Lives in Munich."
    storage.update(first)
    assert contents(storage.search("a", "munich")) == ["Lives in Munich."]
    assert contents(storage.search("a", "berlin")) == ["Likes Berlin trains."]
    storage.remove("a", second.id_)
    assert storage.search("a", "berlin") == []
    storage.clear("a")
    assert storage.search("a", "munich") == []


@pytest.mark.parametrize("query", ["", "   ", "!?"])
def test_a_query_with_no_words_finds_nothing(storage, query):
    fill(storage)
    assert storage.search("a", query) == []


def test_a_languages_common_words_are_not_searched(make):
    storage = make(language="en")
    fill(storage)
    assert storage.search("a", "the of with") == []


@pytest.mark.parametrize(
    "language, content, query",
    [(None, "İstanbul ofisi", "istanbul"), (None, "istanbul ofisi", "İSTANBUL"),
     ("tr", "IĞDIR ofisi", "ığdır"), (None, "Büro in München", "MÜNCHEN"), (None, "Офис в Москве", "офис")],
)
def test_words_match_whatever_their_case_in_any_language(make, language, content, query):
    storage = make(language=language)
    fill(storage, [content, "something else"])
    assert contents(storage.search("a", query)) == [content]


@pytest.mark.parametrize("bad, error", [({"limit": 0}, ValueError), ({"query": 3}, TypeError), ({"kinds": []}, ValueError)])
def test_bad_arguments_are_refused(storage, bad, error):
    arguments = {"query": "q", **bad}
    with pytest.raises(error):
        storage.search("a", arguments.pop("query"), **arguments)


def test_the_async_twin_searches_too(storage):
    fill(storage)
    assert contents(asyncio.run(storage.search_async("a", "atlas", limit=1))) == ["Atlas is another project."]


class TestSQLiteIndex:
    def test_trigrams_find_a_word_inside_a_longer_one(self, tmp_path):
        storage = SQLiteStorage(tmp_path / "m.db")
        fill(storage, ["Karar toplantıda alındı.", "Bütçe onaylandı."])
        assert contents(storage.search("a", "toplantı")) == ["Karar toplantıda alındı."]
        assert storage.search("a", "ka") == []  # fewer than three letters are not searched

    def test_a_reopened_file_searches_without_rebuilding(self, tmp_path):
        path = tmp_path / "m.db"
        first = SQLiteStorage(path)
        fill(first)
        first.close()
        raw = sqlite3.connect(path)
        raw.execute("UPDATE memory_search SET content = 'marker' WHERE rowid = 1")
        raw.commit()
        raw.close()
        again = SQLiteStorage(path)  # same settings: the index is kept as it is
        assert contents(again.search("a", "marker")) == [PROJECTS[0]]
        again.close()

    def test_whole_words_do_not(self, tmp_path):
        storage = SQLiteStorage(tmp_path / "m.db", tokenizer="words")
        fill(storage, ["Karar toplantıda alındı."])
        assert storage.search("a", "toplantı") == []

    def test_other_settings_rebuild_the_index_from_the_items(self, tmp_path):
        path = tmp_path / "m.db"
        first = SQLiteStorage(path, tokenizer="words")
        fill(first, ["Karar toplantıda alındı.", "IĞDIR ofisi"])
        first.close()
        again = SQLiteStorage(path, language="tr")
        assert contents(again.search("a", "toplantı")) == ["Karar toplantıda alındı."]
        assert contents(again.search("a", "ığdır")) == ["IĞDIR ofisi"]
        again.close()

    def test_an_index_from_before_search_is_built(self, tmp_path):
        path = tmp_path / "m.db"
        SQLiteStorage(path).close()
        raw = sqlite3.connect(path)
        raw.execute("DROP TABLE memory_search")
        raw.commit()
        raw.close()
        storage = SQLiteStorage(path)
        storage.add(item("Atlas project"))
        assert contents(storage.search("a", "atlas")) == ["Atlas project"]
        storage.close()

    def test_an_unknown_tokenizer_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match="tokenizer"):
            SQLiteStorage(tmp_path / "m.db", tokenizer="porter")
