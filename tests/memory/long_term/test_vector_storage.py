"""A vector storage finds an owner's items by meaning, and keeps each item's vector in step with it."""

import asyncio
import sqlite3
import subprocess
import sys
from datetime import date, datetime, timezone

import pytest

from hiyal.memory.long_term import (
    CandidateSearch,
    MeaningSearch,
    MemoryItem,
    MemoryKind,
    QdrantStorage,
    SQLiteStorage,
    SQLiteVectorStorage,
)
from tests.memory.long_term.fakes import Embedder

# How much each text is about travel, and about reports.
VECTORS = {"trip": [1, 0], "trains": [0.9, 0.1], "hotels": [0.7, 0.3], "reports": [0, 1], "budget": [0.1, 0.9]}


@pytest.fixture
def embed():
    return Embedder(VECTORS)


@pytest.fixture
def path(tmp_path):
    return tmp_path / "memory.db"


@pytest.fixture(params=["sqlite-vector", "qdrant"])
def storage(path, tmp_path, embed, request):
    if request.param == "qdrant":
        storage = QdrantStorage(embed, path=tmp_path / "qdrant")
    else:
        storage = SQLiteVectorStorage(path, embed)
    request.addfinalizer(storage.close)
    return storage


@pytest.fixture
def sqlite_storage(path, embed, request):
    storage = SQLiteVectorStorage(path, embed)
    request.addfinalizer(storage.close)
    return storage


def item(content, owner_id="a", **fields):
    return MemoryItem(content=content, owner_id=owner_id, **{"kind": "semantic", **fields})


def contents(items):
    return [found.content for found in items]


def fill(storage, *texts, owner_id="a"):
    for text in texts:
        storage.add(item(text, owner_id))


def vector_rows(path):
    connection = sqlite3.connect(path)
    try:
        return connection.execute("SELECT count(*) FROM memory_vectors_rowids").fetchone()[0]
    finally:
        connection.close()


def test_the_closest_come_first_related_or_not(storage):
    fill(storage, "reports", "hotels", "trains")
    assert contents(storage.similar("a", "trip")) == ["trains", "hotels", "reports"]
    assert contents(storage.similar("a", "trip", limit=1)) == ["trains"]


def test_only_the_owners_items_are_compared(storage):
    fill(storage, "reports")
    fill(storage, "trains", owner_id="b")
    assert contents(storage.similar("a", "trip")) == ["reports"]


def test_filters_apply_while_searching(storage):
    storage.add(item("trains", pinned=True))
    storage.add(item("hotels", kind=MemoryKind.EPISODIC, expires_on=date(2026, 1, 1)))
    storage.add(item("reports"))
    assert contents(storage.similar("a", "trip", pinned="exclude")) == ["hotels", "reports"]
    assert contents(storage.similar("a", "trip", kinds=["episodic"])) == ["hotels"]
    assert contents(storage.similar("a", "trip", unexpired_on=date(2026, 1, 2))) == ["trains", "reports"]


def test_an_update_is_embedded_again(storage, embed):
    memory = item("reports")
    storage.add(memory)
    memory.content, memory.pinned = "trains", True
    storage.update(memory)
    assert embed.calls[-1] == ["trains"]
    assert contents(storage.similar("a", "trip", pinned="only")) == ["trains"]


def test_remove_and_clear_take_the_vectors_too(sqlite_storage, path):
    first = item("trains")
    sqlite_storage.add(first)
    fill(sqlite_storage, "hotels", "reports")
    sqlite_storage.remove("a", first.id_)
    assert contents(sqlite_storage.similar("a", "trip")) == ["hotels", "reports"]
    sqlite_storage.clear("a")
    assert sqlite_storage.similar("a", "trip") == [] and vector_rows(path) == 0


def test_a_clash_stores_no_vector(sqlite_storage, path):
    first = item("trains")
    sqlite_storage.add(first)
    with pytest.raises(ValueError, match="another item"):
        sqlite_storage.add(item("hotels", id_=first.id_))
    assert vector_rows(path) == 1


def test_a_blank_query_or_an_empty_storage_embeds_nothing(storage, embed):
    assert storage.similar("a", "trip") == []
    fill(storage, "trains")
    calls = len(embed.calls)
    assert storage.similar("a", "  ") == [] and len(embed.calls) == calls


def test_texts_are_embedded_a_batch_at_a_time(path, request):
    embed = Embedder(VECTORS)
    SQLiteStorage(path).close()
    plain = SQLiteStorage(path)
    fill(plain, "trains", "hotels", "reports")
    plain.close()
    storage = SQLiteVectorStorage(path, embed, embed_batch_size=2)
    request.addfinalizer(storage.close)
    assert embed.calls == [["trains", "hotels"], ["reports"]]


def test_items_without_vectors_are_embedded_once_on_opening(path, request):
    plain = SQLiteStorage(path)
    fill(plain, "trains", "reports")
    plain.close()
    embed = Embedder(VECTORS)
    SQLiteVectorStorage(path, embed).close()
    again = SQLiteVectorStorage(path, embed)
    request.addfinalizer(again.close)
    assert embed.calls == [["trains", "reports"]]
    assert contents(again.similar("a", "trip", limit=1)) == ["trains"]


def test_rebuilding_the_word_index_keeps_the_vectors(path, embed, request):
    first = SQLiteVectorStorage(path, embed)
    fill(first, "trains", "reports")
    first.close()
    again = SQLiteVectorStorage(path, embed, tokenizer="words")
    request.addfinalizer(again.close)
    assert contents(again.similar("a", "trip", limit=1)) == ["trains"]
    assert contents(again.search("a", "reports")) == ["reports"]


def test_another_models_vectors_are_refused(sqlite_storage, path):
    fill(sqlite_storage, "trains")
    sqlite_storage.close()
    other = SQLiteVectorStorage(path, lambda texts: [[1.0, 0.0, 0.0] for _ in texts])
    with pytest.raises(ValueError, match="new embedding model"):
        other.add(item("hotels"))
    other.close()


@pytest.mark.parametrize("embed, error", [("model", TypeError), (lambda texts: [], ValueError)])
def test_a_bad_embed_is_refused(path, embed, error):
    with pytest.raises(error):
        SQLiteVectorStorage(path, embed).add(item("trains"))


def test_the_limit_has_a_ceiling(sqlite_storage):
    with pytest.raises(ValueError, match="at most 4096"):
        sqlite_storage.similar("a", "trip", limit=5000)


def test_the_most_similar_items_can_be_set(path, embed):
    storage = SQLiteVectorStorage(path, embed, max_similar=2)
    fill(storage, "trains", "hotels")
    assert len(storage.similar("a", "trip", limit=2)) == 2
    with pytest.raises(ValueError, match="at most 2"):
        storage.similar("a", "trip", limit=3)
    storage.close()


@pytest.mark.parametrize("value", [0, -1, "many"])
def test_a_bad_max_similar_is_refused(path, embed, value):
    with pytest.raises((TypeError, ValueError)):
        SQLiteVectorStorage(path, embed, max_similar=value)


def test_the_never_expires_day_can_be_set_and_is_remembered(path, embed):
    first = SQLiteVectorStorage(path, embed, never_expires=date(2100, 1, 1))
    fill(first, "trains")
    first.add(item("hotels", expires_on=date(2026, 1, 1)))
    assert contents(first.similar("a", "trip", unexpired_on=date(2027, 1, 1))) == ["trains"]
    first.close()
    with pytest.raises(ValueError, match="never_expires"):
        SQLiteVectorStorage(path, embed)
    again = SQLiteVectorStorage(path, embed, never_expires=date(2100, 1, 1))
    assert contents(again.similar("a", "trip", unexpired_on=date(2027, 1, 1))) == ["trains"]
    again.close()


@pytest.mark.parametrize("value", ["2100-01-01", datetime(2100, 1, 1)])
def test_a_never_expires_that_is_not_a_date_is_refused(path, embed, value):
    with pytest.raises(TypeError, match="never_expires"):
        SQLiteVectorStorage(path, embed, never_expires=value)


def test_the_async_twin(storage):
    fill(storage, "reports", "trains")
    assert contents(asyncio.run(storage.similar_async("a", "trip", limit=1))) == ["trains"]


def test_remove_and_clear_take_the_points_too(storage):
    first = item("trains")
    storage.add(first)
    fill(storage, "hotels", "reports")
    storage.remove("a", first.id_)
    assert contents(storage.similar("a", "trip")) == ["hotels", "reports"]
    storage.clear("a")
    assert storage.similar("a", "trip") == []


class TestQdrant:
    def test_a_reopened_folder_keeps_the_items_and_refuses_another_model(self, tmp_path, embed):
        first = QdrantStorage(embed, path=tmp_path / "q")
        fill(first, "trains", "reports")
        first.close()
        again = QdrantStorage(embed, path=tmp_path / "q")
        assert contents(again.similar("a", "trip", limit=1)) == ["trains"]
        again.close()
        other = QdrantStorage(lambda texts: [[1.0, 0.0, 0.0] for _ in texts], path=tmp_path / "q")
        with pytest.raises(ValueError, match="new embedding model"):
            other.add(item("hotels"))
        other.close()

    def test_collections_are_kept_apart(self, embed):
        storage = QdrantStorage(embed)
        storage.add(item("trains"))
        other = QdrantStorage(embed, client=storage.client, collection="other")
        assert other.items("a") == [] and len(storage.items("a")) == 1

    def test_more_than_a_page_is_read(self, embed):
        storage = QdrantStorage(embed)
        for n in range(600):
            storage.add(item(f"trains {n}"))
        assert len(storage.items("a")) == 600
        assert contents(storage.items("a", limit=3)) == ["trains 0", "trains 1", "trains 2"]

    def test_equal_times_past_the_limit_keep_their_order(self, embed):
        storage = QdrantStorage(embed)
        same = datetime(2026, 1, 1, tzinfo=timezone.utc)
        storage.add(item("newest", created_at=datetime(2026, 2, 1, tzinfo=timezone.utc)))
        for name in "wxyz":
            storage.add(item(name, created_at=same))
        assert contents(storage.items("a", newest_first=True, limit=3)) == ["newest", "w", "x"]

    def test_a_client_and_a_path_are_not_both_taken(self, embed, tmp_path):
        with pytest.raises(ValueError, match="not both"):
            QdrantStorage(embed, client=QdrantStorage(embed).client, path=tmp_path / "q")

    def test_without_qdrant_client_the_error_says_how_to_install_it(self, embed, monkeypatch):
        monkeypatch.setitem(sys.modules, "qdrant_client", None)
        with pytest.raises(ImportError, match=r"hiyal\[qdrant\]"):
            QdrantStorage(embed)

    def test_importing_hiyal_does_not_import_qdrant(self):
        code = "import sys, hiyal.memory.long_term; print('qdrant_client' in sys.modules)"
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        assert result.stdout.strip() == "False"


def test_a_least_similarity_leaves_out_the_unrelated(storage):
    fill(storage, "reports", "hotels", "trains")  # similarity to "trip": 0.99, 0.92 and 0
    assert contents(storage.similar("a", "trip", min_similarity=0.95)) == ["trains"]
    assert contents(storage.similar("a", "trip", min_similarity=0.5)) == ["trains", "hotels"]
    assert contents(asyncio.run(storage.similar_async("a", "trip", min_similarity=0.95))) == ["trains"]


@pytest.mark.parametrize("value", [-0.1, 1.5, "0.5", True])
def test_a_bad_least_similarity_is_refused(storage, value):
    fill(storage, "trains")
    with pytest.raises(ValueError, match="min_similarity"):
        storage.similar("a", "trip", min_similarity=value)


def test_meaning_search_can_ask_for_a_least_similarity(storage):
    fill(storage, "reports", "hotels", "trains")
    search = CandidateSearch(storage, [MeaningSearch(5, min_similarity=0.95)])
    assert contents(search.find("a", "trip")) == ["trains"]
    with pytest.raises(ValueError, match="min_similarity"):
        MeaningSearch(min_similarity=2)
