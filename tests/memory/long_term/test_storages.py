"""Every storage keeps owners apart, keeps each ID once, and reads back exactly what it stored."""

import asyncio
import sqlite3
from datetime import date, datetime, timedelta, timezone

import pytest

from tests.memory.long_term.fakes import Embedder

from hiyal.memory.long_term import (
    FileStorage,
    QdrantStorage,
    SQLiteVectorStorage,
    InMemoryStorage,
    MemoryItem,
    MemoryKind,
    SQLiteStorage,
)


@pytest.fixture(params=["memory", "jsonl", "txt", "md", "sqlite", "sqlite-vector", "qdrant"])
def storage(request, tmp_path):
    if request.param == "memory":
        return InMemoryStorage()
    if request.param == "qdrant":
        return QdrantStorage(Embedder(), path=tmp_path / "qdrant")
    if request.param == "sqlite-vector":
        storage = SQLiteVectorStorage(tmp_path / "memory.db", Embedder())
        request.addfinalizer(storage.close)
        return storage
    if request.param != "sqlite":
        return FileStorage(tmp_path / f"memory.{request.param}")
    storage = SQLiteStorage(tmp_path / "memory.db")
    request.addfinalizer(storage.close)
    return storage


def item(content, owner_id="a", kind=MemoryKind.SEMANTIC, **fields):
    return MemoryItem(content=content, owner_id=owner_id, kind=kind, **fields)


def contents(items):
    return [stored.content for stored in items]


def test_each_owner_sees_only_its_own_items_in_order(storage):
    for owner_id, content in [("a", "a1"), ("b", "b1"), ("a", "a2")]:
        storage.add(item(content, owner_id))
    assert contents(storage.items("a")) == ["a1", "a2"]
    assert contents(storage.items("b")) == ["b1"]
    assert storage.items("never-used") == []


def test_items_can_be_filtered_by_kind(storage):
    storage.add(item("fact"))
    storage.add(item("event", kind=MemoryKind.EPISODIC))
    assert contents(storage.items("a", kinds=[MemoryKind.EPISODIC])) == ["event"]
    assert contents(storage.items("a", kinds="episodic")) == ["event"]
    for kinds in (["fact"], []):
        with pytest.raises(ValueError):
            storage.items("a", kinds=kinds)


def test_get_returns_what_was_stored_in_the_order_asked(storage):
    first, second = item("1"), item("2")
    storage.add(first)
    storage.add(second)
    assert storage.get("a", [second.id_, first.id_]) == [second, first]


def test_an_item_of_another_owner_cannot_be_got_updated_or_removed(storage):
    mine = item("mine")
    storage.add(mine)
    with pytest.raises(ValueError):
        storage.get("b", [mine.id_])
    with pytest.raises(ValueError):
        storage.update(item("theirs", "b", id_=mine.id_))
    with pytest.raises(ValueError):
        storage.remove("b", mine.id_)
    assert storage.items("a") == [mine]


def test_a_repeat_is_not_stored_again_and_a_clash_is_refused(storage):
    first = item("1")
    assert storage.add(first) is True
    assert storage.add(first) is False
    with pytest.raises(ValueError):
        storage.add(item("other", id_=first.id_))
    assert storage.items("a") == [first]


def test_update_replaces_the_item_and_keeps_its_place(storage):
    first, second = item("lives in Berlin"), item("2")
    storage.add(first)
    storage.add(second)
    first.content, first.kind = "lives in Munich", MemoryKind.EPISODIC
    assert contents(storage.items("a")) == ["lives in Berlin", "2"]  # not until update
    storage.update(first)
    assert storage.items("a") == [first, second]
    assert storage.items("a", kinds=[MemoryKind.EPISODIC]) == [first]


def test_an_item_expires_after_its_last_day():
    trip = item("visits London", expires_on=date(2026, 9, 22))
    assert not trip.is_expired(date(2026, 9, 22)) and trip.is_expired(date(2026, 9, 23))
    assert not item("likes trains").is_expired(date(9999, 1, 1))


def test_the_expiry_date_is_stored(storage):
    trip = item("visits London", expires_on=date(2026, 9, 22))
    storage.add(trip)
    assert storage.items("a")[0].expires_on == date(2026, 9, 22)


def test_the_expiry_condition_is_stored_and_does_not_expire_by_itself(storage):
    stay = item("works from the parents' house", expires_when="The renovation is finished.")
    storage.add(stay)
    (stored,) = storage.items("a")
    assert stored.expires_when == "The renovation is finished."
    assert not stored.is_expired(date(9999, 1, 1))


def test_an_item_is_pinned_only_when_asked_and_stays_so(storage):
    allergy = item("allergic to nuts")
    assert not allergy.pinned
    allergy.pinned = True
    storage.add(allergy)
    assert storage.items("a")[0].pinned


def test_a_changed_item_is_still_checked():
    with pytest.raises(ValueError):
        item("1").content = ""


def test_remove_deletes_one_item(storage):
    first, second = item("1"), item("2")
    storage.add(first)
    storage.add(second)
    storage.remove("a", first.id_)
    assert storage.items("a") == [second]
    with pytest.raises(ValueError):
        storage.remove("a", first.id_)


def test_clear_empties_one_owner_only(storage):
    first = item("a1")
    storage.add(first)
    storage.add(item("b1", "b"))
    storage.clear("never-used")
    storage.clear("a")
    assert storage.items("a") == []
    assert contents(storage.items("b")) == ["b1"]
    assert storage.add(first) is True  # its ID is free again


def test_the_async_twins_do_the_same(storage):
    async def run():
        first = item("1")
        assert await storage.add_async(first)
        first.content = "2"
        await storage.update_async(first)
        assert await storage.get_async("a", [first.id_]) == [first]
        await storage.remove_async("a", first.id_)
        assert await storage.items_async("a") == []
        await storage.add_async(first)
        await storage.clear_async("a")
        assert await storage.items_async("a") == []

    asyncio.run(run())


def test_sqlite_items_survive_reopening(tmp_path):
    first = item("1")
    storage = SQLiteStorage(tmp_path / "memory.db")
    storage.add(first)
    storage.close()
    reopened = SQLiteStorage(tmp_path / "memory.db")
    assert reopened.items("a") == [first]
    reopened.close()


@pytest.mark.parametrize("suffix", [".jsonl", ".txt", ".md"])
def test_a_reopened_file_keeps_its_items_whatever_the_content(tmp_path, suffix):
    path = tmp_path / f"memory{suffix}"
    awkward = item("a --> b\n@item {}\n<!-- hiyal-item {} -->\u2028İstanbul", owner_id="x\n@item {}")
    FileStorage(path).add(awkward)
    with pytest.raises(FileExistsError):
        FileStorage(path)
    reopened = FileStorage(path, exist_ok=True)
    assert reopened.items(awkward.owner_id) == [awkward]
    assert reopened.add(awkward) is False


def test_an_unsupported_extension_is_refused(tmp_path):
    with pytest.raises(ValueError, match="unsupported file extension"):
        FileStorage(tmp_path / "memory.csv")


def at(hour, **fields):
    """An item created at ``hour`` on 2026-01-01, named by its hour."""
    created = datetime(2026, 1, 1, hour, tzinfo=timezone.utc)
    return item(f"h{hour}", created_at=created, **fields)


class TestFilters:
    def fill(self, storage):
        for one in [
            at(3),
            at(1, pinned=True),
            at(5, kind=MemoryKind.EPISODIC, expires_on=date(2026, 3, 1)),
            at(4, expires_on=date(2026, 1, 31)),
            at(2, kind=MemoryKind.PROCEDURAL),
            item("other owner", "b"),
        ]:
            storage.add(one)

    def test_pinned_or_not(self, storage):
        self.fill(storage)
        assert contents(storage.items("a", pinned="only")) == ["h1"]
        assert contents(storage.items("a", pinned="exclude")) == ["h3", "h5", "h4", "h2"]

    def test_expired_ones_are_left_out(self, storage):
        self.fill(storage)
        assert contents(storage.items("a", unexpired_on=date(2026, 1, 31))) == ["h3", "h1", "h5", "h4", "h2"]
        assert contents(storage.items("a", unexpired_on=date(2026, 2, 1))) == ["h3", "h1", "h5", "h2"]

    def test_newest_first_and_a_limit(self, storage):
        self.fill(storage)
        assert contents(storage.items("a", newest_first=True)) == ["h5", "h4", "h3", "h2", "h1"]
        assert contents(storage.items("a", newest_first=True, limit=2)) == ["h5", "h4"]
        assert contents(storage.items("a", limit=2)) == ["h3", "h1"]

    def test_filters_combine(self, storage):
        self.fill(storage)
        found = storage.items(
            "a", kinds=["semantic", "episodic"], pinned="exclude", unexpired_on=date(2026, 2, 1),
            newest_first=True, limit=2,
        )
        assert contents(found) == ["h5", "h3"]

    def test_equal_times_keep_the_order_they_were_added_in(self, storage):
        for name in "xyz":
            storage.add(item(name, created_at=datetime(2026, 1, 1, tzinfo=timezone.utc)))
        assert contents(storage.items("a", newest_first=True)) == ["x", "y", "z"]

    def test_times_in_other_zones_sort_by_the_moment(self, storage):
        storage.add(item("earlier", created_at=datetime(2026, 1, 1, 12, tzinfo=timezone(timedelta(hours=3)))))
        storage.add(item("later", created_at=datetime(2026, 1, 1, 10, tzinfo=timezone.utc)))
        assert contents(storage.items("a", newest_first=True)) == ["later", "earlier"]

    def test_an_update_is_filtered_by_its_new_values(self, storage):
        one = at(1)
        storage.add(one)
        one.pinned, one.expires_on = True, date(2026, 1, 1)
        storage.update(one)
        assert contents(storage.items("a", pinned="only")) == ["h1"]
        assert storage.items("a", unexpired_on=date(2026, 1, 2)) == []

    @pytest.mark.parametrize("pinned", [True, False, "yes", 1])
    def test_pinned_takes_only_or_exclude(self, storage, pinned):
        with pytest.raises(ValueError, match="pinned must be"):
            storage.items("a", pinned=pinned)

    @pytest.mark.parametrize("limit", [0, -1, True])
    def test_the_limit_must_be_a_positive_integer(self, storage, limit):
        with pytest.raises(ValueError, match="limit"):
            storage.items("a", limit=limit)

    def test_the_async_twin_filters_too(self, storage):
        self.fill(storage)
        found = asyncio.run(storage.items_async("a", newest_first=True, limit=1))
        assert contents(found) == ["h5"]


def test_a_sqlite_file_from_an_older_version_is_refused(tmp_path):
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.execute("CREATE TABLE memory_items (position INTEGER PRIMARY KEY, owner_id TEXT, id TEXT, kind TEXT, item TEXT)")
    old.close()
    with pytest.raises(ValueError, match="older version"):
        SQLiteStorage(path)


# ---------------------------------------------------------------------- read log


def test_the_read_log_tells_which_keys_are_new_for_each_owner(storage):
    assert storage.unread("a", ["k1", "k2", "k1"]) == ["k1", "k2"]
    storage.mark_read("a", ["k1"])
    storage.mark_read("a", ["k1"])  # again: nothing changes
    assert storage.unread("a", ["k2", "k1", "k3"]) == ["k2", "k3"]
    assert storage.unread("b", ["k1"]) == ["k1"]
    assert storage.unread("a", []) == [] and storage.mark_read("a", []) is None


def test_clear_empties_the_owners_read_log_and_remove_keeps_it(storage):
    first = item("a1")
    storage.add(first)
    storage.mark_read("a", ["k1"])
    storage.mark_read("b", ["k1"])
    storage.remove("a", first.id_)
    assert storage.unread("a", ["k1"]) == []
    storage.clear("a")
    assert storage.unread("a", ["k1"]) == ["k1"] and storage.unread("b", ["k1"]) == []


@pytest.mark.parametrize("keys, error", [("k1", TypeError), ([3], TypeError), ([""], ValueError), (None, TypeError)])
def test_bad_keys_are_refused(storage, keys, error):
    with pytest.raises(error):
        storage.unread("a", keys)
    with pytest.raises(error):
        storage.mark_read("a", keys)


def test_the_read_log_async_twins(storage):
    async def run():
        await storage.mark_read_async("a", ["k1"])
        assert await storage.unread_async("a", ["k1", "k2"]) == ["k2"]

    asyncio.run(run())


def test_many_keys_are_looked_up_in_batches(storage):
    keys = [f"k{n}" for n in range(1200)]
    storage.mark_read("a", keys[::2])
    assert storage.unread("a", keys) == keys[1::2]


@pytest.mark.parametrize("kind", ["sqlite", "jsonl", "md", "qdrant"])
def test_the_read_log_survives_reopening(tmp_path, kind):
    def open_storage():
        if kind == "sqlite":
            return SQLiteStorage(tmp_path / "memory.db")
        if kind == "qdrant":
            return QdrantStorage(Embedder(), path=tmp_path / "qdrant")
        return FileStorage(tmp_path / f"memory.{kind}", exist_ok=True)

    storage = open_storage()
    storage.mark_read("a", ["k1"])
    storage.mark_read("b", ["k1"])
    if kind != "jsonl" and kind != "md":
        storage.close()
    reopened = open_storage()
    assert reopened.unread("a", ["k1", "k2"]) == ["k2"]
    reopened.clear("a")
    if kind != "jsonl" and kind != "md":
        reopened.close()
    again = open_storage()
    assert again.unread("a", ["k1"]) == ["k1"] and again.unread("b", ["k1"]) == []
    if kind != "jsonl" and kind != "md":
        again.close()


def test_a_file_storage_refuses_a_read_log_left_from_before(tmp_path):
    FileStorage(tmp_path / "memory.md").mark_read("a", ["k1"])
    assert (tmp_path / "memory.reads.jsonl").exists() and not (tmp_path / "memory.md").exists()
    with pytest.raises(FileExistsError, match="reads.jsonl"):
        FileStorage(tmp_path / "memory.md")
    assert FileStorage(tmp_path / "memory.md", exist_ok=True).unread("a", ["k1"]) == []
