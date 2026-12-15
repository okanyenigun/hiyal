"""A typed profile: the developer's fields, kept up to date from the memories, each change a new version."""

import asyncio
import json
from datetime import datetime, timezone

import pytest
from pydantic import BaseModel

from hiyal.memory.long_term import (
    FileProfileStorage,
    InMemoryProfileStorage,
    InMemoryStorage,
    LongTermMemoryManager,
    MemoryItem,
    Presenter,
    Profiler,
    ProfileVersion,
    SQLiteProfileStorage,
)
from hiyal.models.schemas import LLMResponse


class TravelProfile(BaseModel):
    home_city: str | None = None
    diet: str | None = None
    languages: list[str] = []


class ScriptedLLM:
    def __init__(self, answer):
        self.answer = json.dumps(answer) if isinstance(answer, dict) else answer
        self.calls = []

    def query(self, **parameters):
        self.calls.append(parameters)
        return LLMResponse(text=self.answer, messages=[], provider="openai", id_="r", model="m",
                           created_at=datetime(2026, 1, 1, tzinfo=timezone.utc), status="completed")

    async def query_async(self, **parameters):
        return self.query(**parameters)

    def read(self):
        return self.calls[-1]["user_prompt"].text.split("\n\nJSON schema:")[0].removeprefix("Text:\n")


MUNICH = {"home_city": "Munich", "diet": "vegetarian", "languages": ["Turkish", "English"]}


def item(content, owner_id="u", **fields):
    created = datetime(2026, 3, 1, tzinfo=timezone.utc)
    return MemoryItem(content=content, owner_id=owner_id, created_at=created,
                      **{"kind": "semantic", "origin": "user", **fields})


@pytest.fixture(params=["memory", "file", "sqlite"])
def profiles(request, tmp_path):
    if request.param == "memory":
        return InMemoryProfileStorage()
    if request.param == "file":
        return FileProfileStorage(tmp_path / "profiles.jsonl")
    storage = SQLiteProfileStorage(tmp_path / "memory.db")
    request.addfinalizer(storage.close)
    return storage


def version(owner_id="u", **fields):
    return ProfileVersion(owner_id=owner_id, fields=fields, source="app")


class TestStorages:
    def test_versions_are_kept_per_owner_in_order(self, profiles):
        first, second, other = version(diet="meat"), version(diet="vegetarian"), version("v", diet="vegan")
        for one in (first, second, other):
            profiles.save(one)
        assert profiles.history("u") == [first, second] and profiles.latest("u") == second
        assert profiles.latest("nobody") is None and profiles.history("nobody") == []

    def test_clear_deletes_one_owners_versions(self, profiles):
        profiles.save(version(diet="meat"))
        profiles.save(version("v", diet="vegan"))
        profiles.clear("u")
        assert profiles.history("u") == [] and len(profiles.history("v")) == 1

    def test_the_async_twins(self, profiles):
        asyncio.run(profiles.save_async(version(diet="meat")))
        assert asyncio.run(profiles.latest_async("u")).fields == {"diet": "meat"}

    def test_files_survive_reopening(self, tmp_path):
        FileProfileStorage(tmp_path / "p.jsonl").save(version(diet="meat"))
        first = SQLiteProfileStorage(tmp_path / "m.db")
        first.save(version(diet="vegan"))
        first.close()
        again = SQLiteProfileStorage(tmp_path / "m.db")
        assert FileProfileStorage(tmp_path / "p.jsonl").latest("u").fields == {"diet": "meat"}
        assert again.latest("u").fields == {"diet": "vegan"}
        again.close()


class TestProfiler:
    def test_update_saves_the_llms_profile_as_a_new_version(self, profiles):
        profiler = Profiler(ScriptedLLM(MUNICH), TravelProfile, profiles)
        new = profiler.update("u", [item("lives in Munich")])
        assert new.source == "llm" and profiler.current("u") == TravelProfile(**MUNICH)

    def test_only_current_memories_from_the_user_or_the_app_are_read(self, profiles):
        llm = ScriptedLLM(MUNICH)
        Profiler(llm, TravelProfile, profiles).update("u", [
            item("lives in Munich"),
            item("set by the app", origin="app"),
            item("a blog says vegan", origin="document"),
            item("lived in Berlin").ended("replaced"),
            item("someone else's", owner_id="v"),
        ])
        assert llm.read() == (
            "Current profile:\n{}\n\nMemories:\n"
            "1. [semantic · from user · remembered 2026-03-01] lives in Munich\n"
            "2. [semantic · from app · remembered 2026-03-01] set by the app"
        )

    def test_with_nothing_usable_there_is_no_call(self, profiles):
        llm = ScriptedLLM(MUNICH)
        profiler = Profiler(llm, TravelProfile, profiles)
        assert profiler.update("u", [item("a blog says vegan", origin="document")]) is None and llm.calls == []

    def test_the_answer_must_hold_every_field(self, profiles):
        with pytest.raises(ValueError, match="leaves out"):
            Profiler(ScriptedLLM({"home_city": "Munich"}), TravelProfile, profiles).update("u", [item("x")])
        assert profiles.history("u") == []

    def test_the_app_sets_one_field(self, profiles):
        profiler = Profiler(ScriptedLLM(MUNICH), TravelProfile, profiles)
        profiler.update("u", [item("lives in Munich")])
        profiler.set("u", "diet", "vegan")
        assert profiler.current("u").diet == "vegan" and profiler.current("u").home_city == "Munich"
        assert [v.source for v in profiler.history("u")] == ["llm", "app"]
        with pytest.raises(ValueError, match="not a field"):
            profiler.set("u", "shoe_size", 42)
        with pytest.raises(ValueError, match="does not fit"):
            profiler.set("u", "languages", 3)

    def test_bad_parts_are_refused(self, profiles):
        with pytest.raises(TypeError):
            Profiler(ScriptedLLM(MUNICH), dict, profiles)
        with pytest.raises(TypeError):
            Profiler(ScriptedLLM(MUNICH), TravelProfile, InMemoryStorage())


class TestPresenter:
    def test_the_profile_comes_first_one_filled_field_a_line(self):
        text = Presenter().text([item("likes trains")], profile=TravelProfile(**{**MUNICH, "diet": None}))
        assert "\n\nProfile:\n- Home city: Munich\n- Languages: Turkish, English\n\n- likes trains\n" in text

    def test_a_profile_alone_still_makes_an_entry(self):
        entry = Presenter().entry([], profile=TravelProfile(home_city="Munich"))
        assert "- Home city: Munich" in entry.payload.text and entry.payload.data == {"memory_ids": []}
        assert Presenter().entry([], profile=TravelProfile()) is None


class TestManager:
    def manager(self, llm=None, **settings):
        profiler = Profiler(llm or ScriptedLLM(MUNICH), TravelProfile, InMemoryProfileStorage())
        return LongTermMemoryManager(InMemoryStorage(), "u", profiler=profiler, **settings)

    def test_update_profile_reads_the_newest_current_memories(self):
        llm = ScriptedLLM(MUNICH)
        manager = self.manager(llm, profile_memories=1)
        manager.add("lived in Berlin", "semantic", origin="user")
        manager.add("lives in Munich", "semantic", origin="user")
        manager.update_profile()
        assert "lives in Munich" in llm.read() and "Berlin" not in llm.read()
        assert manager.profile().home_city == "Munich" and len(manager.profile_history()) == 1

    def test_recall_entry_shows_the_profile_unless_told_not_to(self):
        manager = self.manager()
        manager.set_profile("home_city", "Munich")
        assert "- Home city: Munich" in manager.recall_entry("trip").payload.text
        quiet = self.manager(show_profile=False)
        quiet.set_profile("home_city", "Munich")
        assert quiet.recall_entry("trip") is None

    def test_without_a_profiler(self):
        manager = LongTermMemoryManager(InMemoryStorage(), "u")
        assert manager.profile() is None
        for call in (manager.update_profile, manager.profile_history, lambda: manager.set_profile("a", 1)):
            with pytest.raises(ValueError, match="no profiler"):
                call()

    def test_the_async_twins(self):
        async def run():
            manager = self.manager()
            await manager.add_async("lives in Munich", "semantic", origin="user")
            await manager.update_profile_async()
            await manager.set_profile_async("diet", "vegan")
            assert (await manager.profile_async()).diet == "vegan"
            assert len(await manager.profile_history_async()) == 2
            assert "Profile:" in (await manager.recall_entry_async("trip")).payload.text

        asyncio.run(run())
