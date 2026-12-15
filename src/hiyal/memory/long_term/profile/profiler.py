"""Profiler: keeps each owner's typed profile up to date, from their memories or from the app."""

import json
from typing import Generic, TypeVar
from pydantic import BaseModel, JsonValue, ValidationError
from .storage import BaseProfileStorage
from .version import ProfileVersion
from ..schemas import MemoryItem, MemoryOrigin
from ....models.bases import BaseLLM
from ....prompts.hub import hub
from ....utility import Checks, Extraction

Profile = TypeVar("Profile", bound=BaseModel)

# A profile is read as plain fact, so only these origins feed it.
_TRUSTED = (MemoryOrigin.USER, MemoryOrigin.APP)


class Profiler(Generic[Profile]):
    """Keeps typed profiles: one per owner, in the developer's ``schema``, each change a new version.

    The developer writes ``schema`` once, as a Pydantic model; the LLM only
    fills in its values::

        class TravelProfile(BaseModel):
            home_city: str | None = None
            diet: str | None = None

        profiler = Profiler(llm, TravelProfile, SQLiteProfileStorage("memory.db"))

    - ``update`` reads the owner's memories and the current profile, and
      saves the profile the LLM returns, checked against ``schema``, as a new
      version. Only current memories from the user or the app are read: a
      profile is read as plain fact, so a document's claim must not become a
      field. The answer must hold every field, so it cannot wipe one.
    - ``set`` changes one field without an LLM, as a new version.
    - ``current`` is the profile as a ``schema`` object; ``history`` every
      version.

    When to update is the app's (see ``LongTermMemoryManager.update_profile``).
    """

    def __init__(
        self,
        llm: BaseLLM,
        schema: type[Profile],
        storage: BaseProfileStorage,
        *,
        instructions: str | None = None,
        prompt_name: str = "memory/profile",
        prompt_version: str = "v1",
    ) -> None:
        """Keep profiles in ``schema``, written by ``llm`` and kept in ``storage``.

        Raises ``TypeError`` when ``schema`` is not a Pydantic model class or
        ``storage`` is not a profile storage.
        """
        if not (isinstance(schema, type) and issubclass(schema, BaseModel)):
            raise TypeError(f"schema must be a Pydantic model class, got {schema!r}")
        if not isinstance(storage, BaseProfileStorage):
            raise TypeError(
                f"storage must be a BaseProfileStorage, got {type(storage).__name__}"
            )
        self.llm = llm
        self.schema = schema
        self.storage = storage
        self.instructions = (
            hub.get(prompt_name, prompt_version)
            if instructions is None
            else Checks.non_empty_string(instructions, "instructions")
        )

    # ------------------------------------------------------------------ reads

    def current(self, owner_id: str) -> Profile | None:
        """The owner's profile as a ``schema`` object; ``None`` before the first version."""
        return self._profile(self.storage.latest(owner_id))

    async def current_async(self, owner_id: str) -> Profile | None:
        """``current``, through the storage's async twins."""
        return self._profile(await self.storage.latest_async(owner_id))

    def history(self, owner_id: str) -> list[ProfileVersion]:
        """Every version of the owner's profile, oldest first."""
        return self.storage.history(owner_id)

    async def history_async(self, owner_id: str) -> list[ProfileVersion]:
        """``history``, through the storage's async twins."""
        return await self.storage.history_async(owner_id)

    # ------------------------------------------------------------------ writes

    def update(
        self, owner_id: str, memories: list[MemoryItem]
    ) -> ProfileVersion | None:
        """Have the LLM update the owner's profile from ``memories``; returns the new version.

        Returns the current version unchanged (``None`` before the first),
        without a call, when no memory can feed the profile. Raises
        ``ValueError`` for an answer that is not the profile.
        """
        latest = self.storage.latest(owner_id)
        usable = self._usable(owner_id, memories)
        if not usable:
            return latest
        profile = Extraction.extract(
            self.llm, self.instructions, self._text(latest, usable), self.schema
        )
        return self._save(owner_id, profile, "llm")

    async def update_async(
        self, owner_id: str, memories: list[MemoryItem]
    ) -> ProfileVersion | None:
        """``update``, through the LLM's async client and the storage's async twins."""
        latest = await self.storage.latest_async(owner_id)
        usable = self._usable(owner_id, memories)
        if not usable:
            return latest
        profile = await Extraction.extract_async(
            self.llm, self.instructions, self._text(latest, usable), self.schema
        )
        return await self._save_async(owner_id, profile, "llm")

    def set(self, owner_id: str, field: str, value: JsonValue) -> ProfileVersion:
        """Set one field to ``value`` without an LLM; returns the new version.

        Raises ``ValueError`` when ``field`` is not one of the schema's, or
        the profile with ``value`` does not fit it.
        """
        profile = self._with(self.storage.latest(owner_id), field, value)
        return self._save(owner_id, profile, "app")

    async def set_async(
        self, owner_id: str, field: str, value: JsonValue
    ) -> ProfileVersion:
        """``set``, through the storage's async twins."""
        profile = self._with(await self.storage.latest_async(owner_id), field, value)
        return await self._save_async(owner_id, profile, "app")

    # ------------------------------------------------------------------ helpers

    def _profile(self, version: ProfileVersion | None) -> Profile | None:
        """``version``'s values as a ``schema`` object."""
        return None if version is None else self.schema.model_validate(version.fields)

    @staticmethod
    def _usable(owner_id: str, memories: list[MemoryItem]) -> list[MemoryItem]:
        """The owner's current memories from the user or the app."""
        Checks.non_empty_string(owner_id, "owner_id")
        return [
            m
            for m in memories
            if m.owner_id == owner_id and m.is_current and m.origin in _TRUSTED
        ]

    @staticmethod
    def _text(latest: ProfileVersion | None, memories: list[MemoryItem]) -> str:
        """What the LLM reads: the current profile, then the numbered memories."""
        current = json.dumps(
            latest.fields if latest else {}, indent=2, ensure_ascii=False
        )
        lines = [
            f"{n}. [{m.kind.value} · from {m.origin.value} · remembered "
            f"{m.source_date.isoformat()}] {' '.join(m.content.split())}"
            for n, m in enumerate(memories, start=1)
        ]
        return f"Current profile:\n{current}\n\nMemories:\n" + "\n".join(lines)

    def _with(
        self, latest: ProfileVersion | None, field: str, value: JsonValue
    ) -> Profile:
        """The current profile with ``field`` set to ``value``, checked against the schema."""
        if field not in self.schema.model_fields:
            raise ValueError(
                f"{field!r} is not a field of {self.schema.__name__}: {', '.join(self.schema.model_fields)}"
            )
        try:
            return self.schema.model_validate(
                {**(latest.fields if latest else {}), field: value}
            )
        except ValidationError as error:
            raise ValueError(
                f"{value!r} does not fit field {field!r}:\n{error}"
            ) from error

    def _save(self, owner_id: str, profile: BaseModel, source: str) -> ProfileVersion:
        """Save ``profile`` as the owner's new version, made by ``source``."""
        version = ProfileVersion(
            owner_id=owner_id, fields=profile.model_dump(mode="json"), source=source
        )
        self.storage.save(version)
        return version

    async def _save_async(
        self, owner_id: str, profile: BaseModel, source: str
    ) -> ProfileVersion:
        """``_save``, through the storage's async twins."""
        version = ProfileVersion(
            owner_id=owner_id, fields=profile.model_dump(mode="json"), source=source
        )
        await self.storage.save_async(version)
        return version
