"""A version of a profile: the values of the developer's fields at one moment."""

from datetime import datetime, timezone
from typing import Literal
from uuid import uuid4
from pydantic import AwareDatetime, BaseModel, Field, JsonValue


class ProfileVersion(BaseModel):
    """One version of an owner's profile: every field's value, who made it, and when.

    ``fields`` holds the developer's profile model as JSON, one key per
    field. Versions are only added, never changed: the latest is the profile.
    """

    id_: str = Field(
        default_factory=lambda: str(uuid4()), min_length=1, description="Version ID."
    )
    owner_id: str = Field(min_length=1, description="Whose profile it is.")
    fields: dict[str, JsonValue] = Field(
        description="The profile's values, one key per field."
    )
    source: Literal["llm", "app"] = Field(
        description="Who made this version: the LLM, from the memories, or the app, setting a field."
    )
    created_at: AwareDatetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="When it was made.",
    )
