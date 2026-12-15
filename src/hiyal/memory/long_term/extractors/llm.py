"""LLMExtractor: finds the memories in one LLM call."""

from datetime import date
from .base import BaseExtractor
from ..schemas import ExtractedMemories, Memory, MemoryOrigin
from ....models.bases import BaseLLM
from ....prompts.hub import hub
from ....utility import Checks, Extraction


class LLMExtractor(BaseExtractor):
    """Reads the whole text in one LLM call, for all three kinds of memory.

    The LLM fills in each ``Memory``; the ID, owner and time are not its to set. An answer that is cut
    off or is not in that shape raises ``ValueError`` (see ``Extraction``).
    ``extract_async`` needs an LLM with an async client.
    """

    def __init__(
        self,
        llm: BaseLLM,
        *,
        instructions: str | None = None,
        prompt_name: str = "memory/extract",
        prompt_version: str = "v1",
        author: str = "extractor",
    ) -> None:
        """Extract with ``llm``, following ``instructions``, or else the hub prompt ``prompt_name`` at ``prompt_version``.

        Give your own ``instructions`` to say what matters to your app, and
        an ``author`` to tell which part of your system wrote the items.
        """
        self.llm = llm
        self.author = Checks.non_empty_string(author, "author")
        self.instructions = (
            hub.get(prompt_name, prompt_version)
            if instructions is None
            else Checks.non_empty_string(instructions, "instructions")
        )

    def _extract(
        self, text: str, content_date: date, origin: MemoryOrigin | None
    ) -> list[Memory]:
        instructions = self._instructions(content_date, origin)
        return Extraction.extract(
            self.llm, instructions, text, ExtractedMemories
        ).memories

    async def _extract_async(
        self, text: str, content_date: date, origin: MemoryOrigin | None
    ) -> list[Memory]:
        instructions = self._instructions(content_date, origin)
        found = await Extraction.extract_async(
            self.llm, instructions, text, ExtractedMemories
        )
        return found.memories

    def _instructions(self, content_date: date, origin: MemoryOrigin | None) -> str:
        """The instructions, plus what is known about the text; added to your own instructions too."""
        notes = [
            self.instructions,
            hub.get("memory/extract_date", "v1").format(
                date=f"{content_date:%A, %Y-%m-%d}"
            ),
        ]
        if origin is not None:
            notes.append(
                hub.get("memory/extract_origin", "v1").format(origin=origin.value)
            )
        return "\n\n".join(notes)
