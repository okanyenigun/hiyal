from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, TypeVar
from pydantic import BaseModel
from ..prompts import SystemPrompt, UserPrompt

if (
    TYPE_CHECKING
):  # only for the annotations: the model layer itself imports this package
    from ..models.bases import BaseLLM

Model = TypeVar("Model", bound=BaseModel)


class Extraction:
    """Helpers for extracting structured data from a text with an LLM.

    ``extract`` reads one text. ``extract_many`` reads several at once with
    ordinary queries, and ``extract_batch`` as one job through the provider's
    batch API, usually cheaper but slower. Each has an ``_async`` twin for an
    LLM with an async client.

    All of them use the LLM's ``output_schema``: ``schema`` is a Pydantic
    class whose fields are all declared (no ``dict`` or ``Any``), and the
    model must support structured output. **Every field must be in the
    answer**, an empty value when the text has nothing for it. A field left
    out would take its default silently; for notes being updated, that would
    wipe what it held. The LLM's own tools are not offered.
    """

    @staticmethod
    def extract(
        llm: "BaseLLM", system_prompt: str, text: str, schema: type[Model]
    ) -> Model:
        """``schema`` filled in from ``text`` by one ``llm`` call that follows ``system_prompt``.

        Raises ``TypeError`` when ``schema`` is not a Pydantic model class,
        and ``ValueError`` when ``text`` is blank or ``schema`` has a
        free-form field. An answer that is cut off or does not fit raises
        ``StructuredOutputError``, a ``ValueError`` that holds the response.
        """
        settings = Extraction._settings(system_prompt, schema)
        return llm.query(user_prompt=Extraction._prompt(text), **settings).parsed

    @staticmethod
    async def extract_async(
        llm: "BaseLLM", system_prompt: str, text: str, schema: type[Model]
    ) -> Model:
        """``extract``, on the LLM's async client."""
        settings = Extraction._settings(system_prompt, schema)
        response = await llm.query_async(
            user_prompt=Extraction._prompt(text), **settings
        )
        return response.parsed

    @staticmethod
    def extract_many(
        llm: "BaseLLM",
        system_prompt: str,
        texts: Iterable[str],
        schema: type[Model],
        *,
        max_concurrency: int = 4,
    ) -> list[Model]:
        """``schema`` filled in from each of ``texts``, in their order, by ``llm.query_many``.

        At most ``max_concurrency`` calls run at once. Every text is tried;
        if any fails, ``QueryManyError`` holds the responses that succeeded,
        each with its object in ``parsed``, and why the others failed. A blank
        text raises ``ValueError`` before anything is sent.
        """
        settings = Extraction._settings(system_prompt, schema)
        responses = llm.query_many(
            Extraction._prompts(texts), max_concurrency=max_concurrency, **settings
        )
        return [response.parsed for response in responses]

    @staticmethod
    async def extract_many_async(
        llm: "BaseLLM",
        system_prompt: str,
        texts: Iterable[str],
        schema: type[Model],
        *,
        max_concurrency: int = 4,
    ) -> list[Model]:
        """``extract_many``, on the LLM's async client."""
        settings = Extraction._settings(system_prompt, schema)
        responses = await llm.query_many_async(
            Extraction._prompts(texts), max_concurrency=max_concurrency, **settings
        )
        return [response.parsed for response in responses]

    @staticmethod
    def extract_batch(
        llm: "BaseLLM",
        system_prompt: str,
        texts: Iterable[str],
        schema: type[Model],
        *,
        poll_interval: float = 30.0,
        max_wait: float | None = None,
    ) -> list[Model]:
        """``schema`` filled in from each of ``texts``, in their order, by ``llm.batch``.

        Blocks until the provider's job is done, which may take hours; see
        ``BaseLLM.batch`` for ``poll_interval`` and ``max_wait``. If any text
        fails, ``BatchError`` holds the responses that succeeded, each with
        its object in ``parsed``. A blank text raises ``ValueError`` before
        anything is sent, and a provider without a batch API
        ``NotImplementedError``.
        """
        settings = Extraction._settings(system_prompt, schema)
        responses = llm.batch(
            Extraction._prompts(texts),
            poll_interval=poll_interval,
            max_wait=max_wait,
            **settings,
        )
        return [response.parsed for response in responses]

    @staticmethod
    async def extract_batch_async(
        llm: "BaseLLM",
        system_prompt: str,
        texts: Iterable[str],
        schema: type[Model],
        *,
        poll_interval: float = 30.0,
        max_wait: float | None = None,
    ) -> list[Model]:
        """``extract_batch``, on the LLM's async client."""
        settings = Extraction._settings(system_prompt, schema)
        responses = await llm.batch_async(
            Extraction._prompts(texts),
            poll_interval=poll_interval,
            max_wait=max_wait,
            **settings,
        )
        return [response.parsed for response in responses]

    @staticmethod
    def _settings(system_prompt: str, schema: type[BaseModel]) -> dict[str, Any]:
        """The settings every call shares; raises ``TypeError`` unless ``schema`` is a Pydantic class."""
        if not (isinstance(schema, type) and issubclass(schema, BaseModel)):
            raise TypeError(f"schema must be a Pydantic model class, got {schema!r}")
        # Without tools the model has to answer, so ``parsed`` is never None.
        return {
            "system_prompt": SystemPrompt(text=system_prompt),
            "output_schema": schema,
            "tools": None,
        }

    @staticmethod
    def _prompts(texts: Iterable[str]) -> list[UserPrompt]:
        """The user prompt of each text; raises for a single string, or a blank text."""
        if isinstance(texts, str):
            raise TypeError("texts must be a list of texts, not a single text")
        texts = list(texts)
        blank = [str(index) for index, text in enumerate(texts) if not text.strip()]
        if blank:
            raise ValueError(
                f"there is no text to extract from at position {', '.join(blank)}"
            )
        return [Extraction._prompt(text) for text in texts]

    @staticmethod
    def _prompt(text: str) -> UserPrompt:
        """The user prompt: the text, and what the answer must hold."""
        if not text.strip():
            raise ValueError("there is no text to extract from")
        return UserPrompt(
            text=f"Text:\n{text}\n\n"
            "Answer with one JSON object with every field of its schema (an empty "
            "value when the text has nothing for a field), and nothing else."
        )
