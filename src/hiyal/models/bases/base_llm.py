import asyncio
from abc import ABC, abstractmethod
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, ClassVar
from .async_llm_stream import AsyncLLMStream
from .batch import BatchItem, BatchJob, BatchStore
from .config_resolver import ConfigResolver
from .llm_stream import LLMStream
from .output_schema import OutputSchema
from .transport import ConnectionOptions, FileStore, Transport
from .translator import Translator
from ..schemas import (
    BatchError,
    LLMConfig,
    LLMResponse,
    Provider,
    ProviderInfo,
    QueryManyError,
    ResponseError,
    StructuredOutputError,
)
from ...prompts import UserPrompt
from ...prompts.media import Media, as_media
from ...utility import Checks


@dataclass(frozen=True)
class _PreparedCall:
    """Everything one query needs before it is sent."""

    config: LLMConfig
    request: dict[str, Any]
    connection: ConnectionOptions


class BaseLLM(ABC):
    """Base class for provider-backed language models.

    ``BaseLLM`` orchestrates a query and delegates the work to three helpers:

    - ``resolver`` (``ConfigResolver``, shared by all providers) merges
      constructor and per-call settings into validated ``LLMConfig`` objects.
    - ``translator`` (one ``Translator`` per provider) turns a config into SDK
      arguments and SDK output back into ``LLMResponse`` objects and events.
    - ``transport`` (one ``Transport`` per provider) owns the SDK client,
      sends requests, applies per-call connection settings and exposes the
      provider's Files API and batch API, if any.

    A provider subclass declares the class attributes below and implements
    ``_create_translator`` and ``_create_transport``.

    **Class attributes**

    - ``provider``: the ``Provider`` identifier, e.g. ``"openai"``.
    - ``display_name``: the provider's name as shown in error messages.
    - ``prompt_media``: which ``UserPrompt`` attachment kinds the provider
      accepts, out of ``"images"``, ``"audio"`` and ``"documents"``. Any other
      kind raises ``NotImplementedError`` instead of being dropped. The
      default, an empty set, means text only.
    - ``generation_adapter``: renames per-query settings between the provider
      SDK and ``LLMConfig``, as ``{"sdk_name": "config_name"}``. For example,
      ``{"system": "system_prompt"}`` lets callers pass ``system=...``; it is
      stored as ``system_prompt`` and sent as ``system`` again. Either
      direction may be written.
    - ``adapter``: the same renaming for client-level settings, accepted only
      when the client is created. Most providers leave it empty.

    **Configuration**

    If a value is set both in ``config`` and as a keyword argument, ``config``
    wins. Keywords that are not ``LLMConfig`` fields are kept as provider
    extras (``client_options`` on the client, ``others`` on a query). Each
    query starts from an independent copy of the client's settings.
    """

    provider: ClassVar[Provider]
    display_name: ClassVar[str]
    prompt_media: ClassVar[frozenset[str]] = frozenset()
    adapter: ClassVar[dict[str, str]] = {}
    generation_adapter: ClassVar[dict[str, str]] = {}

    def __init__(self, *, config: LLMConfig | None = None, **parameters: Any) -> None:
        """Build the client's default config, then the provider's translator and transport."""
        self.info = self._provider_info()
        self.resolver = ConfigResolver(self.info)
        self.config = self.resolver.client_config(config, parameters)
        self.translator = self._create_translator()
        self.transport = self._create_transport()

    @classmethod
    def _provider_info(cls) -> ProviderInfo:
        """Collect the subclass's class attributes, raising if a required one is missing."""
        missing = [
            name for name in ("provider", "display_name") if not hasattr(cls, name)
        ]
        if missing:
            raise TypeError(f"{cls.__name__} must define {' and '.join(missing)}")
        return ProviderInfo(
            provider=cls.provider,
            display_name=cls.display_name,
            prompt_media=cls.prompt_media,
            adapter=cls.adapter,
            generation_adapter=cls.generation_adapter,
        )

    @abstractmethod
    def _create_translator(self) -> Translator:
        """Build this provider's translator from ``self.info``."""

    @abstractmethod
    def _create_transport(self) -> Transport:
        """Build this provider's transport from ``self.config`` and ``self.info``."""

    @property
    def client(self) -> Any:
        """The provider SDK client owned by the transport."""
        return self.transport.client

    # Queries ---------------------------------------------------------------

    def query(
        self, *, config: LLMConfig | None = None, **parameters: Any
    ) -> LLMResponse:
        """Send one blocking request and return the parsed response.

        With ``output_schema=Person``, a Pydantic class, the answer comes back
        as a ``Person`` in the response's ``parsed``. An answer that does not
        fit raises ``StructuredOutputError``, which holds the response.
        """
        call = self._prepare(
            config, parameters, asynchronous=False, alternative="query_async"
        )
        return self._send(call)

    def _send(self, call: _PreparedCall) -> LLMResponse:
        """Send a prepared call and parse its response."""
        created_at, started = datetime.now(timezone.utc), perf_counter()
        raw = self.transport.send(
            call.request, stream=False, connection=call.connection
        )
        return self._parse(raw, call, created_at=created_at, started=started)

    async def query_async(
        self, *, config: LLMConfig | None = None, **parameters: Any
    ) -> LLMResponse:
        """Send one request on an async client and return the parsed response."""
        call = self._prepare(config, parameters, asynchronous=True, alternative="query")
        return await self._send_async(call)

    async def _send_async(self, call: _PreparedCall) -> LLMResponse:
        """Async version of ``_send``."""
        created_at, started = datetime.now(timezone.utc), perf_counter()
        raw = await self.transport.send_async(
            call.request, stream=False, connection=call.connection
        )
        return self._parse(raw, call, created_at=created_at, started=started)

    def query_stream(
        self, *, config: LLMConfig | None = None, **parameters: Any
    ) -> LLMStream:
        """Start a blocking streaming request and return a stream of normalized events."""
        call = self._prepare(
            config, parameters, asynchronous=False, alternative="query_stream_async"
        )
        self._require_free_text(call)
        accumulator = self.translator.stream_accumulator(call.config)
        raw = self.transport.send(call.request, stream=True, connection=call.connection)
        return LLMStream(
            raw=raw, event_adapter=accumulator.adapt, finalizer=accumulator.finalize
        )

    async def query_stream_async(
        self, *, config: LLMConfig | None = None, **parameters: Any
    ) -> AsyncLLMStream:
        """Start an async streaming request and return a stream of normalized events."""
        call = self._prepare(
            config, parameters, asynchronous=True, alternative="query_stream"
        )
        self._require_free_text(call)
        accumulator = self.translator.stream_accumulator(call.config)
        raw = await self.transport.send_async(
            call.request, stream=True, connection=call.connection
        )
        return AsyncLLMStream(
            raw=raw, event_adapter=accumulator.adapt, finalizer=accumulator.finalize
        )

    def _prepare(
        self,
        config: LLMConfig | None,
        parameters: dict[str, Any],
        *,
        asynchronous: bool,
        alternative: str,
    ) -> _PreparedCall:
        """Check the call mode, resolve and validate the config, and build the request."""
        self._require_mode(asynchronous=asynchronous, alternative=alternative)
        resolved = self.resolver.call_config(self.config, config, parameters)
        self.translator.validate(resolved)
        return _PreparedCall(
            config=resolved,
            request=self.translator.build_request(resolved),
            connection=self.transport.connection_overrides(resolved),
        )

    def _parse(
        self, raw: Any, call: _PreparedCall, *, created_at: datetime, started: float
    ) -> LLMResponse:
        """Hand the raw SDK response to the translator with the client-side timing."""
        response = self.translator.parse_response(
            raw,
            model=call.config.model,
            created_at=created_at,
            elapsed_seconds=perf_counter() - started,
        )
        return self._with_parsed(response, call)

    @staticmethod
    def _with_parsed(response: LLMResponse, call: _PreparedCall) -> LLMResponse:
        """``response`` with ``parsed`` filled in when the call has an ``output_schema``."""
        if call.config.output_schema is not None:
            response.parsed = OutputSchema(call.config.output_schema).parse(response)
        return response

    @staticmethod
    def _require_free_text(call: _PreparedCall) -> None:
        """Raise when a streamed call has an ``output_schema``: half an object cannot be checked."""
        if call.config.output_schema is not None:
            raise NotImplementedError(
                "streaming does not support output_schema; use query, or pass output_schema=None"
            )

    def _require_mode(self, *, asynchronous: bool, alternative: str) -> None:
        """Raise when a sync method is used on an async-only client, or the reverse."""
        if not self.transport.supports(asynchronous=asynchronous):
            mode = "asynchronous" if self.config.asynchronous else "synchronous"
            raise TypeError(f"this client is {mode}; use {alternative}")

    # Many queries at once --------------------------------------------------

    def query_many(
        self,
        prompts: Iterable[str | UserPrompt],
        *,
        config: LLMConfig | None = None,
        max_concurrency: int = 4,
        **parameters: Any,
    ) -> list[LLMResponse]:
        """Send one ``query`` per prompt, several at a time, and return the responses.

        Returns one response per prompt, in the same order. ``config`` and the
        keywords are the settings ``query`` takes; they apply to every prompt.
        At most ``max_concurrency`` queries run at once; raise it to go
        faster, lower it when the provider answers with rate-limit errors.

        These are ordinary queries, so they work with every provider and the
        answers come right away. For many prompts that can wait, ``batch``
        uses the provider's batch API instead.

        Every prompt is tried. Raises ``QueryManyError`` if any failed; it
        carries the responses that succeeded.
        """
        Checks.positive_int(max_concurrency, "max_concurrency")
        self._require_mode(asynchronous=False, alternative="query_many_async")
        calls = self._prepare_many(
            prompts,
            config,
            parameters,
            asynchronous=False,
            alternative="query_many_async",
        )

        def attempt(call: _PreparedCall) -> LLMResponse | Exception:
            try:
                return self._send(call)
            except Exception as error:
                return error

        executor = ThreadPoolExecutor(max_workers=max_concurrency)
        try:
            outcomes = list(executor.map(attempt, calls))
        finally:
            # On Ctrl-C, start no more queries and do not wait for the running ones.
            executor.shutdown(wait=False, cancel_futures=True)
        return self._collect_many(outcomes)

    async def query_many_async(
        self,
        prompts: Iterable[str | UserPrompt],
        *,
        config: LLMConfig | None = None,
        max_concurrency: int = 4,
        **parameters: Any,
    ) -> list[LLMResponse]:
        """Async version of ``query_many``; cancelling the task cancels the running queries."""
        Checks.positive_int(max_concurrency, "max_concurrency")
        self._require_mode(asynchronous=True, alternative="query_many")
        calls = self._prepare_many(
            prompts, config, parameters, asynchronous=True, alternative="query_many"
        )
        free = asyncio.Semaphore(max_concurrency)

        async def attempt(call: _PreparedCall) -> LLMResponse | Exception:
            async with free:
                try:
                    return await self._send_async(call)
                except Exception as error:
                    return error

        return self._collect_many(await asyncio.gather(*map(attempt, calls)))

    @staticmethod
    def _collect_many(outcomes: list[LLMResponse | Exception]) -> list[LLMResponse]:
        """The responses, raising ``QueryManyError`` if any outcome is an exception."""
        errors = {
            index: outcome
            for index, outcome in enumerate(outcomes)
            if isinstance(outcome, Exception)
        }
        responses = [
            None if isinstance(outcome, Exception) else outcome for outcome in outcomes
        ]
        if not errors:
            return [response for response in responses if response is not None]
        first = min(errors)
        raise QueryManyError(
            f"{len(errors)} of {len(outcomes)} prompts failed; "
            f"prompt {first}: {type(errors[first]).__name__}: {errors[first]}",
            responses=responses,
            errors=errors,
        ) from errors[first]

    # Batches ---------------------------------------------------------------

    def batch(
        self,
        prompts: Iterable[str | UserPrompt],
        *,
        config: LLMConfig | None = None,
        poll_interval: float = 30.0,
        max_wait: float | None = None,
        **parameters: Any,
    ) -> list[LLMResponse]:
        """Send ``prompts`` as one job through the provider's batch API and wait for the responses.

        Returns one response per prompt, in the same order. ``config`` and the
        keywords are the settings ``query`` takes; they apply to every prompt.
        A batch is meant for work that is not urgent: the provider may take
        hours, and this call blocks until the job is done.

        The job is checked every ``poll_interval`` seconds. ``max_wait`` limits
        the whole wait, in seconds; ``timeout`` still limits a single HTTP
        request, as in ``query``. A lost connection does not end the wait: the
        job is checked again later. When the wait does end early, by
        ``max_wait`` (``TimeoutError``), Ctrl-C or a lasting error, the job is
        cancelled.

        Raises ``BatchError`` if any prompt failed; it carries the responses
        that succeeded. Raises ``NotImplementedError`` when the provider has
        no batch API.
        """
        store = self._batches(asynchronous=False, alternative="batch_async")
        store.validate_wait(poll_interval, max_wait)
        calls = self._prepare_many(
            prompts, config, parameters, asynchronous=False, alternative="batch_async"
        )
        if not calls:
            return []
        created_at = datetime.now(timezone.utc)
        job, items = store.run(
            [call.request for call in calls],
            connection=calls[0].connection,
            poll_interval=poll_interval,
            max_wait=max_wait,
        )
        return self._collect_batch(job, items, calls, created_at=created_at)

    async def batch_async(
        self,
        prompts: Iterable[str | UserPrompt],
        *,
        config: LLMConfig | None = None,
        poll_interval: float = 30.0,
        max_wait: float | None = None,
        **parameters: Any,
    ) -> list[LLMResponse]:
        """Async version of ``batch``; cancelling the task cancels the job too."""
        store = self._batches(asynchronous=True, alternative="batch")
        store.validate_wait(poll_interval, max_wait)
        calls = self._prepare_many(
            prompts, config, parameters, asynchronous=True, alternative="batch"
        )
        if not calls:
            return []
        created_at = datetime.now(timezone.utc)
        job, items = await store.run_async(
            [call.request for call in calls],
            connection=calls[0].connection,
            poll_interval=poll_interval,
            max_wait=max_wait,
        )
        return self._collect_batch(job, items, calls, created_at=created_at)

    def _batches(self, *, asynchronous: bool, alternative: str) -> BatchStore:
        """The provider's batch API, raising when it has none or the mode is wrong."""
        batches = self.transport.batches
        if batches is None:
            raise NotImplementedError(f"{self.display_name} has no batch API in Hiyal")
        self._require_mode(asynchronous=asynchronous, alternative=alternative)
        return batches

    def _prepare_many(
        self,
        prompts: Iterable[str | UserPrompt],
        config: LLMConfig | None,
        parameters: dict[str, Any],
        *,
        asynchronous: bool,
        alternative: str,
    ) -> list[_PreparedCall]:
        """Prepare each prompt exactly as ``query`` would."""
        if isinstance(prompts, (str, UserPrompt)):
            raise TypeError("prompts must be a list of prompts, not a single prompt")
        if "user_prompt" in parameters or (
            isinstance(config, LLMConfig) and "user_prompt" in config.model_fields_set
        ):
            raise ValueError("pass the prompts as prompts, not as user_prompt")
        return [
            self._prepare(
                config,
                {**parameters, "user_prompt": prompt},
                asynchronous=asynchronous,
                alternative=alternative,
            )
            for prompt in prompts
        ]

    def _collect_batch(
        self,
        job: BatchJob,
        items: list[BatchItem],
        calls: list[_PreparedCall],
        *,
        created_at: datetime,
    ) -> list[LLMResponse]:
        """Parse the items into prompt order, raising ``BatchError`` if any is missing or failed."""
        responses: list[LLMResponse | None] = [None] * len(calls)
        missing = job.error or ResponseError(
            message="the provider returned no result for this prompt"
        )
        errors: dict[int, ResponseError | StructuredOutputError] = dict.fromkeys(
            range(len(calls)), missing
        )
        for index, raw in items:
            if isinstance(raw, ResponseError):
                errors[index] = raw
                continue
            try:
                # No elapsed time: providers do not report it per prompt.
                response = self.translator.parse_response(
                    raw, model=calls[index].config.model, created_at=created_at
                )
                responses[index] = self._with_parsed(response, calls[index])
            except StructuredOutputError as error:
                errors[index] = error
            except Exception as error:
                # One unreadable response must not lose the others.
                errors[index] = ResponseError(
                    code="unreadable_response",
                    message=f"{type(error).__name__}: {error}",
                )
            else:
                del errors[index]
        if not errors:
            return [response for response in responses if response is not None]
        if job.error is not None:
            message = (
                f"batch job {job.id_} failed: {job.error.message or job.error.code}"
            )
        else:
            first = min(errors)
            reason = errors[first]
            if isinstance(reason, ResponseError):
                reason = reason.message or reason.code
            message = (
                f"{len(errors)} of {len(calls)} prompts failed in batch job {job.id_}; "
                f"prompt {first}: {reason}"
            )
        raise BatchError(message, job_id=job.id_, responses=responses, errors=errors)

    # Files API -------------------------------------------------------------

    def upload_file(
        self,
        file: str | Path | bytes | Media,
        mime_type: str | None = None,
        *,
        filename: str | None = None,
    ) -> Media:
        """Upload a file to the provider's Files API.

        Returns an ``Image``, ``Audio`` or ``Document`` (chosen by MIME type)
        that references the upload; put it in a ``UserPrompt`` to reuse the
        file across requests without resending it. Raises when the provider
        has no Files API.
        """
        source = as_media(file, mime_type, filename)
        files = self._files(asynchronous=False, alternative="upload_file_async")
        return files.to_media(files.wait_until_ready(files.upload(source)), source)

    async def upload_file_async(
        self,
        file: str | Path | bytes | Media,
        mime_type: str | None = None,
        *,
        filename: str | None = None,
    ) -> Media:
        """Async version of ``upload_file``."""
        source = as_media(file, mime_type, filename)
        files = self._files(asynchronous=True, alternative="upload_file")
        raw = await files.upload_async(source)
        return files.to_media(await files.wait_until_ready_async(raw), source)

    def delete_file(self, file: Media | str) -> None:
        """Delete an uploaded file, given the media ``upload_file`` returned or its ID."""
        self._files(asynchronous=False, alternative="delete_file_async").delete(file)

    async def delete_file_async(self, file: Media | str) -> None:
        """Async version of ``delete_file``."""
        await self._files(asynchronous=True, alternative="delete_file").delete_async(
            file
        )

    def _files(self, *, asynchronous: bool, alternative: str) -> FileStore:
        """The provider's Files API, raising when it has none or the mode is wrong."""
        files = self.transport.files
        if files is None:
            raise NotImplementedError(
                f"{self.display_name} has no Files API in Hiyal; pass the file in UserPrompt instead"
            )
        self._require_mode(asynchronous=asynchronous, alternative=alternative)
        return files
