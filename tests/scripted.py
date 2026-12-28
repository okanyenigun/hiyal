"""A scripted LLM, for testing what is built on top of the model layer."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel

from hiyal.models.bases import BaseLLM, OutputSchema, Transport, Translator
from hiyal.models.schemas import LLMConfig, LLMResponse

from .models.bases.fakes import FakeBatches


class ScriptedLLM(BaseLLM):
    """A real ``BaseLLM`` whose provider answers from a script and records the calls.

    An answer is a text, something to write as JSON, or ``(answer, status)``
    for a response that is not completed. Each call gets the next of
    ``answers``; with ``repeat``, the last one again when they run out.
    Override ``reply`` to answer from the prompt instead.

    The call is recorded and its answer chosen while the request is prepared,
    so both follow the order of the prompts even when several run at once.
    ``delay`` makes every answer take that many seconds. One client serves the
    sync and the async side, and has a batch API.

    - ``calls``: the ``system_prompt``, ``user_prompt`` and ``output_schema`` of each call.
    - ``modes``: ``"sync"`` or ``"async"``, for each call that was sent.
    - ``most_at_once``: the most calls that were waiting for an answer together.
    """

    provider = "openai"
    display_name = "Scripted"
    prompt_media = frozenset({"images", "audio", "documents"})

    def __init__(self, *answers: Any, repeat: bool = False, delay: float = 0) -> None:
        self.answers, self.repeat, self.delay = list(answers), repeat, delay
        self.calls: list[dict[str, Any]] = []
        self.modes: list[str] = []
        self.most_at_once = 0
        super().__init__(model="scripted")

    def reply(self, call: dict[str, Any]) -> Any:
        """The answer to ``call``, which is already in ``calls``."""
        if self.repeat:
            return self.answers[min(len(self.calls), len(self.answers)) - 1]
        return self.answers[len(self.calls) - 1]

    def systems(self) -> list[str]:
        return [call["system_prompt"].text for call in self.calls]

    def users(self) -> list[str]:
        return [call["user_prompt"].text for call in self.calls]

    def read(self, call: int = -1) -> str:
        """The text ``Extraction`` was given in a call, without what it adds around it."""
        return self.users()[call].removeprefix("Text:\n").rsplit("\n\nAnswer with one JSON object", 1)[0]

    def _create_translator(self) -> Translator:
        return _ScriptedTranslator(self.info, self._record)

    def _create_transport(self) -> Transport:
        return _ScriptedTransport(self)

    def _record(self, config: LLMConfig) -> tuple[str, str]:
        call = {name: getattr(config, name) for name in ("system_prompt", "user_prompt", "output_schema")}
        self.calls.append(call)
        answer = self.reply(call)
        answer, status = answer if isinstance(answer, tuple) else (answer, "completed")
        if isinstance(answer, BaseModel):
            answer = answer.model_dump_json()
        return (answer if isinstance(answer, str) else json.dumps(answer)), status


class _ScriptedTranslator(Translator):
    def __init__(self, info: Any, record: Callable[[LLMConfig], tuple[str, str]]) -> None:
        super().__init__(info)
        self.record = record

    def build_request(self, config: LLMConfig) -> dict[str, Any]:
        super().build_request(config)
        text, status = self.record(config)
        return {"text": text, "status": status}

    def apply_output_schema(self, params: dict[str, Any], schema: OutputSchema) -> None:
        """Nothing to send."""

    def parse_response(self, response: Any, **_: Any) -> LLMResponse:
        return LLMResponse(**response, messages=[], provider="openai", id_="scripted", model="scripted",
                           created_at=datetime(2026, 1, 1, tzinfo=timezone.utc))

    def stream_accumulator(self, config: LLMConfig) -> Any:
        raise NotImplementedError


class _ScriptedTransport(Transport):
    def __init__(self, llm: ScriptedLLM) -> None:
        self.llm, self.waiting, self.lock = llm, 0, threading.Lock()
        super().__init__(config=llm.config, info=llm.info)

    def create_client(self) -> Any:
        return object()

    def create_batches(self) -> _ScriptedBatches:
        return _ScriptedBatches(self)

    def supports(self, *, asynchronous: bool) -> bool:
        return True

    def _enter(self, mode: str) -> None:
        with self.lock:
            self.llm.modes.append(mode)
            self.waiting += 1
            self.llm.most_at_once = max(self.llm.most_at_once, self.waiting)

    def _leave(self) -> None:
        with self.lock:
            self.waiting -= 1

    def send(self, request: dict[str, Any], *, stream: bool, connection: Any) -> Any:
        self._enter("sync")
        try:
            time.sleep(self.llm.delay)
        finally:
            self._leave()
        return request

    async def send_async(self, request: dict[str, Any], *, stream: bool, connection: Any) -> Any:
        self._enter("async")
        try:
            await asyncio.sleep(self.llm.delay)
        finally:
            self._leave()
        return request


class _ScriptedBatches(FakeBatches):
    """Answers a job from the script; the last prompt's answer comes first."""

    def results(self, job: Any, *, connection: Any) -> list[Any]:
        self._record("results", connection)
        return list(enumerate(self.requests))[::-1]
