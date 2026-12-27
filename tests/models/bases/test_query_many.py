import asyncio
import threading
import time

import pytest

from hiyal.models import AnthropicLLM, DeepSeekLLM, GeminiLLM, OllamaLLM, OpenAILLM, QueryManyError
from hiyal.models.schemas import LLMConfig
from hiyal.prompts import UserPrompt

from tests.support import (
    HTTP, anthropic_message, chat_completion, gemini_response, make_llm, ollama_chat, openai_message,
    openai_response, run,
)

from .fakes import fake_llm


class Provider:
    """Stands in for the transport: answers ``raw-<prompt>`` and tracks how many calls overlap."""

    def __init__(self, llm, monkeypatch, *, delays=None, failures=None):
        self.delays, self.failures = delays or {}, failures or {}
        self.started, self.running, self.most, self.lock = [], 0, 0, threading.Lock()
        monkeypatch.setattr(llm.transport, "send", self.send)
        monkeypatch.setattr(llm.transport, "send_async", self.send_async)

    def _enter(self, request):
        prompt = request["messages"][-1]["content"]
        with self.lock:
            self.started.append(prompt)
            self.running += 1
            self.most = max(self.most, self.running)
        return prompt

    def _leave(self, prompt):
        with self.lock:
            self.running -= 1
        if prompt in self.failures:
            raise self.failures[prompt]
        return f"raw-{prompt}"

    def send(self, request, *, stream, connection):
        prompt = self._enter(request)
        time.sleep(self.delays.get(prompt, 0.005))
        return self._leave(prompt)

    async def send_async(self, request, *, stream, connection):
        prompt = self._enter(request)
        try:
            await asyncio.sleep(self.delays.get(prompt, 0.005))
        except asyncio.CancelledError:
            self.running -= 1
            raise
        return self._leave(prompt)


@pytest.fixture(params=["sync", "async"])
def many(request):
    asynchronous = request.param == "async"

    def call(llm, prompts, **settings):
        return run(llm.query_many_async(prompts, **settings)) if asynchronous else llm.query_many(prompts, **settings)
    call.asynchronous = asynchronous
    call.make = lambda **client: fake_llm(asynchronous=asynchronous, **client)
    return call


def test_answers_come_back_in_prompt_order(many, monkeypatch):
    llm, _ = many.make()
    Provider(llm, monkeypatch, delays={"a": 0.05})  # the first prompt finishes last
    results = many(llm, ["a", "b", "c"])
    assert [r["raw"] for r in results] == ["raw-a", "raw-b", "raw-c"]
    # Unlike a batch, each answer has its own time.
    assert results[0]["elapsed"] > results[1]["elapsed"]


@pytest.mark.parametrize("settings, most", [({}, 4), ({"max_concurrency": 1}, 1), ({"max_concurrency": 7}, 7)])
def test_no_more_than_max_concurrency_run_at_once(many, monkeypatch, settings, most):
    llm, _ = many.make()
    provider = Provider(llm, monkeypatch, delays={str(i): 0.03 for i in range(12)})
    many(llm, [str(i) for i in range(12)], **settings)
    assert provider.most == most and len(provider.started) == 12


def test_each_query_is_what_query_sends(many):
    llm, log = many.make(system_prompt="sys")
    many(llm, (p for p in ("a", UserPrompt(text="b"))), max_tokens=7, timeout=5, max_concurrency=1)
    single, expected = fake_llm(system_prompt="sys")
    for prompt in ("a", "b"):
        single.query(user_prompt=prompt, max_tokens=7, timeout=5)
    assert log == expected


def test_a_failed_prompt_keeps_the_others(many, monkeypatch):
    llm, _ = many.make()
    down, bad = ConnectionError("down"), ValueError("bad")
    provider = Provider(llm, monkeypatch, failures={"b": down, "c": bad})
    with pytest.raises(QueryManyError, match="^2 of 4 prompts failed; prompt 1: ConnectionError: down$") as caught:
        many(llm, ["a", "b", "c", "d"], max_concurrency=1)
    error = caught.value
    assert [r and r["raw"] for r in error.responses] == ["raw-a", None, None, "raw-d"]
    assert error.errors == {1: down, 2: bad} and error.__cause__ is down
    assert len(provider.started) == 4


@pytest.mark.parametrize("prompts, settings, error, match", [
    ("one prompt", {}, TypeError, "list of prompts"),
    (["a"], {"user_prompt": "b"}, ValueError, "not as user_prompt"),
    (["a"], {"config": LLMConfig(user_prompt="b")}, ValueError, "not as user_prompt"),
    (["a"], {"temperature": -1}, ValueError, "temperature"),
    (["a"], {"max_concurrency": 0}, ValueError, "max_concurrency"),
    (["a"], {"max_concurrency": None}, (TypeError, ValueError), "max_concurrency"),
])
def test_invalid_calls_fail_before_anything_is_sent(many, prompts, settings, error, match):
    llm, log = many.make()
    with pytest.raises(error, match=match):
        many(llm, prompts, **settings)
    assert log == []


def test_no_prompts_sends_nothing(many):
    llm, log = many.make()
    assert many(llm, []) == [] and log == []


def test_the_mode_must_match_the_client():
    with pytest.raises(TypeError, match="use query_many_async"):
        fake_llm(asynchronous=True)[0].query_many([])
    with pytest.raises(TypeError, match="use query_many$"):
        run(fake_llm()[0].query_many_async([]))


def test_ctrl_c_starts_no_more_queries(monkeypatch):
    llm, _ = fake_llm()
    provider = Provider(llm, monkeypatch, failures={"a": KeyboardInterrupt()})
    with pytest.raises(KeyboardInterrupt):
        llm.query_many([*"abcdefghijklmnopqrstuvwxyz"], max_concurrency=1)
    time.sleep(0.05)
    assert len(provider.started) < 26


def test_cancelling_the_task_cancels_the_queries(monkeypatch):
    llm, _ = fake_llm(asynchronous=True)
    provider = Provider(llm, monkeypatch, delays={p: 60 for p in "abc"})

    async def scenario():
        task = asyncio.create_task(llm.query_many_async(["a", "b", "c"], max_concurrency=2))
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    run(scenario())
    assert provider.started == ["a", "b"] and provider.running == 0


@pytest.mark.parametrize("cls, payload", [
    (OpenAILLM, openai_response([openai_message("Hello.")])), (AnthropicLLM, anthropic_message()),
    (DeepSeekLLM, chat_completion()), (GeminiLLM, gemini_response()),
    (OllamaLLM, ollama_chat({"role": "assistant", "content": "Hello."})),
])
def test_works_with_every_provider(many, cls, payload):
    llm, requests = make_llm(cls, lambda request: HTTP[cls].Response(200, json=payload), asynchronous=many.asynchronous)
    assert [r.text for r in many(llm, ["a"] * 6)] == ["Hello."] * 6 and len(requests) == 6
