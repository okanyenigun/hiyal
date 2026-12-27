import json

import anthropic
import httpx2
import pytest

from hiyal.models import AnthropicLLM, BatchError
from hiyal.prompts import Image, UserPrompt

from tests.support import anthropic_message, auth, body, make_llm, run

JOB = "msgbatch_1"


def job(status="ended"):
    done = status == "ended"
    return {
        "id": JOB, "type": "message_batch", "processing_status": status,
        "request_counts": {"processing": 0, "succeeded": 0, "errored": 0, "canceled": 0, "expired": 0},
        "created_at": "2026-12-25T13:24:30Z", "expires_at": "2026-12-26T13:24:30Z",
        "ended_at": "2026-12-25T13:25:30Z" if done else None, "archived_at": None, "cancel_initiated_at": None,
        "results_url": f"https://api.anthropic.com/v1/messages/batches/{JOB}/results" if done else None,
    }


def good(index, text):
    return {"custom_id": str(index), "result": {
        "type": "succeeded", "message": anthropic_message([{"type": "text", "text": text}])}}


def errored(index, message="model: nope"):
    return {"custom_id": str(index), "result": {"type": "errored", "error": {
        "type": "error", "request_id": None, "error": {"type": "not_found_error", "message": message}}}}


def api(lines=(), *, checks=(), results=()):
    """Answer with ``lines``; ``checks`` and ``results`` are problems those calls meet first."""
    problems = {"check": list(checks), "results": list(results)}

    def respond(request):
        path = request.url.path
        kind = "results" if path.endswith("/results") else "check" if path.endswith(JOB) else "other"
        if problems.get(kind):
            problem = problems[kind].pop(0)
            if isinstance(problem, Exception):
                raise problem
            if isinstance(problem, int):
                return httpx2.Response(problem, json={"type": "error", "error": {"type": "x", "message": "no"}})
            return httpx2.Response(200, json=problem)
        if kind == "results":
            return httpx2.Response(200, text="".join(json.dumps(line) + "\n" for line in lines))
        return httpx2.Response(200, json=job("in_progress" if path.endswith("/batches") else "ended"))
    return respond


@pytest.fixture(params=["sync", "async"])
def start(request):
    """Build an LLM over ``respond``; returns ``(batch, requests)``."""
    asynchronous = request.param == "async"

    def build(respond, **settings):
        llm, requests = make_llm(AnthropicLLM, respond, asynchronous=asynchronous, **settings)

        def batch(prompts, **call):
            call.setdefault("poll_interval", 0.001)
            return run(llm.batch_async(prompts, **call)) if asynchronous else llm.batch(prompts, **call)
        return batch, requests
    return build


def calls(requests):
    return [r.url.path.rsplit("/", 1)[-1] for r in requests]


def test_responses_are_matched_by_custom_id(start):
    batch, requests = start(api([good(1, "beta"), good(0, "alpha")], checks=[job("in_progress")]))
    results = batch(["a", "b"])
    assert [r.text for r in results] == ["alpha", "beta"]
    assert results[0].provider == "anthropic" and results[0].usage.output_tokens == 7 and results[0].timing is None
    # The SDK's results() looks the job up once more to find the results' URL.
    assert calls(requests) == ["batches", JOB, JOB, JOB, "results"]


def test_each_request_is_what_query_sends(start):
    def add(a: int) -> int:
        """Add one.

        Args:
            a: The number.
        """
        return a + 1

    settings = {"max_output_tokens": 2048, "tools": [add], "tool_choice": "auto",
                "thinking_budget": 1024, "system_prompt": "Be brief.", "extra_body": {"new_field": 1}}
    prompts = ["Hi", UserPrompt(text="Look", images=[Image(data=b"x", mime_type="image/png")])]
    batch, requests = start(api([good(0, "a"), good(1, "b")]), model="claude-haiku-4-5")
    batch(prompts, **settings)
    sent = body(requests[0])["requests"]
    assert [r["custom_id"] for r in sent] == ["0", "1"]

    single, queries = make_llm(AnthropicLLM, lambda request: httpx2.Response(200, json=anthropic_message()),
                               model="claude-haiku-4-5")
    for prompt in prompts:
        single.query(user_prompt=prompt, **settings)
    expected = [body(q) for q in queries]
    assert all(e.pop("stream") is False for e in expected)
    assert [r["params"] for r in sent] == expected


def test_headers_and_connection_settings_go_on_the_calls(start):
    batch, requests = start(api([good(0, "a")]))
    batch(["a"], api_key="other", extra_headers={"anthropic-beta": "some-beta"})
    assert {auth(r) for r in requests} == {"other"}
    assert requests[0].headers["anthropic-beta"] == "some-beta"
    assert "extra_headers" not in body(requests[0])["requests"][0]["params"]


def test_workspace_id_belongs_on_the_client(start):
    batch, requests = start(api())
    with pytest.raises(ValueError, match="workspace_id"):
        batch(["a"], workspace_id="wrkspc_1")
    assert requests == []


def test_failed_items_keep_the_others(start):
    lines = [errored(1), good(0, "alpha")] + [
        {"custom_id": str(i), "result": {"type": kind}} for i, kind in ((2, "expired"), (3, "canceled"))]
    batch, _ = start(api(lines))
    with pytest.raises(BatchError, match=f"3 of 4 prompts failed in batch job {JOB}; prompt 1: model: nope") as caught:
        batch(["a", "b", "c", "d"])
    error = caught.value
    assert error.responses[0].text == "alpha" and error.responses[1:] == [None] * 3
    assert {i: e.code for i, e in error.errors.items()} == {1: "not_found_error", 2: "expired", 3: "canceled"}


@pytest.mark.parametrize("problem", [httpx2.ConnectError("down"), httpx2.ReadTimeout("slow"), 408, 429, 500, 529])
@pytest.mark.parametrize("call", ["checks", "results"])
def test_temporary_problems_do_not_end_the_wait(start, call, problem):
    batch, requests = start(api([good(0, "a")], **{call: [problem]}))
    assert batch(["a"])[0].text == "a" and "cancel" not in calls(requests)


@pytest.mark.parametrize("status", [401, 403, 404])
def test_lasting_problems_cancel_the_job(start, status):
    batch, requests = start(api(checks=[status]))
    with pytest.raises(anthropic.APIStatusError) as caught:
        batch(["a"])
    assert calls(requests) == ["batches", JOB, "cancel"]
    assert caught.value.__notes__ == [f"Batch job {JOB} was cancelled."]
