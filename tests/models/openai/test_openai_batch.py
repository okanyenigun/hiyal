import json

import httpx2
import openai
import pytest

from hiyal.models import BatchError, OpenAILLM
from hiyal.prompts import Audio, Image, UserPrompt

from tests.support import auth, body, chat_completion, make_llm, openai_message, openai_response, run

JOB = "batch_1"
AUDIO = UserPrompt(text="Listen", audio=[Audio(data=b"x", mime_type="audio/wav")])


def job(status="completed", **fields):
    return {"id": JOB, "object": "batch", "endpoint": "/v1/responses", "completion_window": "24h",
            "created_at": 1798205093, "input_file_id": "in", "status": status, **fields}


def line(index, payload, status=200):
    return {"id": f"batch_req_{index}", "custom_id": str(index), "error": None,
            "response": {"status_code": status, "request_id": "r", "body": payload}}


def good(index, text):
    return line(index, openai_response([openai_message(text)]))


def bad(index, status=400, code="integer_below_min_value", message="too small"):
    return line(index, {"error": {"message": message, "type": "invalid_request_error", "param": None, "code": code}},
                status)


class API:
    """OpenAI's files and batches endpoints; ``checks`` and ``reads`` are problems met first."""

    def __init__(self, output=(), errors=(), *, final=None, checks=(), reads=(), create=200, delete=200):
        self.files = {name: lines for name, lines in (("out", output), ("err", errors)) if lines}
        self.final = final or job(output_file_id="out" if output else None, error_file_id="err" if errors else None)
        self.checks, self.reads, self.create, self.delete = list(checks), list(reads), create, delete
        self.calls, self.uploaded = [], None

    def __call__(self, request):
        path = request.url.path.removeprefix("/v1/")
        self.calls.append(f"{request.method} {path}")
        if self.calls[-1] == "POST files":
            self.uploaded = request.read()
            return self._answer({"id": "in", "object": "file", "bytes": 1, "created_at": 1, "filename": "batch.jsonl",
                                 "purpose": "batch", "status": "processed"})
        if self.calls[-1] == "POST batches":
            return self._answer(job("validating"), self.create)
        if self.calls[-1] == f"GET batches/{JOB}":
            return self._problem(self.checks) or self._answer(self.final)
        if path.endswith("/content"):
            lines = self.files[path.split("/")[1]]
            text = "\n".join(json.dumps(entry, ensure_ascii=False) for entry in lines) + "\n"
            return self._problem(self.reads) or httpx2.Response(200, content=text.encode())
        if request.method == "DELETE":
            return self._answer({"id": path.split("/")[1], "object": "file", "deleted": True}, self.delete)
        return self._answer(job("cancelling"))

    def _problem(self, problems):
        problem = problems.pop(0) if problems else None
        if isinstance(problem, Exception):
            raise problem
        if isinstance(problem, int):
            return self._answer({}, problem)
        return problem and self._answer(problem)

    @staticmethod
    def _answer(payload, status=200):
        return httpx2.Response(status, json=payload if status < 400 else {"error": {"message": "no"}})

    @property
    def lines(self):
        """The uploaded JSONL, out of its multipart form."""
        return [json.loads(row) for row in self.uploaded.split(b"\n") if row.startswith(b'{"custom_id"')]


@pytest.fixture(params=["sync", "async"])
def start(request):
    asynchronous = request.param == "async"

    def build(api, **settings):
        llm, requests = make_llm(OpenAILLM, api, asynchronous=asynchronous, **settings)

        def batch(prompts, **call):
            call.setdefault("poll_interval", 0.001)
            return run(llm.batch_async(prompts, **call)) if asynchronous else llm.batch(prompts, **call)
        return batch, requests
    return build


def test_a_whole_job(start):
    api = API([good(1, "beta"), good(0, "alpha")], checks=[job("validating"), job("finalizing")])
    batch, requests = start(api)
    results = batch(["a", "b"])
    assert [r.text for r in results] == ["alpha", "beta"]
    assert results[0].provider == "openai" and results[0].usage.total_tokens == 15
    check = f"GET batches/{JOB}"
    assert api.calls == ["POST files", "POST batches", check, check, check, "GET files/out/content",
                         "DELETE files/in", "DELETE files/out"]
    created = body(requests[1])
    assert created == {"input_file_id": "in", "endpoint": "/v1/responses", "completion_window": "24h",
                       "output_expires_after": {"anchor": "created_at", "seconds": 2592000}}
    assert b'name="purpose"\r\n\r\nbatch' in api.uploaded


@pytest.mark.parametrize("prompts, url, payload", [
    (["Hi", UserPrompt(text="Look", images=[Image(data=b"x", mime_type="image/png")])], "/v1/responses",
     openai_response([openai_message("ok")])),
    ([AUDIO, AUDIO], "/v1/chat/completions", chat_completion()),
])
def test_each_line_is_what_query_sends(start, prompts, url, payload):
    def add(a: int) -> int:
        """Add one.

        Args:
            a: The number.
        """
        return a + 1

    settings = {"max_output_tokens": 99, "system_prompt": "Be brief.", "extra_body": {"new_field": 1}}
    if AUDIO not in prompts:  # audio prompts cannot take tools yet
        settings |= {"tools": [add], "tool_choice": "required"}
    api = API([line(0, payload), line(1, payload)])
    batch, requests = start(api)
    results = batch(prompts, **settings)
    assert len(results) == 2 and body(requests[1])["endpoint"] == url
    assert [(r["custom_id"], r["method"], r["url"]) for r in api.lines] == [("0", "POST", url), ("1", "POST", url)]

    single, queries = make_llm(OpenAILLM, lambda request: httpx2.Response(200, json=payload))
    for prompt in prompts:
        single.query(user_prompt=prompt, **settings)
    expected = [body(q) for q in queries]
    assert all(e.pop("stream") is False for e in expected)
    assert [r["body"] for r in api.lines] == expected


def test_mixed_endpoints_raise_before_sending(start):
    batch, requests = start(API())
    with pytest.raises(ValueError, match="two batches"):
        batch(["Hi", AUDIO])
    assert requests == []


def test_headers_and_connection_settings_go_on_the_calls(start):
    api = API([good(0, "a")])
    batch, requests = start(api)
    batch(["a"], api_key="other", extra_headers={"x-mine": "1"})
    assert {auth(r) for r in requests} == {"other"}
    assert requests[1].headers["x-mine"] == "1" and "extra_headers" not in api.lines[0]["body"]


def test_failed_items_keep_the_others(start):
    expired = {"id": "x", "custom_id": "3", "response": None,
               "error": {"code": "batch_expired", "message": "This request could not be executed in time."}}
    api = API([good(1, "beta")], [bad(0, 503, "server_is_overloaded", "busy"), bad(2), expired])
    batch, _ = start(api)
    with pytest.raises(BatchError, match=f"3 of 4 prompts failed in batch job {JOB}; prompt 0: busy") as caught:
        batch(["a", "b", "c", "d"])
    error = caught.value
    assert [r and r.text for r in error.responses] == [None, "beta", None, None]
    assert {i: (e.code, e.retryable) for i, e in error.errors.items()} == {
        0: ("server_is_overloaded", True), 2: ("integer_below_min_value", False), 3: ("batch_expired", None)}
    assert api.calls[-3:] == ["DELETE files/in", "DELETE files/out", "DELETE files/err"]


def test_text_may_contain_unicode_line_separators(start):
    batch, _ = start(API([good(0, "one\u2028two\u0085three")]))
    assert batch(["a"])[0].text == "one\u2028two\u0085three"


def test_a_refused_job_raises_with_the_reason(start):
    reasons = {"object": "list", "data": [
        {"code": "model_not_found", "line": 1, "message": "The model `m` has been deprecated", "param": "body.model"}]}
    api = API(final=job("failed", errors=reasons))
    batch, _ = start(api)
    with pytest.raises(BatchError, match=f"{JOB} failed: prompt 0: The model `m` has been deprecated") as caught:
        batch(["a", "b"])
    assert caught.value.errors[1].code == "model_not_found" and api.calls[-1] == "DELETE files/in"


def test_a_job_that_ends_without_results_raises(start):
    batch, _ = start(API(final=job("expired")))
    with pytest.raises(BatchError, match="the job ended as expired without results"):
        batch(["a"])


def test_a_cancelled_job_keeps_what_was_done(start):
    batch, _ = start(API(final=job("cancelled", output_file_id="out"), output=[good(0, "alpha")]))
    with pytest.raises(BatchError) as caught:
        batch(["a", "b"])
    assert caught.value.responses[0].text == "alpha" and "no result" in caught.value.errors[1].message


@pytest.mark.parametrize("problem", [httpx2.ConnectError("down"), httpx2.ReadTimeout("slow"), 429, 500, 503])
@pytest.mark.parametrize("call", ["checks", "reads"])
def test_temporary_problems_do_not_end_the_wait(start, call, problem):
    api = API([good(0, "a")], **{call: [problem]})
    batch, _ = start(api)
    assert batch(["a"])[0].text == "a" and f"POST batches/{JOB}/cancel" not in api.calls


def test_lasting_problems_cancel_the_job(start):
    api = API(checks=[401])
    batch, _ = start(api)
    with pytest.raises(openai.AuthenticationError) as caught:
        batch(["a"])
    assert api.calls[-1] == f"POST batches/{JOB}/cancel"
    assert caught.value.__notes__ == [f"Batch job {JOB} was cancelled."]


def test_the_upload_is_deleted_when_the_job_cannot_start(start):
    api = API(create=400)
    batch, _ = start(api)
    with pytest.raises(openai.BadRequestError):
        batch(["a"])
    assert api.calls == ["POST files", "POST batches", "DELETE files/in"]


def test_a_failed_clean_up_does_not_lose_the_results(start):
    batch, _ = start(API([good(0, "a")], delete=500))
    assert batch(["a"])[0].text == "a"
