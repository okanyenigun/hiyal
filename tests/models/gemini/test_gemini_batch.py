import json

import httpx
import pytest
from pydantic import BaseModel, Field

from hiyal.models import BatchError, GeminiLLM
from hiyal.prompts import Image, UserPrompt

from tests.support import auth, body, gemini_response, make_llm, run

NAME = "batches/abc"


def item(index, text=None, *, error=None, metadata=True):
    payload = {"metadata": {"hiyal_index": str(index)}} if metadata else {}
    if text is not None:
        payload["response"] = gemini_response([{"text": text}])
    if error is not None:
        payload["error"] = error
    return payload


def job(state="BATCH_STATE_SUCCEEDED", items=None):
    metadata = {"@type": "type.googleapis.com/google.ai.generativelanguage.v1main.GenerateContentBatch",
                "name": NAME, "state": state, "createTime": "2026-12-20T21:00:51Z"}
    if items is not None:
        metadata["output"] = {"inlinedResponses": {"inlinedResponses": items}}
    return {"name": NAME, "metadata": metadata}


def api(*checks):
    """Answer each check with the next of ``checks``: a job, a status code, or an exception."""
    left = list(checks)

    def respond(request):
        if not request.url.path.endswith(NAME):
            return httpx.Response(200, json=job("BATCH_STATE_PENDING") if "batchGenerate" in request.url.path else {})
        answer = left.pop(0) if len(left) > 1 else left[0]
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, int):
            return httpx.Response(answer, json={"error": {"code": answer, "message": "no", "status": "X"}})
        return httpx.Response(200, json=answer)
    return respond


@pytest.fixture(params=["sync", "async"])
def batch(request):
    def call(llm, prompts, **settings):
        settings.setdefault("poll_interval", 0.001)
        if request.param == "sync":
            return llm.batch(prompts, **settings)
        return run(llm.batch_async(prompts, **settings))
    return call


def calls(requests):
    return [r.url.path.rsplit("/", 1)[-1].split(":")[-1] for r in requests]


def test_responses_are_matched_by_metadata(batch):
    done = job(items=[item(1, "beta"), item(0, "alpha")])
    llm, requests = make_llm(GeminiLLM, api(job("BATCH_STATE_PENDING"), job("BATCH_STATE_RUNNING"), done))
    results = batch(llm, ["a", "b"])
    assert [r.text for r in results] == ["alpha", "beta"]
    assert results[0].provider == "gemini" and results[0].usage.total_tokens == 7 and results[0].timing is None
    assert calls(requests) == ["batchGenerateContent", "abc", "abc", "abc"]


def test_each_request_is_what_query_sends(batch):
    def add(a: int) -> int:
        """Add one.

        Args:
            a: The number.
        """
        return a + 1

    settings = {"temperature": 0.2, "max_output_tokens": 9, "tools": [add], "tool_choice": "required",
                "thinking_budget": 5, "system_prompt": "Be brief."}
    prompts = ["Hi", UserPrompt(text="Look", images=[Image(data=b"x", mime_type="image/png")])]
    llm, requests = make_llm(GeminiLLM, api(job(items=[item(0, "a"), item(1, "b")])))
    batch(llm, prompts, **settings)
    sent = body(requests[0])["batch"]["inputConfig"]["requests"]["requests"]
    assert [r["metadata"] for r in sent] == [{"hiyal_index": "0"}, {"hiyal_index": "1"}]

    single, queries = make_llm(GeminiLLM, lambda request: httpx.Response(200, json=gemini_response()))
    for prompt in prompts:
        single.query(user_prompt=prompt, **settings)
    assert [r["request"] for r in sent] == [body(q) for q in queries]


def test_connection_settings_apply_to_every_call(batch):
    llm, requests = make_llm(GeminiLLM, api(job(items=[item(0, "a")])))
    batch(llm, ["a"], api_key="other")
    assert [auth(r) for r in requests] == ["other"] * 2


def test_a_failed_item_keeps_the_others(batch):
    items = [item(0, "alpha"), item(1, error={"code": 3, "message": "bad file"}), item(2)]
    llm, _ = make_llm(GeminiLLM, api(job(items=items)))
    with pytest.raises(BatchError, match="2 of 3 prompts failed in batch job batches/abc; prompt 1: bad file") as caught:
        batch(llm, ["a", "b", "c"])
    assert caught.value.responses[0].text == "alpha" and caught.value.errors[1].code == "3"
    assert "neither" in caught.value.errors[2].message


def test_items_without_metadata_fall_back_to_their_place(batch):
    llm, _ = make_llm(GeminiLLM, api(job(items=[item(0, "a", metadata=False), item(1, "b", metadata=False)])))
    assert [r.text for r in batch(llm, ["a", "b"])] == ["a", "b"]


@pytest.mark.parametrize("state", ["FAILED", "CANCELLED", "EXPIRED"])
def test_a_job_without_results_raises(batch, state):
    llm, _ = make_llm(GeminiLLM, api(job(f"BATCH_STATE_{state}")))
    with pytest.raises(BatchError, match=f"batches/abc failed: the job ended as JOB_STATE_{state} without results"):
        batch(llm, ["a"])


@pytest.mark.parametrize("problem", [httpx.ConnectError("down"), httpx.ReadTimeout("slow"), 408, 429, 500, 503])
def test_temporary_problems_do_not_end_the_wait(batch, problem):
    llm, requests = make_llm(GeminiLLM, api(problem, job(items=[item(0, "a")])))
    assert batch(llm, ["a"])[0].text == "a" and "cancel" not in calls(requests)


@pytest.mark.parametrize("status", [401, 403, 404])
def test_lasting_problems_cancel_the_job(batch, status):
    from google.genai.errors import ClientError

    llm, requests = make_llm(GeminiLLM, api(status))
    with pytest.raises(ClientError) as caught:
        batch(llm, ["a"])
    assert calls(requests) == ["batchGenerateContent", "abc", "cancel"]
    assert caught.value.__notes__ == ["Batch job batches/abc was cancelled."]


def test_vertex_raises_before_sending(batch, monkeypatch):
    llm, requests = make_llm(GeminiLLM, api(job()))
    monkeypatch.setattr(type(llm.client), "vertexai", property(lambda self: True))
    with pytest.raises(NotImplementedError, match="Vertex AI"):
        batch(llm, ["a"])
    assert requests == []


class Stay(BaseModel):
    city: str = Field(examples=["Lima"])
    nights: int = Field(gt=0, description="How many.")


class Trip(BaseModel):
    home: Stay = Field(description="Where it starts.")
    additionalProperties: str | None = None  # a field may be called like a keyword


def test_a_batch_takes_the_schema_in_its_older_form(batch):
    text = '{"home": {"city": "Lima", "nights": 2}, "additionalProperties": null}'
    llm, requests = make_llm(GeminiLLM, api(job(items=[item(0, text), item(1, text)])))
    trips = [response.parsed for response in batch(llm, ["a", "b"], output_schema=Trip)]
    assert trips == [Trip(home=Stay(city="Lima", nights=2))] * 2

    # Batch jobs ignore responseJsonSchema without an error.
    for request in body(requests[0])["batch"]["inputConfig"]["requests"]["requests"]:
        config = request["request"]["generationConfig"]
        assert "responseJsonSchema" not in config and config["responseMimeType"] == "application/json"
        schema = config["responseSchema"]
        assert list(schema["properties"]) == ["home", "additionalProperties"] == schema["required"]
        assert "additionalProperties" not in schema
        sent = json.dumps(schema)
        # Keywords the older form lacks go where the model can still read them.
        assert "How many.\\n\\n{exclusiveMinimum: 0}" in sent and "{examples: ['Lima']}" in sent
