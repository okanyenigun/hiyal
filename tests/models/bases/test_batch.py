import asyncio
import math
from datetime import datetime, timezone

import pytest

from hiyal.models import BatchError
from hiyal.models.schemas import LLMConfig, ResponseError
from hiyal.prompts import Audio, UserPrompt

from tests.support import run

from .fakes import BatchLLM, fake_llm


@pytest.fixture(params=["sync", "async"])
def batch(request):
    """Run a batch through ``batch`` or ``batch_async``: ``batch(setup, prompts, **settings)``."""
    asynchronous = request.param == "async"

    def call(prompts, *, llm=None, **settings):
        llm = llm or make(asynchronous)
        settings.setdefault("poll_interval", 0.001)
        return run(llm.batch_async(prompts, **settings)) if asynchronous else llm.batch(prompts, **settings)

    call.make = lambda **client: make(asynchronous, **client)
    return call


def make(asynchronous=False, **client):
    return fake_llm(BatchLLM, asynchronous=asynchronous, **client)[0]


def names(llm):
    return [name for name, _ in llm.transport.batches.calls]


class TestResponses:
    def test_come_back_in_prompt_order(self, batch):
        llm = batch.make()
        before = datetime.now(timezone.utc)
        results = batch(["a", "b", "c"], llm=llm)
        assert [r["raw"] for r in results] == ["raw-0", "raw-1", "raw-2"]
        assert {r["model"] for r in results} == {"m"}
        # Submit time, and no elapsed time: providers do not report it per prompt.
        assert before <= results[0]["created_at"] <= datetime.now(timezone.utc)
        assert {r["elapsed"] for r in results} == {None}
        assert names(llm) == ["submit", "check", "results"]

    def test_requests_are_what_query_would_send(self, batch):
        llm = batch.make(system_prompt="sys")
        batch(["a", UserPrompt(text="b")], llm=llm, max_tokens=7, metadata={"k": 1})
        assert llm.transport.batches.requests == [
            {"model": "m", "max_tokens": 7, "metadata": {"k": 1},
             "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": text}]}
            for text in ("a", "b")
        ]

    def test_config_object_and_any_iterable_of_prompts(self, batch):
        llm = batch.make()
        assert len(batch((p for p in "ab"), llm=llm, config=LLMConfig(model="other"))) == 2
        assert [r["model"] for r in llm.transport.batches.requests] == ["other", "other"]

    def test_connection_settings_reach_every_call(self, batch):
        llm = batch.make()
        llm.transport.batches.checks_needed = 2
        batch(["a"], llm=llm, timeout=5)
        assert [c for _, c in llm.transport.batches.calls] == [{"timeout": 5}] * 4

    def test_no_prompts_sends_nothing(self, batch):
        llm = batch.make()
        assert batch([], llm=llm) == [] and names(llm) == []


class TestInvalidCalls:
    @pytest.mark.parametrize("prompts, settings, error, match", [
        ("one prompt", {}, TypeError, "list of prompts"),
        (UserPrompt(text="one"), {}, TypeError, "list of prompts"),
        (["a"], {"user_prompt": "b"}, ValueError, "not as user_prompt"),
        (["a"], {"config": LLMConfig(user_prompt="b")}, ValueError, "not as user_prompt"),
        (["a"], {"config": {"model": "m"}}, TypeError, "config must be"),
        (["a", UserPrompt(text="b", audio=[Audio(data=b"x", mime_type="audio/wav")])], {}, NotImplementedError, "audio"),
        (["a"], {"poll_interval": 0}, ValueError, "poll_interval"),
        (["a"], {"poll_interval": math.inf}, ValueError, "poll_interval"),
        (["a"], {"max_wait": -1}, ValueError, "max_wait"),
        (["a"], {"max_wait": math.nan}, ValueError, "max_wait"),
    ])
    def test_fail_before_anything_is_sent(self, batch, prompts, settings, error, match):
        llm = batch.make()
        with pytest.raises(error, match=match):
            batch(prompts, llm=llm, **settings)
        assert names(llm) == []

    def test_a_provider_without_a_batch_api_raises(self):
        with pytest.raises(NotImplementedError, match="Fake has no batch API"):
            fake_llm()[0].batch(["a"])
        with pytest.raises(NotImplementedError, match="Fake has no batch API"):
            run(fake_llm(asynchronous=True)[0].batch_async(["a"]))

    def test_the_mode_must_match_the_client(self):
        with pytest.raises(TypeError, match="use batch_async"):
            make(asynchronous=True).batch(["a"])
        with pytest.raises(TypeError, match="use batch"):
            run(make().batch_async(["a"]))


class TestFailures:
    def test_failed_prompts_keep_the_others(self, batch):
        llm = batch.make()
        llm.transport.batches.overrides = {1: ResponseError(code="bad", message="no such thing"), 2: None}
        with pytest.raises(BatchError, match="^2 of 4 prompts failed in batch job job_1; prompt 1: no such thing$") as caught:
            batch(["a", "b", "c", "d"], llm=llm)
        error = caught.value
        assert error.job_id == "job_1"
        assert [r and r["raw"] for r in error.responses] == ["raw-0", None, None, "raw-3"]
        assert set(error.errors) == {1, 2} and error.errors[1].code == "bad"
        assert "no result" in error.errors[2].message

    def test_an_unreadable_response_keeps_the_others(self, batch, monkeypatch):
        llm = batch.make()

        def parse(raw, **_):
            return {"raw-0": "fine"}[raw]
        monkeypatch.setattr(llm.translator, "parse_response", parse)
        with pytest.raises(BatchError) as caught:
            batch(["a", "b"], llm=llm)
        assert caught.value.responses == ["fine", None]
        assert caught.value.errors[1].code == "unreadable_response"
        assert "KeyError" in caught.value.errors[1].message

    def test_a_failed_job_raises_with_the_providers_reason(self, batch):
        llm = batch.make()
        llm.transport.batches.job_error = ResponseError(message="bad input file")
        with pytest.raises(BatchError, match="^batch job job_1 failed: bad input file$") as caught:
            batch(["a", "b"], llm=llm)
        assert caught.value.responses == [None, None]
        assert [e.message for e in caught.value.errors.values()] == ["bad input file"] * 2
        assert names(llm) == ["submit", "check"]

    def test_unreadable_results_name_the_job(self, batch):
        llm = batch.make()
        llm.transport.batches.failures["results"] = PermissionError("no")
        with pytest.raises(PermissionError) as caught:
            batch(["a"], llm=llm)
        assert "job_1 finished" in caught.value.__notes__[0] and "cancel" not in names(llm)


class TestWaiting:
    def test_checks_until_the_job_is_finished(self, batch):
        llm = batch.make()
        llm.transport.batches.checks_needed = 4
        batch(["a"], llm=llm, max_wait=60)
        assert names(llm) == ["submit"] + ["check"] * 4 + ["results"]

    def test_max_wait_cancels_the_job(self, batch):
        llm = batch.make()
        llm.transport.batches.checks_needed = math.inf
        # The long interval is cut short by max_wait.
        with pytest.raises(TimeoutError, match="job_1 did not return its results within max_wait") as caught:
            batch(["a"], llm=llm, poll_interval=60, max_wait=0.02)
        assert names(llm)[-1] == "cancel" and "results" not in names(llm)
        assert caught.value.__notes__ == ["Batch job job_1 was cancelled."]

    def test_a_lost_connection_does_not_end_the_wait(self, batch):
        llm = batch.make()
        llm.transport.batches.checks_needed = 4
        llm.transport.batches.failures = {
            "check": [ConnectionError("down"), TimeoutError("slow"), None],
            "results": [ConnectionError("down")],
        }
        assert batch(["a"], llm=llm)[0]["raw"] == "raw-0"
        assert names(llm) == ["submit"] + ["check"] * 4 + ["results"] * 2

    @pytest.mark.parametrize("call, cancelled", [("check", True), ("results", False)])
    def test_max_wait_also_limits_an_outage(self, batch, call, cancelled):
        llm = batch.make()
        llm.transport.batches.failures[call] = ConnectionError("down")
        with pytest.raises(TimeoutError, match="job_1") as caught:
            batch(["a"], llm=llm, max_wait=0.02)
        # The outage stays visible as the reason.
        assert isinstance(caught.value.__context__, ConnectionError)
        assert ("cancel" in names(llm)) is cancelled

    def test_submitting_is_never_repeated(self, batch):
        llm = batch.make()
        llm.transport.batches.failures["submit"] = ConnectionError("down")
        with pytest.raises(ConnectionError):
            batch(["a"], llm=llm)
        assert names(llm) == ["submit"]

    def test_a_lasting_error_while_checking_cancels_the_job(self, batch):
        llm = batch.make()
        llm.transport.batches.failures["check"] = PermissionError("bad key")
        with pytest.raises(PermissionError):
            batch(["a"], llm=llm)
        assert names(llm) == ["submit", "check", "cancel"]

    def test_a_failed_cancel_does_not_hide_the_first_error(self, batch):
        llm = batch.make()
        llm.transport.batches.checks_needed = math.inf
        llm.transport.batches.failures["cancel"] = ConnectionError("down")
        with pytest.raises(TimeoutError) as caught:
            batch(["a"], llm=llm, max_wait=0)
        assert "job_1 could not be cancelled and may still be running: down" in caught.value.__notes__[0]

    def test_ctrl_c_cancels_the_job(self, monkeypatch):
        def interrupted(_):
            raise KeyboardInterrupt
        monkeypatch.setattr("hiyal.models.bases.batch.time.sleep", interrupted)
        llm = make()
        llm.transport.batches.checks_needed = math.inf
        with pytest.raises(KeyboardInterrupt) as caught:
            llm.batch(["a"])
        assert names(llm) == ["submit", "check", "cancel"] and "job_1" in caught.value.__notes__[0]

    def test_cancelling_the_task_cancels_the_job(self):
        llm = make(asynchronous=True)
        llm.transport.batches.checks_needed = math.inf

        async def scenario():
            task = asyncio.create_task(llm.batch_async(["a"]))
            await asyncio.sleep(0.01)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        run(scenario())
        assert names(llm) == ["submit", "check", "cancel"]
