"""``output_schema`` on every provider: what is sent, and ``parsed`` in what comes back."""

import json

import pytest
from pydantic import BaseModel, Field, ValidationError

from hiyal.models import (
    AnthropicLLM, BatchError, DeepSeekLLM, GeminiLLM, OllamaLLM, OpenAILLM, QueryManyError, StructuredOutputError,
)
from hiyal.models.bases import OutputSchema
from hiyal.models.schemas import LLMConfig, LLMResponse
from hiyal.prompts import Audio, Image, UserPrompt

from tests.support import (
    HTTP, PROVIDERS, anthropic_message, body, build_request, chat_completion, gemini_response, make_llm, ollama_chat,
    openai_function_call, openai_message, openai_response, run,
)

from .bases.fakes import BatchLLM, fake_llm, parsed_response


class Person(BaseModel):
    name: str
    age: int = Field(ge=0)


ANNA = '{"name": "Anna", "age": 31}'
SCHEMA = OutputSchema(Person).json_schema

ANSWERS = {
    OpenAILLM: lambda text: openai_response([openai_message(text)]),
    AnthropicLLM: lambda text: anthropic_message([{"type": "text", "text": text}]),
    DeepSeekLLM: lambda text: chat_completion({"content": text}),
    GeminiLLM: lambda text: gemini_response([{"text": text}]),
    OllamaLLM: lambda text: ollama_chat({"content": text}),
}


def answering(cls, text=ANNA, **settings):
    """A provider LLM that always answers ``text``, and its recorded requests."""
    return make_llm(cls, lambda request: HTTP[cls].Response(200, json=ANSWERS[cls](text)), **settings)


@pytest.fixture(params=PROVIDERS, ids=lambda cls: cls.provider)
def provider(request):
    return request.param


class TestEveryProvider:
    @pytest.mark.parametrize("asynchronous", [False, True])
    def test_query_fills_in_parsed(self, provider, asynchronous):
        llm, _ = answering(provider, asynchronous=asynchronous)
        settings = {"user_prompt": "Who?", "output_schema": Person}
        response = run(llm.query_async(**settings)) if asynchronous else llm.query(**settings)
        assert response.parsed == Person(name="Anna", age=31) and response.text == ANNA

    @pytest.mark.parametrize("asynchronous", [False, True])
    def test_query_many_fills_in_parsed(self, provider, asynchronous):
        llm, _ = answering(provider, asynchronous=asynchronous)
        many = run(llm.query_many_async(["a", "b"], output_schema=Person)) if asynchronous else \
            llm.query_many(["a", "b"], output_schema=Person)
        assert [response.parsed.name for response in many] == ["Anna", "Anna"]

    def test_the_schema_reaches_the_provider(self, provider):
        llm, requests = answering(provider)
        llm.query(user_prompt="Who?", output_schema=Person)
        # DeepSeek gets it as text inside the prompt, where the quotes are escaped.
        sent = json.dumps(body(requests[0])).replace("\\", "")
        assert '"age"' in sent and '"required"' in sent

    def test_without_a_schema_nothing_changes(self, provider):
        llm, _ = answering(provider)
        assert llm.query(user_prompt="Who?").parsed is None
        assert build_request(llm, output_schema=None) == build_request(llm)

    def test_a_bad_answer_raises_with_the_response(self, provider):
        llm, _ = answering(provider, "I don't know.")
        with pytest.raises(StructuredOutputError, match="not JSON") as caught:
            llm.query(user_prompt="Who?", output_schema=Person)
        assert caught.value.response.text == "I don't know." and caught.value.response.usage is not None

    def test_streams_raise_before_anything_is_sent(self, provider):
        for asynchronous in (False, True):
            llm, requests = answering(provider, asynchronous=asynchronous, output_schema=Person)
            with pytest.raises(NotImplementedError, match="streaming does not support output_schema"):
                run(llm.query_stream_async(user_prompt="Hi")) if asynchronous else llm.query_stream(user_prompt="Hi")
            assert requests == []

    def test_a_free_form_class_raises_before_anything_is_sent(self, provider):
        class Bag(BaseModel):
            facts: dict[str, str]

        llm, requests = answering(provider)
        for call in (lambda: llm.query(user_prompt="Hi", output_schema=Bag),
                     lambda: llm.query_many(["Hi"], output_schema=Bag)):
            with pytest.raises(ValueError, match="Bag.facts is free-form"):
                call()
        assert requests == []

    @pytest.mark.parametrize("schema", [{"type": "object"}, dict, Person(name="A", age=1), "Person"])
    def test_only_a_pydantic_class_is_accepted(self, provider, schema):
        llm, _ = answering(provider)
        with pytest.raises(ValidationError, match="output_schema"):
            llm.query(user_prompt="Hi", output_schema=schema)

    def test_image_or_audio_output_raises(self, provider):
        llm, _ = answering(provider)
        with pytest.raises(ValueError, match="output_schema needs a text answer"):
            build_request(llm, output_schema=Person, response_modalities=["TEXT", "IMAGE"])
        build_request(llm, output_schema=Person, response_modalities=["TEXT"])


class TestTheSetting:
    def test_a_client_default_can_be_switched_off_for_a_call(self):
        llm, _ = answering(OpenAILLM, output_schema=Person)
        assert llm.query(user_prompt="Who?").parsed.age == 31
        assert llm.query(user_prompt="Who?", output_schema=None).parsed is None

    def test_a_config_object_carries_it(self):
        llm, _ = answering(OpenAILLM)
        assert llm.query(config=LLMConfig(user_prompt="Who?", output_schema=Person)).parsed.age == 31

    def test_parsed_is_left_out_of_json(self):
        llm, _ = answering(OpenAILLM)
        response = llm.query(user_prompt="Who?", output_schema=Person)
        reloaded = LLMResponse.model_validate_json(response.model_dump_json())
        assert reloaded.parsed is None and reloaded.text == ANNA


class TestWhereEachProviderTakesIt:
    def test_openai(self):
        llm, _ = answering(OpenAILLM)
        params = build_request(llm, output_schema=Person, text={"verbosity": "low"})
        assert params["text"] == {"verbosity": "low", "format": {
            "type": "json_schema", "name": "Person", "schema": SCHEMA, "strict": True}}

    def test_anthropic_next_to_the_thinking_effort(self):
        llm, _ = answering(AnthropicLLM)
        output = build_request(llm, output_schema=Person, thinking_effort="high")["output_config"]
        assert output["effort"] == "high" and output["format"]["type"] == "json_schema"

    def test_anthropic_moves_limits_into_the_description(self):
        llm, _ = answering(AnthropicLLM)
        age = build_request(llm, output_schema=Person)["output_config"]["format"]["schema"]["properties"]["age"]
        assert "minimum" not in age and "minimum: 0" in age["description"]

    def test_gemini(self):
        llm, _ = answering(GeminiLLM)
        config = build_request(llm, output_schema=Person)["config"]
        assert config["response_mime_type"] == "application/json" and config["response_json_schema"] == SCHEMA

    @pytest.mark.parametrize("images", [[], [Image(data=b"x", mime_type="image/png")]])
    def test_deepseek_shows_it_at_the_end_of_the_prompt(self, images):
        llm, _ = answering(DeepSeekLLM)
        params = build_request(llm, output_schema=Person, user_prompt=UserPrompt(text="Hi", images=images))
        assert params["response_format"] == {"type": "json_object"}
        content = params["messages"][-1]["content"]
        if images:
            assert [part["type"] for part in content] == ["text", "image_url", "text"]
            content = f"{content[0]['text']}\n\n{content[-1]['text']}"
        assert content.startswith("Hi\n\nAnswer with one JSON object")
        assert json.loads(content.split(":\n", 1)[1]) == SCHEMA

    def test_ollama(self):
        llm, _ = answering(OllamaLLM)
        assert build_request(llm, output_schema=Person)["format"] == SCHEMA

    @pytest.mark.parametrize("cls, native", [
        (OpenAILLM, {"text": {"format": {"type": "json_object"}}}),
        (AnthropicLLM, {"output_config": {"format": {"type": "json_schema", "schema": {}}}}),
        (GeminiLLM, {"response_mime_type": "application/json"}),
        (GeminiLLM, {"others": {"config": {"response_schema": {}}}}),
        (DeepSeekLLM, {"response_format": {"type": "json_object"}}),
        (OllamaLLM, {"format": "json"}),
    ])
    def test_the_providers_own_setting_as_well_raises(self, cls, native):
        llm, _ = answering(cls)
        with pytest.raises(ValueError, match="both set the answer format"):
            build_request(llm, output_schema=Person, **native)

    def test_openai_audio_raises(self):
        llm, _ = answering(OpenAILLM)
        prompt = UserPrompt(text="Hi", audio=[Audio(data=b"x", mime_type="audio/mpeg")])
        with pytest.raises(NotImplementedError, match="audio models do not support output_schema"):
            build_request(llm, user_prompt=prompt, output_schema=Person)


def test_a_tool_call_leaves_parsed_empty():
    llm, _ = make_llm(OpenAILLM, lambda request: HTTP[OpenAILLM].Response(
        200, json=openai_response([openai_function_call()])))
    response = llm.query(user_prompt="Weather?", output_schema=Person)
    assert response.parsed is None and response.has_tool_calls


def test_query_many_keeps_the_answers_that_fit():
    def respond(request):
        text = "no idea" if "bad" in json.dumps(body(request)["input"]) else ANNA
        return HTTP[OpenAILLM].Response(200, json=ANSWERS[OpenAILLM](text))

    llm, _ = make_llm(OpenAILLM, respond)
    with pytest.raises(QueryManyError) as caught:
        llm.query_many(["a", "bad", "c"], output_schema=Person)
    good, bad, last = caught.value.responses
    assert good.parsed == last.parsed == Person(name="Anna", age=31) and bad is None
    assert caught.value.errors[1].response.text == "no idea"


class TestBatch:
    def run(self, asynchronous, monkeypatch, answers):
        llm, _ = fake_llm(BatchLLM, asynchronous=asynchronous)
        monkeypatch.setattr(llm.translator, "apply_output_schema", lambda params, schema: None)
        monkeypatch.setattr(llm.translator, "parse_response", lambda raw, **_: parsed_response(text=raw))
        llm.transport.batches.overrides = dict(enumerate(answers))
        settings = {"output_schema": Person, "poll_interval": 0.001}
        prompts = [str(number) for number in range(len(answers))]
        return run(llm.batch_async(prompts, **settings)) if asynchronous else llm.batch(prompts, **settings)

    @pytest.mark.parametrize("asynchronous", [False, True])
    def test_fills_in_parsed(self, asynchronous, monkeypatch):
        responses = self.run(asynchronous, monkeypatch, [ANNA, ANNA.replace("Anna", "Bo")])
        assert [response.parsed.name for response in responses] == ["Anna", "Bo"]

    @pytest.mark.parametrize("asynchronous", [False, True])
    def test_keeps_the_answers_that_fit(self, asynchronous, monkeypatch):
        with pytest.raises(BatchError, match="1 of 2 prompts failed.*prompt 1: the answer is not JSON") as caught:
            self.run(asynchronous, monkeypatch, [ANNA, "no idea"])
        assert caught.value.responses[0].parsed.name == "Anna" and caught.value.responses[1] is None
        error = caught.value.errors[1]
        assert isinstance(error, StructuredOutputError) and error.response.text == "no idea"


def test_a_provider_without_it_raises():
    llm, log = fake_llm()
    with pytest.raises(NotImplementedError, match="Fake does not support output_schema"):
        llm.query(user_prompt="Hi", output_schema=Person)
    assert log == []
