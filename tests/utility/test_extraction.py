import asyncio

import pytest
from pydantic import BaseModel, Field

from hiyal.models import BatchError, OpenAILLM, QueryManyError, StructuredOutputError
from hiyal.utility import Extraction

from tests.scripted import ScriptedLLM
from tests.support import HTTP, body, make_llm, openai_message, openai_response


class TripNotes(BaseModel):
    destination: str | None = Field(default=None, description="Where the user is going.")
    constraints: list[str] = Field(default_factory=list, description="What the plan must respect.")


TEXT = "User: I want to go to Kyoto, direct flights only."
KYOTO = '{"destination": "Kyoto", "constraints": ["direct flights only"]}'


class Side:
    """Runs ``extract`` (``"sync"``) or ``extract_async`` (``"async"``)."""

    def __init__(self, name):
        self.name = name

    def __call__(self, *arguments):
        if self.name == "sync":
            return Extraction.extract(*arguments)
        return asyncio.run(Extraction.extract_async(*arguments))


@pytest.fixture(params=["sync", "async"])
def extract(request):
    """A test taking ``extract`` runs twice: once with ``extract``, once with ``extract_async``."""
    return Side(request.param)


class TestExtract:
    def test_each_side_calls_its_own_client(self, extract):
        llm = ScriptedLLM(KYOTO)
        extract(llm, "Extract the trip.", TEXT, TripNotes)
        assert llm.modes == [extract.name]

    def test_the_schema_is_filled_in_from_the_text(self, extract):
        notes = extract(ScriptedLLM(KYOTO), "Extract the trip.", TEXT, TripNotes)
        assert notes == TripNotes(destination="Kyoto", constraints=["direct flights only"])

    def test_one_call_with_the_system_prompt_the_text_and_the_schema(self, extract):
        llm = ScriptedLLM(KYOTO)
        extract(llm, "Extract the trip.", TEXT, TripNotes)
        (call,) = llm.calls
        assert call["system_prompt"].text == "Extract the trip." and call["output_schema"] is TripNotes
        assert call["user_prompt"].text == (
            f"Text:\n{TEXT}\n\nAnswer with one JSON object with every field of its schema (an empty value "
            "when the text has nothing for a field), and nothing else.")

    def test_an_answer_in_a_code_fence_is_accepted(self, extract):
        notes = extract(ScriptedLLM(f"```json\n{KYOTO}\n```"), "Extract.", TEXT, TripNotes)
        assert notes.destination == "Kyoto"

    def test_an_answer_in_a_fence_without_a_language_is_accepted(self, extract):
        notes = extract(ScriptedLLM(f"```\n{KYOTO}\n```"), "Extract.", TEXT, TripNotes)
        assert notes.destination == "Kyoto"

    def test_fields_the_schema_does_not_have_are_ignored(self, extract):
        answer = '{"destination": "Kyoto", "constraints": [], "hotel": "Gracery"}'
        assert extract(ScriptedLLM(answer), "Extract.", TEXT, TripNotes) == TripNotes(destination="Kyoto")

    def test_empty_values_are_accepted(self, extract):
        notes = extract(ScriptedLLM('{"destination": null, "constraints": []}'), "Extract.",
                                   TEXT, TripNotes)
        assert notes == TripNotes()

    def test_a_field_left_out_is_refused_even_with_a_default(self, extract):
        with pytest.raises(ValueError, match="leaves out fields: constraints"):
            extract(ScriptedLLM('{"destination": "Kyoto"}'), "Extract.", TEXT, TripNotes)

    def test_a_field_with_an_alias_is_answered_under_the_alias(self, extract):
        class Step(BaseModel):
            next_step: str = Field(alias="next")

        assert extract(ScriptedLLM('{"next": "Book"}'), "Extract.", TEXT, Step).next_step == "Book"
        with pytest.raises(ValueError, match="leaves out fields: next$"):
            extract(ScriptedLLM('{"next_step": "Book"}'), "Extract.", TEXT, Step)

    @pytest.mark.parametrize("text, message", [
        ("Kyoto, I think", "the answer is not JSON"),
        ('["Kyoto"]', "the answer is not a JSON object, but list"),
        ('{"destination": 3, "constraints": "direct"}', "the answer does not fit TripNotes"),
    ])
    def test_an_answer_that_is_not_the_schema_is_refused(self, text, message, extract):
        with pytest.raises(ValueError, match=message):
            extract(ScriptedLLM(text), "Extract.", TEXT, TripNotes)

    def test_a_cut_off_answer_is_refused(self, extract):
        with pytest.raises(ValueError, match="'incomplete', not 'completed'"):
            extract(ScriptedLLM(('{"destination": "Ky', "incomplete")), "Extract.", TEXT, TripNotes)

    def test_a_schema_that_is_not_a_pydantic_model_is_refused(self, extract):
        with pytest.raises(TypeError, match="schema must be a Pydantic model class"):
            extract(ScriptedLLM(KYOTO), "Extract.", TEXT, dict)  # type: ignore[type-var]

    @pytest.mark.parametrize("text", ["", "  \n"])
    def test_a_blank_text_is_refused_with_no_call(self, text, extract):
        llm = ScriptedLLM(KYOTO)
        with pytest.raises(ValueError, match="no text to extract from"):
            extract(llm, "Extract.", text, TripNotes)
        assert llm.calls == []

    def test_a_free_form_field_is_refused_with_no_call(self, extract):
        class Bag(BaseModel):
            facts: dict[str, str]

        llm = ScriptedLLM(KYOTO)
        with pytest.raises(ValueError, match="Bag.facts is free-form"):
            extract(llm, "Extract.", TEXT, Bag)
        assert llm.calls == []

    def test_the_error_holds_the_response(self, extract):
        with pytest.raises(StructuredOutputError) as caught:
            extract(ScriptedLLM("Kyoto, I think"), "Extract.", TEXT, TripNotes)
        assert caught.value.response.text == "Kyoto, I think"


def test_the_llms_own_tools_are_not_offered():
    seen = []

    def respond(request):
        seen.append(body(request))
        return HTTP[OpenAILLM].Response(200, json=openai_response([openai_message(KYOTO)]))

    tool = {"name": "search", "description": "Search.", "parameters": {"properties": []}}
    llm, _ = make_llm(OpenAILLM, respond, tools=[tool])
    assert Extraction.extract(llm, "Extract.", TEXT, TripNotes).destination == "Kyoto"
    assert "tools" not in seen[0] and "tool_choice" not in seen[0]


TEXTS = ["I want to go to Kyoto.", "Lima, please.", "Oslo or nothing."]


class PlacesLLM(ScriptedLLM):
    """Answers with the first place it knows in the text; without one, not with JSON."""

    def reply(self, call):
        places = [place for place in ("Kyoto", "Lima", "Oslo") if place in self.read()]
        return {"destination": places[0], "constraints": []} if places else "no idea"


class Many:
    """Runs one of the methods that take several texts, by name."""

    def __init__(self, name):
        self.name = name
        self.error = BatchError if "batch" in name else QueryManyError

    def __call__(self, llm, texts, schema=TripNotes, **settings):
        if "batch" in self.name:
            settings.setdefault("poll_interval", 0.001)
        result = getattr(Extraction, self.name)(llm, "Extract the trip.", texts, schema, **settings)
        return asyncio.run(result) if self.name.endswith("_async") else result


@pytest.fixture(params=["extract_many", "extract_many_async", "extract_batch", "extract_batch_async"])
def extract_all(request):
    return Many(request.param)


class TestManyTexts:
    def test_one_object_per_text_in_order(self, extract_all):
        llm = PlacesLLM()
        assert [trip.destination for trip in extract_all(llm, iter(TEXTS))] == ["Kyoto", "Lima", "Oslo"]
        assert set(llm.systems()) == {"Extract the trip."} and [call["output_schema"] for call in llm.calls] == [TripNotes] * 3

    def test_each_uses_its_own_way(self, extract_all):
        llm = PlacesLLM()
        extract_all(llm, TEXTS)
        jobs = [name for name, _ in llm.transport.batches.calls].count("submit")
        assert (len(llm.modes), jobs) == ((0, 1) if "batch" in extract_all.name else (3, 0))

    def test_a_failure_keeps_the_objects_of_the_others(self, extract_all):
        with pytest.raises(extract_all.error, match="1 of 3 prompts failed.*prompt 1: .*not JSON") as caught:
            extract_all(PlacesLLM(), [TEXTS[0], "Anywhere.", TEXTS[2]])
        kept = [response and response.parsed.destination for response in caught.value.responses]
        assert kept == ["Kyoto", None, "Oslo"]
        assert caught.value.errors[1].response.text == "no idea"

    def test_blank_texts_are_named_before_anything_is_sent(self, extract_all):
        llm = PlacesLLM()
        with pytest.raises(ValueError, match="no text to extract from at position 1, 3$"):
            extract_all(llm, ["Kyoto", " ", "Lima", ""])
        assert llm.calls == []

    def test_a_single_text_is_refused(self, extract_all):
        with pytest.raises(TypeError, match="texts must be a list"):
            extract_all(PlacesLLM(), "Kyoto")

    def test_no_texts_give_no_objects(self, extract_all):
        assert extract_all(PlacesLLM(), []) == []

    def test_a_schema_that_is_not_a_pydantic_model_is_refused(self, extract_all):
        with pytest.raises(TypeError, match="schema must be a Pydantic model class"):
            extract_all(PlacesLLM(), TEXTS, dict)


@pytest.mark.parametrize("name", ["extract_many", "extract_many_async"])
def test_max_concurrency_limits_the_calls_at_once(name):
    llm = PlacesLLM(delay=0.01)
    Many(name)(llm, TEXTS * 2, max_concurrency=2)
    assert llm.most_at_once == 2


@pytest.mark.parametrize("name", ["extract_batch", "extract_batch_async"])
def test_max_wait_limits_the_job(name):
    llm = PlacesLLM()
    llm.transport.batches.checks_needed = float("inf")
    with pytest.raises(TimeoutError):
        Many(name)(llm, TEXTS, max_wait=0.01)
    assert [call for call, _ in llm.transport.batches.calls][-1] == "cancel"
