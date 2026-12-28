"""``OutputSchema``: the JSON schema sent for a Pydantic class, and the check of the answer."""

from datetime import date
from enum import Enum
from typing import Annotated, Any, Generic, Literal, TypeVar

import pytest
from pydantic import BaseModel, ConfigDict, Field, JsonValue, RootModel, model_validator

from hiyal.models import StructuredOutputError
from hiyal.models.bases import OutputSchema
from hiyal.models.schemas import ResponseError
from hiyal.tools.calls.responses import ToolCall

from .fakes import parsed_response


class Drink(str, Enum):
    TEA = "tea"
    COFFEE = "coffee"


class City(BaseModel):
    name: str
    country: str | None = None


class Person(BaseModel):
    name: str = Field(description="Full name.")
    age: int = Field(default=18, ge=0)
    home: City = Field(description="Where they live.")
    work: City | None = Field(default=None, description="Where they work.")
    drinks: list[Drink] = []


class Node(BaseModel):
    name: str
    children: list["Node"] = []


def schema_of(model):
    return OutputSchema(model).json_schema


def free_form(annotation):
    return type("Bag", (BaseModel,), {"__annotations__": {"facts": annotation}})


def objects(schema):
    """Every object in a JSON schema, at any depth."""
    if isinstance(schema, list):
        return [found for part in schema for found in objects(part)]
    if not isinstance(schema, dict):
        return []
    nested = [found for part in schema.values() for found in objects(part)]
    return ([schema] if schema.get("type") == "object" else []) + nested


class TestJsonSchema:
    def test_every_object_is_closed_and_requires_every_field(self):
        found = objects(schema_of(Person))
        assert len(found) == 2  # Person and City
        for item in found:
            assert item["additionalProperties"] is False
            assert item["required"] == list(item["properties"])

    def test_descriptions_limits_and_real_defaults_stay(self):
        fields = schema_of(Person)["properties"]
        assert fields["name"]["description"] == "Full name."
        assert fields["age"]["minimum"] == 0 and fields["age"]["default"] == 18

    def test_a_none_default_goes(self):
        assert "default" not in schema_of(Person)["properties"]["work"]

    def test_a_described_class_is_wrapped_as_a_reference_stands_alone(self):
        home = schema_of(Person)["properties"]["home"]
        assert home == {"anyOf": [{"$ref": "#/$defs/City"}], "description": "Where they live."}

    def test_a_tagged_union_becomes_a_plain_one(self):
        class Cat(BaseModel):
            kind: Literal["cat"]

        class Dog(BaseModel):
            kind: Literal["dog"]

        class Owner(BaseModel):
            pet: Annotated[Cat | Dog, Field(discriminator="kind")]

        pet = schema_of(Owner)["properties"]["pet"]
        assert pet["anyOf"] == [{"$ref": "#/$defs/Cat"}, {"$ref": "#/$defs/Dog"}]
        assert not pet.keys() & {"oneOf", "discriminator"}

    def test_a_set_is_a_plain_list(self):
        class Tags(BaseModel):
            tags: set[str]

        assert "uniqueItems" not in schema_of(Tags)["properties"]["tags"]
        assert OutputSchema(Tags).parse(parsed_response(text='{"tags": ["a", "a"]}')).tags == {"a"}

    def test_a_class_that_refers_to_itself_is_an_object_at_the_top(self):
        schema = schema_of(Node)
        assert schema["type"] == "object" and "$ref" not in schema
        assert schema["properties"]["children"]["items"] == {"$ref": "#/$defs/Node"}
        assert schema["$defs"]["Node"]["additionalProperties"] is False

    def test_the_class_is_not_changed(self):
        before = Person.model_json_schema()
        schema_of(Person)
        assert Person.model_json_schema() == before

    def test_the_name_keeps_only_accepted_characters(self):
        T = TypeVar("T")

        class Page(BaseModel, Generic[T]):
            items: list[T]

        assert OutputSchema(Page[City]).name == "Page_City_"
        assert len(OutputSchema(type("A" * 90, (City,), {})).name) == 64


class TestFreeFormFieldsAreRefused:
    @pytest.mark.parametrize("annotation", [
        dict, dict[str, str], dict[str, City], Any, list, list[dict[str, int]], dict[str, str] | None,
        tuple[int, dict[str, int]],
    ])
    def test_naming_the_field(self, annotation):
        with pytest.raises(ValueError, match=r"^Bag\.facts is free-form"):
            OutputSchema(free_form(annotation))

    def test_any_json_value(self):
        with pytest.raises(ValueError, match="^JsonValue is free-form"):
            OutputSchema(free_form(JsonValue))

    def test_at_any_depth(self):
        inner = free_form(dict[str, str])
        outer = type("Outer", (BaseModel,), {"__annotations__": {"bags": list[inner]}})
        with pytest.raises(ValueError, match=r"^Bag\.facts is free-form"):
            OutputSchema(outer)

    def test_a_class_that_takes_extra_fields(self):
        class Open(BaseModel):
            model_config = ConfigDict(extra="allow")
            name: str

        with pytest.raises(ValueError, match="^Open is free-form"):
            OutputSchema(Open)

    @pytest.mark.parametrize("root", [list[str], dict[str, str], int])
    def test_a_class_without_named_fields(self, root):
        with pytest.raises(ValueError, match="needs a Pydantic class with named fields"):
            OutputSchema(RootModel[root])


CITY = '{"name": "Berlin", "country": null}'


class TestParse:
    def parse(self, text="", model=City, **response):
        return OutputSchema(model).parse(parsed_response(text=text, **response))

    def test_the_answer_becomes_an_object_of_the_class(self):
        assert self.parse(CITY) == City(name="Berlin")

    @pytest.mark.parametrize("fence", ["```json\n%s\n```", "```\n%s\n```", "  %s\n"])
    def test_a_code_fence_and_spaces_are_accepted(self, fence):
        assert self.parse(fence % CITY).name == "Berlin"

    def test_values_are_read_as_json(self):
        class Trip(BaseModel):
            model_config = ConfigDict(strict=True)
            day: date

        # A strict class takes a date from JSON, but not from a Python string.
        assert self.parse('{"day": "2026-12-28"}', Trip).day == date(2026, 12, 28)

    @pytest.mark.parametrize("text, message", [
        ("", "the answer is not JSON"),
        ("Berlin, I think", "the answer is not JSON"),
        ('["Berlin"]', "the answer is not a JSON object, but list"),
        ('{"name": "Berlin"}', "the answer leaves out fields: country"),
        ('{"name": 3, "country": null}', "the answer does not fit City"),
    ])
    def test_a_bad_answer_raises_and_is_kept(self, text, message):
        with pytest.raises(StructuredOutputError, match=message) as caught:
            self.parse(text)
        assert caught.value.response.text == text

    def test_the_error_is_a_value_error(self):
        assert issubclass(StructuredOutputError, ValueError)

    def test_a_field_is_expected_under_the_name_in_the_schema(self):
        class Step(BaseModel):
            next_step: str = Field(alias="next")

        assert self.parse('{"next": "Book"}', Step).next_step == "Book"
        with pytest.raises(StructuredOutputError, match="leaves out fields: next$"):
            self.parse('{"next_step": "Book"}', Step)

    def test_a_rule_of_the_class_is_checked(self):
        class Range(BaseModel):
            low: int
            high: int

            @model_validator(mode="after")
            def _ordered(self):
                if self.low > self.high:
                    raise ValueError("low is above high")
                return self

        with pytest.raises(StructuredOutputError, match="low is above high"):
            self.parse('{"low": 3, "high": 1}', Range)

    def test_a_cut_off_answer_is_refused_even_when_it_would_fit(self):
        with pytest.raises(StructuredOutputError, match="'incomplete'.*max_output_tokens"):
            self.parse(CITY, status="incomplete")

    def test_a_failed_answer_gives_the_providers_reason(self):
        with pytest.raises(StructuredOutputError, match="'failed', not 'completed': overloaded$"):
            self.parse(status="failed", error=ResponseError(message="overloaded"))

    def test_a_refusal_is_named_as_one(self):
        message = {"id": "m", "role": "assistant", "content": {"content_type": "refusal", "text": "I can't."}}
        with pytest.raises(StructuredOutputError, match="the model refused to answer: I can't."):
            self.parse(messages=[message])

    def test_a_tool_call_gives_none(self):
        call = ToolCall(name="f", arguments={}, status="complete")
        message = {"id": "m", "role": "assistant", "content": {"content_type": "tool_call", "data": call}}
        assert self.parse(messages=[message]) is None
