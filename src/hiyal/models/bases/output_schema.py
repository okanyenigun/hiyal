import json
import re
from typing import Any
from pydantic import BaseModel, ValidationError
from ..schemas import LLMResponse, StructuredOutputError
from ...utility import Parsing

# What tells a JSON schema which values it takes; without any, it takes everything.
_SHAPES = ("type", "$ref", "anyOf", "oneOf", "allOf", "enum", "const")


class OutputSchema:
    """The Pydantic class an answer must fit, as the JSON schema to send and the check of what comes back.

    ``json_schema`` is the class's own JSON schema, made strict enough for
    every provider: objects take no other fields than their own, and every
    field is required, also one with a default. Limits such as ``ge`` or
    ``max_length`` stay in; a translator whose provider refuses them takes
    them out.

    ``parse`` checks the answer again even though most providers enforce the
    schema: it can still be cut off, or break a rule the provider ignores.
    """

    def __init__(self, model: type[BaseModel]) -> None:
        """Raises ``ValueError`` when ``model`` is not made of declared fields alone (see ``json_schema``)."""
        self.model = model
        self.json_schema = self._strict_root(model)

    @property
    def name(self) -> str:
        """The class name with only the characters providers accept."""
        return re.sub(r"[^a-zA-Z0-9_-]", "_", self.model.__name__)[:64]

    # The schema to send ----------------------------------------------------

    @classmethod
    def _strict_root(cls, model: type[BaseModel]) -> dict[str, Any]:
        """The strict JSON schema of ``model``; raises ``ValueError`` for a free-form field at any depth."""
        schema = model.model_json_schema()
        definitions = schema.pop("$defs", {})
        if "$ref" in schema:
            # A class that refers to itself comes as a bare reference, but
            # providers want an object at the top.
            schema = definitions[schema["$ref"].rsplit("/", 1)[-1]]
        if "properties" not in schema:
            raise ValueError(
                f"{model.__name__} has no fields of its own; output_schema needs a "
                "Pydantic class with named fields"
            )
        strict = cls._strict(schema, model.__name__)
        if definitions:
            strict["$defs"] = {
                name: cls._strict(definition, name)
                for name, definition in definitions.items()
            }
        return strict

    @classmethod
    def _strict(cls, schema: dict[str, Any], path: str) -> dict[str, Any]:
        """A strict copy of one part of the schema; ``path`` names it in errors."""
        if not any(key in schema for key in _SHAPES):
            raise ValueError(cls._free_form(path))
        result = dict(schema)
        if result.get("type") == "object" or "properties" in result:
            if "properties" not in result or result.get("additionalProperties"):
                raise ValueError(cls._free_form(path))
            result["properties"] = {
                name: cls._strict(field, f"{path}.{name}")
                for name, field in result["properties"].items()
            }
            result["additionalProperties"] = False
            result["required"] = list(result["properties"])
        if "items" in result:
            result["items"] = cls._strict(result["items"], path)
        for key in ("anyOf", "oneOf", "allOf", "prefixItems"):
            if key in result:
                result[key] = [cls._strict(option, path) for option in result[key]]
        # OpenAI refuses the next three, and none adds anything to the others.
        if "oneOf" in result:
            result["anyOf"] = result.pop("oneOf")
            result.pop("discriminator", None)
        result.pop("uniqueItems", None)
        if "$ref" in result and len(result) > 1:
            # A reference may not carry a description or default next to it.
            result = {"anyOf": [{"$ref": result.pop("$ref")}], **result}
        if "default" in result and result["default"] is None:
            del result["default"]
        return result

    @staticmethod
    def _free_form(path: str) -> str:
        return (
            f"{path} is free-form (a dict, Any or extra fields), which output_schema "
            "does not support; use a Pydantic class with named fields, or a list of them"
        )

    # The answer that comes back --------------------------------------------

    def parse(self, response: LLMResponse) -> BaseModel | None:
        """The object in ``response``; ``None`` when the model called a tool instead of answering.

        Raises ``StructuredOutputError`` when the answer is not finished, is
        not a JSON object, leaves out a field or does not fit the class. A
        surrounding Markdown code fence is accepted.
        """
        if response.has_tool_calls:
            return None
        if response.status != "completed":
            reason = response.error.message if response.error is not None else None
            raise self._error(
                f"the answer is {response.status!r}, not 'completed'"
                + (
                    f": {reason}"
                    if reason
                    else "; a cut-off answer is not valid JSON (is max_output_tokens too low?)"
                ),
                response,
            )
        refusal = self._refusal(response)
        if refusal is not None:
            raise self._error(f"the model refused to answer: {refusal}", response)
        text = Parsing.unfenced(response.text)
        try:
            answer = json.loads(text)
        except json.JSONDecodeError as error:
            raise self._error(f"the answer is not JSON: {error}", response) from error
        if not isinstance(answer, dict):
            raise self._error(
                f"the answer is not a JSON object, but {type(answer).__name__}",
                response,
            )
        missing = [
            name for name in self.json_schema["properties"] if name not in answer
        ]
        if missing:
            raise self._error(
                f"the answer leaves out fields: {', '.join(missing)}", response
            )
        try:
            return self.model.model_validate_json(text)
        except ValidationError as error:
            raise self._error(
                f"the answer does not fit {self.model.__name__}: {error}", response
            ) from error

    @staticmethod
    def _refusal(response: LLMResponse) -> str | None:
        """What the model said when it refused; ``None`` when it did not."""
        for message in response.messages:
            if message.content.content_type == "refusal":
                return message.content.text or "no reason given"
        return None

    @staticmethod
    def _error(message: str, response: LLMResponse) -> StructuredOutputError:
        return StructuredOutputError(message, response=response)
