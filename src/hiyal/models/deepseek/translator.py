import json
from typing import Any
from ..bases import OutputSchema
from ..openai import ChatCompletionsTranslator
from ..schemas import LLMConfig, ThinkingConfig
from ...utility import Dicts


class DeepSeekTranslator(ChatCompletionsTranslator):
    """Translates for DeepSeek's OpenAI-compatible Chat Completions API.

    Responses and streams are parsed by ``ChatCompletionsTranslator``.
    """

    supports_thinking_budget = False

    def build_request(self, config: LLMConfig) -> dict[str, Any]:
        params = super().build_request(config)
        params.pop("system_prompt", None)
        params["messages"] = self.chat_messages(config)
        prompt = config.user_prompt
        if prompt is not None and prompt.has_media:
            # Image input works only on DeepSeek's vision model
            # (deepseek-v4-flash-vision-exp); other models reject the request.
            params["messages"][-1]["content"] = self.chat_user_content(prompt)
        if config.output_schema is not None:
            self._show_schema(
                params["messages"][-1], OutputSchema(config.output_schema)
            )
        if params.pop("top_k", None) is not None:
            raise ValueError("DeepSeek does not support top_k")
        self.require_text_only(params)
        return params

    def apply_output_schema(self, params: dict[str, Any], schema: OutputSchema) -> None:
        """Ask for JSON; ``build_request`` puts the schema itself in the prompt.

        DeepSeek cannot enforce a schema. It accepts one in ``response_format``
        but then leaves out fields now and then, which it did not do with the
        schema at the end of the prompt (measured on 2026-12-28).
        """
        self.refuse_native_schema(params, "response_format")
        params["response_format"] = {"type": "json_object"}

    @staticmethod
    def _show_schema(message: dict[str, Any], schema: OutputSchema) -> None:
        """Add ``schema`` at the end of the user message."""
        text = (
            "Answer with one JSON object that fits this JSON schema, with every one of "
            f"its fields, and nothing else:\n{json.dumps(schema.json_schema, ensure_ascii=False)}"
        )
        if isinstance(message["content"], str):
            message["content"] += f"\n\n{text}"
        else:
            message["content"].append({"type": "text", "text": text})

    def apply_thinking(
        self, params: dict[str, Any], thinking: ThinkingConfig, model: str
    ) -> None:
        """Write DeepSeek's ``extra_body.thinking`` and ``reasoning_effort`` into ``params``."""
        body = Dicts.get(params, "extra_body", copy=True)
        options = {**Dicts.get(body, "thinking", copy=True), **thinking.others}
        if thinking.mode is not None:
            options["type"] = thinking.mode
        if thinking.mode == "disabled":
            params.pop("reasoning_effort", None)
        elif thinking.effort is not None:
            # DeepSeek documents medium as a compatibility alias for high.
            params["reasoning_effort"] = (
                "high" if thinking.effort == "medium" else thinking.effort
            )
        if options:
            body["thinking"] = options
            params["extra_body"] = body
