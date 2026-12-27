from .response import LLMResponse


class QueryManyError(Exception):
    """Some or all prompts of a ``query_many`` call failed.

    What did succeed is kept: ``responses`` has one slot per prompt, in prompt
    order, with ``None`` where the prompt failed, and ``errors`` has the
    exception ``query`` would have raised for each of those positions.
    """

    def __init__(
        self,
        message: str,
        *,
        responses: list[LLMResponse | None],
        errors: dict[int, Exception],
    ) -> None:
        super().__init__(message)
        self.responses = responses
        self.errors = errors
