from .response import LLMResponse


class StructuredOutputError(ValueError):
    """The answer does not fit the ``output_schema`` it was asked for.

    It was cut off, refused, is not JSON, leaves out a field, or breaks a rule
    of the class. ``response`` is the answer as it came, with its text and
    usage.
    """

    def __init__(self, message: str, *, response: LLMResponse) -> None:
        super().__init__(message)
        self.response = response
