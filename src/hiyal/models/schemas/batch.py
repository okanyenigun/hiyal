from .output_schema import StructuredOutputError
from .response import LLMResponse, ResponseError


class BatchError(Exception):
    """Some or all prompts of a batch got no response.

    What did succeed is kept: ``responses`` has one slot per prompt, in prompt
    order, with ``None`` where the prompt failed, and ``errors`` says why for
    each of those positions: a ``ResponseError``, or a ``StructuredOutputError``
    with the answer when there is one but it does not fit the call's
    ``output_schema``. ``job_id`` is the provider's ID for the job.
    """

    def __init__(
        self,
        message: str,
        *,
        job_id: str,
        responses: list[LLMResponse | None],
        errors: dict[int, ResponseError | StructuredOutputError],
    ) -> None:
        super().__init__(message)
        self.job_id = job_id
        self.responses = responses
        self.errors = errors
