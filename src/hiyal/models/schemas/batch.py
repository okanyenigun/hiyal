from .response import LLMResponse, ResponseError


class BatchError(Exception):
    """Some or all prompts of a batch got no response.

    What did succeed is kept: ``responses`` has one slot per prompt, in prompt
    order, with ``None`` where the prompt failed, and ``errors`` says why for
    each of those positions. ``job_id`` is the provider's ID for the job.
    """

    def __init__(
        self,
        message: str,
        *,
        job_id: str,
        responses: list[LLMResponse | None],
        errors: dict[int, ResponseError],
    ) -> None:
        super().__init__(message)
        self.job_id = job_id
        self.responses = responses
        self.errors = errors
