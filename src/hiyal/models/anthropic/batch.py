from typing import Any
from ..bases import BatchItem, BatchJob, BatchStore, ConnectionOptions
from ..schemas import ResponseError


class AnthropicBatchStore(BatchStore):
    """Anthropic Message Batches, with the requests sent inline.

    Each request's ``custom_id`` is its position. Results come back in any
    order, and a job never fails as a whole: each request has its own outcome.
    """

    # ``messages.create`` arguments that are not part of the message itself;
    # they go on the call that creates the batch.
    call_arguments = frozenset({"extra_headers", "extra_query", "user_profile_id"})

    def submit(
        self, requests: list[dict[str, Any]], *, connection: ConnectionOptions
    ) -> str:
        arguments = self._create_args(requests)
        return self._api(connection).create(**arguments).id

    async def submit_async(
        self, requests: list[dict[str, Any]], *, connection: ConnectionOptions
    ) -> str:
        arguments = self._create_args(requests)
        return (await self._api(connection).create(**arguments)).id

    def check(self, job_id: str, *, connection: ConnectionOptions) -> BatchJob:
        return self._job(self._api(connection).retrieve(job_id))

    async def check_async(
        self, job_id: str, *, connection: ConnectionOptions
    ) -> BatchJob:
        return self._job(await self._api(connection).retrieve(job_id))

    def results(
        self, job: BatchJob, *, connection: ConnectionOptions
    ) -> list[BatchItem]:
        return [self._item(line) for line in self._api(connection).results(job.id_)]

    async def results_async(
        self, job: BatchJob, *, connection: ConnectionOptions
    ) -> list[BatchItem]:
        lines = await self._api(connection).results(job.id_)
        return [self._item(line) async for line in lines]

    def cancel(self, job_id: str, *, connection: ConnectionOptions) -> None:
        self._api(connection).cancel(job_id)

    async def cancel_async(self, job_id: str, *, connection: ConnectionOptions) -> None:
        await self._api(connection).cancel(job_id)

    def is_temporary(self, error: Exception) -> bool:
        from anthropic import APIConnectionError, APIStatusError

        if isinstance(error, APIStatusError):
            return self.is_temporary_status(error.status_code)
        return isinstance(error, APIConnectionError) or super().is_temporary(error)

    def _api(self, connection: ConnectionOptions) -> Any:
        return self.transport.client_for(connection).messages.batches

    @classmethod
    def _create_args(cls, requests: list[dict[str, Any]]) -> dict[str, Any]:
        if "workspace_id" in requests[0]:
            # Checking and cancelling would need it too, so it belongs on the client.
            raise ValueError(
                "batch cannot take workspace_id; set the anthropic-workspace-id "
                "header in the client's default_headers"
            )
        # Settings are shared, so every request has the same call arguments.
        arguments = {
            name: value
            for name, value in requests[0].items()
            if name in cls.call_arguments
        }
        arguments["requests"] = [
            {"custom_id": str(index), "params": cls._params(request)}
            for index, request in enumerate(requests)
        ]
        return arguments

    @classmethod
    def _params(cls, request: dict[str, Any]) -> dict[str, Any]:
        """The message's JSON body: the request without its call arguments, plus ``extra_body``."""
        params = {
            name: value
            for name, value in request.items()
            if name not in cls.call_arguments
        }
        extra_body = params.pop("extra_body", None) or {}
        return {**params, **extra_body}

    @staticmethod
    def _job(raw: Any) -> BatchJob:
        return BatchJob(id_=raw.id, finished=raw.processing_status == "ended", raw=raw)

    @staticmethod
    def _item(line: Any) -> BatchItem:
        result = line.result
        if result.type == "succeeded":
            return int(line.custom_id), result.message
        if result.type == "errored":
            error = result.error.error
            outcome = ResponseError(code=error.type, message=error.message)
        else:
            # "canceled" or "expired": the job ended before reaching this request.
            outcome = ResponseError(
                code=result.type,
                message=f"the request was not processed: {result.type}",
            )
        return int(line.custom_id), outcome
