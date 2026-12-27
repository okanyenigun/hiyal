from typing import Any
from ..bases import BatchItem, BatchJob, BatchStore, ConnectionOptions
from ..schemas import ResponseError


class GeminiBatchStore(BatchStore):
    """Gemini Developer API batch jobs, with the requests sent inline.

    Each request carries its position in ``metadata``, which Gemini returns
    with the response. Vertex AI reads batches only from Cloud Storage or
    BigQuery, so a Vertex client raises ``NotImplementedError``.
    """

    index_key = "hiyal_index"
    # The states in which Gemini no longer works on a job. An unknown state
    # counts as still running.
    finished_states = frozenset(
        {
            "JOB_STATE_SUCCEEDED",
            "JOB_STATE_PARTIALLY_SUCCEEDED",
            "JOB_STATE_FAILED",
            "JOB_STATE_CANCELLED",
            "JOB_STATE_EXPIRED",
            "JOB_STATE_PAUSED",
        }
    )

    def submit(
        self, requests: list[dict[str, Any]], *, connection: ConnectionOptions
    ) -> str:
        arguments = self._create_args(requests, connection)
        return self.transport.client.batches.create(**arguments).name

    async def submit_async(
        self, requests: list[dict[str, Any]], *, connection: ConnectionOptions
    ) -> str:
        arguments = self._create_args(requests, connection)
        return (await self.transport.client.aio.batches.create(**arguments)).name

    def check(self, job_id: str, *, connection: ConnectionOptions) -> BatchJob:
        arguments = self._job_args(job_id, connection)
        return self._job(job_id, self.transport.client.batches.get(**arguments))

    async def check_async(
        self, job_id: str, *, connection: ConnectionOptions
    ) -> BatchJob:
        arguments = self._job_args(job_id, connection)
        return self._job(
            job_id, await self.transport.client.aio.batches.get(**arguments)
        )

    def results(
        self, job: BatchJob, *, connection: ConnectionOptions
    ) -> list[BatchItem]:
        # Inline responses arrive inside the finished job, so nothing is fetched.
        return [
            (self._index(item, position), self._outcome(item))
            for position, item in enumerate(self._responses(job.raw))
        ]

    async def results_async(
        self, job: BatchJob, *, connection: ConnectionOptions
    ) -> list[BatchItem]:
        return self.results(job, connection=connection)

    def cancel(self, job_id: str, *, connection: ConnectionOptions) -> None:
        self.transport.client.batches.cancel(**self._job_args(job_id, connection))

    async def cancel_async(self, job_id: str, *, connection: ConnectionOptions) -> None:
        await self.transport.client.aio.batches.cancel(
            **self._job_args(job_id, connection)
        )

    def is_temporary(self, error: Exception) -> bool:
        from google.genai.errors import APIError

        if isinstance(error, APIError):
            return self.is_temporary_status(error.code)
        return super().is_temporary(error)

    # Request ---------------------------------------------------------------

    def _create_args(
        self, requests: list[dict[str, Any]], connection: ConnectionOptions
    ) -> dict[str, Any]:
        if self.transport.client.vertexai:
            raise NotImplementedError(
                "Gemini on Vertex AI has no batch API in Hiyal: it reads batches only "
                "from Cloud Storage or BigQuery"
            )
        source = [
            {
                # The model is the job's; every request in a batch shares it.
                **{key: value for key, value in request.items() if key != "model"},
                "metadata": {self.index_key: str(index)},
            }
            for index, request in enumerate(requests)
        ]
        return self.transport.with_connection(
            {"model": requests[0]["model"], "src": source}, connection
        )

    def _job_args(self, job_id: str, connection: ConnectionOptions) -> dict[str, Any]:
        return self.transport.with_connection({"name": job_id}, connection)

    # Results ---------------------------------------------------------------

    @classmethod
    def _job(cls, job_id: str, raw: Any) -> BatchJob:
        state = str(getattr(raw.state, "value", raw.state))
        finished = state in cls.finished_states
        error = None
        if finished and not cls._responses(raw):
            # The SDK leaves out the Developer API's reason, so the state may be all there is.
            message = raw.error.message if raw.error else None
            error = ResponseError(
                code=state,
                message=message or f"the job ended as {state} without results",
            )
        return BatchJob(id_=job_id, finished=finished, raw=raw, error=error)

    @staticmethod
    def _responses(raw: Any) -> list[Any]:
        return (raw.dest.inlined_responses if raw.dest else None) or []

    @classmethod
    def _index(cls, item: Any, position: int) -> int:
        """The request this item answers; Gemini keeps the request order, so its place is the fallback."""
        return int((item.metadata or {}).get(cls.index_key, position))

    @staticmethod
    def _outcome(item: Any) -> Any:
        if item.response is not None:
            return item.response
        error = item.error
        if error is None:
            return ResponseError(
                message="Gemini returned neither a response nor an error"
            )
        return ResponseError(
            code=None if error.code is None else str(error.code), message=error.message
        )
