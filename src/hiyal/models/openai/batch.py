import json
from contextlib import suppress
from typing import Any
from ..bases import BatchItem, BatchJob, BatchStore, ConnectionOptions
from ..schemas import ResponseError


class OpenAIBatchStore(BatchStore):
    """OpenAI Batch API: requests go in, and answers come out, as JSONL files.

    Each line's ``custom_id`` is the request's position. Answers and failed
    requests come back in two separate files. The files are deleted once they
    have been read; those of a job that was given up on expire by themselves.
    """

    finished_states = frozenset({"completed", "failed", "expired", "cancelled"})
    # SDK arguments that are not part of the request's JSON body.
    call_arguments = frozenset({"extra_headers", "extra_query"})
    # 30 days, the longest OpenAI allows and its default for the input file.
    output_expires_after = {"anchor": "created_at", "seconds": 2_592_000}

    def submit(
        self, requests: list[dict[str, Any]], *, connection: ConnectionOptions
    ) -> str:
        endpoint, upload = self._input(requests)
        client = self.transport.client_for(connection)
        file = client.files.create(file=upload, purpose="batch")
        try:
            return client.batches.create(
                **self._create_args(requests, endpoint, file.id)
            ).id
        except BaseException:
            with suppress(Exception):
                client.files.delete(file.id)
            raise

    async def submit_async(
        self, requests: list[dict[str, Any]], *, connection: ConnectionOptions
    ) -> str:
        endpoint, upload = self._input(requests)
        client = self.transport.client_for(connection)
        file = await client.files.create(file=upload, purpose="batch")
        try:
            arguments = self._create_args(requests, endpoint, file.id)
            return (await client.batches.create(**arguments)).id
        except BaseException:
            with suppress(Exception):
                await client.files.delete(file.id)
            raise

    def check(self, job_id: str, *, connection: ConnectionOptions) -> BatchJob:
        client = self.transport.client_for(connection)
        return self._job(client.batches.retrieve(job_id))

    async def check_async(
        self, job_id: str, *, connection: ConnectionOptions
    ) -> BatchJob:
        client = self.transport.client_for(connection)
        return self._job(await client.batches.retrieve(job_id))

    def results(
        self, job: BatchJob, *, connection: ConnectionOptions
    ) -> list[BatchItem]:
        client = self.transport.client_for(connection)
        items: list[BatchItem] = []
        for file_id in self._result_files(job.raw):
            items += self._items(client.files.content(file_id).content)
        return items

    async def results_async(
        self, job: BatchJob, *, connection: ConnectionOptions
    ) -> list[BatchItem]:
        client = self.transport.client_for(connection)
        items: list[BatchItem] = []
        for file_id in self._result_files(job.raw):
            items += self._items((await client.files.content(file_id)).content)
        return items

    def cancel(self, job_id: str, *, connection: ConnectionOptions) -> None:
        self.transport.client_for(connection).batches.cancel(job_id)

    async def cancel_async(self, job_id: str, *, connection: ConnectionOptions) -> None:
        await self.transport.client_for(connection).batches.cancel(job_id)

    def clean_up(self, job: BatchJob, *, connection: ConnectionOptions) -> None:
        client = self.transport.client_for(connection)
        for file_id in [job.raw.input_file_id, *self._result_files(job.raw)]:
            client.files.delete(file_id)

    async def clean_up_async(
        self, job: BatchJob, *, connection: ConnectionOptions
    ) -> None:
        client = self.transport.client_for(connection)
        for file_id in [job.raw.input_file_id, *self._result_files(job.raw)]:
            await client.files.delete(file_id)

    def is_temporary(self, error: Exception) -> bool:
        from openai import APIConnectionError, APIStatusError

        if isinstance(error, APIStatusError):
            return self.is_temporary_status(error.status_code)
        return isinstance(error, APIConnectionError) or super().is_temporary(error)

    # Request ---------------------------------------------------------------

    @classmethod
    def _input(cls, requests: list[dict[str, Any]]) -> tuple[str, tuple[str, bytes]]:
        """The job's endpoint and its JSONL file, raising if the requests need two endpoints."""
        endpoints = {cls._endpoint(request) for request in requests}
        if len(endpoints) > 1:
            raise ValueError(
                "OpenAI runs a batch on one endpoint, but prompts with audio need Chat "
                "Completions and the others use Responses; send them as two batches"
            )
        endpoint = endpoints.pop()
        lines = (
            json.dumps(
                {
                    "custom_id": str(index),
                    "method": "POST",
                    "url": endpoint,
                    "body": cls._body(request),
                }
            )
            for index, request in enumerate(requests)
        )
        return endpoint, ("batch.jsonl", "\n".join(lines).encode())

    @staticmethod
    def _endpoint(request: dict[str, Any]) -> str:
        # As in OpenAITransport.call: only Chat Completions requests have messages.
        return "/v1/chat/completions" if "messages" in request else "/v1/responses"

    @classmethod
    def _body(cls, request: dict[str, Any]) -> dict[str, Any]:
        """The request's JSON body: without its call arguments, plus ``extra_body``."""
        body = {
            name: value
            for name, value in request.items()
            if name not in cls.call_arguments and name != "stream_options"
        }
        extra_body = body.pop("extra_body", None) or {}
        return {**body, **extra_body}

    @classmethod
    def _create_args(
        cls, requests: list[dict[str, Any]], endpoint: str, file_id: str
    ) -> dict[str, Any]:
        # Settings are shared, so every request has the same call arguments.
        shared = {
            name: value
            for name, value in requests[0].items()
            if name in cls.call_arguments
        }
        return {
            **shared,
            "input_file_id": file_id,
            "endpoint": endpoint,
            "completion_window": "24h",
            "output_expires_after": cls.output_expires_after,
        }

    # Results ---------------------------------------------------------------

    @classmethod
    def _job(cls, raw: Any) -> BatchJob:
        finished = raw.status in cls.finished_states
        error = None
        # An expired or cancelled job still has the answers it got to.
        if finished and not cls._result_files(raw):
            error = cls._job_error(raw)
        return BatchJob(id_=raw.id, finished=finished, raw=raw, error=error)

    @staticmethod
    def _job_error(raw: Any) -> ResponseError:
        """Why the job has no results; OpenAI lists the input lines it refused, counting from 1."""
        reasons = (raw.errors.data if raw.errors else None) or []
        if not reasons:
            return ResponseError(
                code=raw.status,
                message=f"the job ended as {raw.status} without results",
            )
        first = reasons[0]
        where = f"prompt {first.line - 1}: " if first.line else ""
        return ResponseError(code=first.code, message=f"{where}{first.message}")

    @staticmethod
    def _result_files(raw: Any) -> list[str]:
        return [
            file_id for file_id in (raw.output_file_id, raw.error_file_id) if file_id
        ]

    @classmethod
    def _items(cls, content: bytes) -> list[BatchItem]:
        return [
            cls._item(json.loads(line)) for line in content.split(b"\n") if line.strip()
        ]

    @classmethod
    def _item(cls, line: dict[str, Any]) -> BatchItem:
        from openai.types.chat import ChatCompletion
        from openai.types.responses import Response

        index = int(line["custom_id"])
        response = line.get("response") or {}
        status, body = response.get("status_code"), response.get("body")
        if status == 200 and isinstance(body, dict):
            model = (
                ChatCompletion if body.get("object") == "chat.completion" else Response
            )
            # As the SDK does for its own responses: typed, but without rejecting surprises.
            return index, model.construct(**body)
        error = (
            line.get("error")
            or (body.get("error") if isinstance(body, dict) else None)
            or {}
        )
        return index, ResponseError(
            code=error.get("code") or error.get("type"),
            message=error.get("message") or f"OpenAI answered with status {status}",
            retryable=None if status is None else cls.is_temporary_status(status),
        )
