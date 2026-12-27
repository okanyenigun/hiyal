import asyncio
import math
import sys
import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar
from ..schemas import ResponseError

if TYPE_CHECKING:
    from .transport import ConnectionOptions, Transport


# One prompt's outcome: its position, and the raw SDK response or its error.
BatchItem = tuple[int, Any]

T = TypeVar("T")


@dataclass(frozen=True)
class BatchJob:
    """One look at a provider's batch job.

    ``finished`` means the provider will not work on it any more, whether or
    not every prompt succeeded. ``error`` is set only when the job as a whole
    failed, so it has no results. ``raw`` is the SDK's job object.
    """

    id_: str
    finished: bool
    raw: Any
    error: ResponseError | None = None


class BatchStore(ABC):
    """One provider's batch API, built on its transport's SDK client.

    A transport returns one from ``create_batches`` when the provider has a
    batch API; otherwise ``Transport.batches`` is ``None``. Providers implement
    ``submit``, ``check``, ``results`` and ``cancel``, and ``clean_up`` if their
    jobs leave something behind; ``run`` puts them together and is the same for all.

    Every call takes the ``connection`` settings of the ``batch`` call it
    belongs to, as ``Transport.send`` does.
    """

    def __init__(self, transport: "Transport") -> None:
        self.transport = transport

    # Provider calls --------------------------------------------------------

    @abstractmethod
    def submit(
        self, requests: list[dict[str, Any]], *, connection: "ConnectionOptions"
    ) -> str:
        """Start one job for ``requests``, each tagged with its position, and return the job's ID.

        Raise before sending anything when the provider cannot run these
        requests in one job.
        """

    @abstractmethod
    async def submit_async(
        self, requests: list[dict[str, Any]], *, connection: "ConnectionOptions"
    ) -> str:
        """Async version of ``submit``."""

    @abstractmethod
    def check(self, job_id: str, *, connection: "ConnectionOptions") -> BatchJob:
        """Ask the provider how the job is doing."""

    @abstractmethod
    async def check_async(
        self, job_id: str, *, connection: "ConnectionOptions"
    ) -> BatchJob:
        """Async version of ``check``."""

    @abstractmethod
    def results(
        self, job: BatchJob, *, connection: "ConnectionOptions"
    ) -> list[BatchItem]:
        """The finished job's items, in any order.

        Each is a position and either the raw response, as the translator's
        ``parse_response`` takes it, or a ``ResponseError``.
        """

    @abstractmethod
    async def results_async(
        self, job: BatchJob, *, connection: "ConnectionOptions"
    ) -> list[BatchItem]:
        """Async version of ``results``."""

    @abstractmethod
    def cancel(self, job_id: str, *, connection: "ConnectionOptions") -> None:
        """Ask the provider to stop the job."""

    @abstractmethod
    async def cancel_async(
        self, job_id: str, *, connection: "ConnectionOptions"
    ) -> None:
        """Async version of ``cancel``."""

    def clean_up(self, job: BatchJob, *, connection: "ConnectionOptions") -> None:
        """Delete what a finished job leaves at the provider; nothing by default.

        Called once the results are read, or when the job failed. Its errors
        are ignored, since the results matter more than the leftovers.
        """

    async def clean_up_async(
        self, job: BatchJob, *, connection: "ConnectionOptions"
    ) -> None:
        """Async version of ``clean_up``."""

    def is_temporary(self, error: Exception) -> bool:
        """Whether ``error`` may go away by itself, such as a lost connection.

        ``run`` keeps asking about the job through temporary errors and gives
        up on any other. Providers override this to add their SDK's errors.
        """
        # The SDKs do not wrap every error of the HTTP library they use.
        libraries = {
            "httpx": "TransportError",
            "httpx2": "TransportError",
            "aiohttp": "ClientConnectionError",
        }
        network_errors = tuple(
            getattr(sys.modules[library], name)
            for library, name in libraries.items()
            if library in sys.modules
        )
        return isinstance(error, (ConnectionError, TimeoutError, *network_errors))

    @staticmethod
    def is_temporary_status(status: int) -> bool:
        """Whether an HTTP status means "try later": a timeout, a rate limit or a server error."""
        return status in (408, 429) or status >= 500

    # Running a job ---------------------------------------------------------

    def run(
        self,
        requests: list[dict[str, Any]],
        *,
        connection: "ConnectionOptions",
        poll_interval: float,
        max_wait: float | None,
    ) -> tuple[BatchJob, list[BatchItem]]:
        """Submit ``requests``, wait for the job to finish and return it with its items.

        Temporary errors, such as a lost connection, do not end the wait: the
        job runs at the provider, so asking again later is enough. If the wait
        ends early for another reason (``max_wait``, Ctrl-C, a lasting error),
        the job is cancelled, so it does not keep running unattended. Every
        exception raised after submitting names the job.
        """
        job_id = self.submit(requests, connection=connection)
        deadline = self._deadline(max_wait)

        def patiently(call: Callable[[], T]) -> T:
            while True:
                try:
                    return call()
                except Exception as error:
                    if not self.is_temporary(error):
                        raise
                    pause = self._pause(job_id, poll_interval, deadline)
                time.sleep(pause)

        try:
            while not (
                job := patiently(lambda: self.check(job_id, connection=connection))
            ).finished:
                time.sleep(self._pause(job_id, poll_interval, deadline))
        except BaseException as error:
            try:
                self.cancel(job_id, connection=connection)
            except Exception as failure:
                self._note_cancel_failed(error, job_id, failure)
            else:
                self._note_cancelled(error, job_id)
            raise
        items: list[BatchItem] = []
        if job.error is None:
            try:
                items = patiently(lambda: self.results(job, connection=connection))
            except BaseException as error:
                self._note_unread(error, job_id)
                raise
        with suppress(Exception):
            self.clean_up(job, connection=connection)
        return job, items

    async def run_async(
        self,
        requests: list[dict[str, Any]],
        *,
        connection: "ConnectionOptions",
        poll_interval: float,
        max_wait: float | None,
    ) -> tuple[BatchJob, list[BatchItem]]:
        """Async version of ``run``; cancelling the task cancels the job too."""
        job_id = await self.submit_async(requests, connection=connection)
        deadline = self._deadline(max_wait)

        async def patiently(call: Callable[[], Awaitable[T]]) -> T:
            while True:
                try:
                    return await call()
                except Exception as error:
                    if not self.is_temporary(error):
                        raise
                    pause = self._pause(job_id, poll_interval, deadline)
                await asyncio.sleep(pause)

        try:
            while not (
                job := await patiently(
                    lambda: self.check_async(job_id, connection=connection)
                )
            ).finished:
                await asyncio.sleep(self._pause(job_id, poll_interval, deadline))
        except BaseException as error:
            try:
                await self.cancel_async(job_id, connection=connection)
            except Exception as failure:
                self._note_cancel_failed(error, job_id, failure)
            else:
                self._note_cancelled(error, job_id)
            raise
        items: list[BatchItem] = []
        if job.error is None:
            try:
                items = await patiently(
                    lambda: self.results_async(job, connection=connection)
                )
            except BaseException as error:
                self._note_unread(error, job_id)
                raise
        with suppress(Exception):
            await self.clean_up_async(job, connection=connection)
        return job, items

    @staticmethod
    def validate_wait(poll_interval: float, max_wait: float | None) -> None:
        """Raise ``ValueError`` for waiting settings that make no sense."""
        if not math.isfinite(poll_interval) or poll_interval <= 0:
            raise ValueError("poll_interval must be a positive number of seconds")
        if max_wait is not None and (not math.isfinite(max_wait) or max_wait < 0):
            raise ValueError(
                "max_wait must be a non-negative number of seconds, or None for no limit"
            )

    @staticmethod
    def _deadline(max_wait: float | None) -> float | None:
        return None if max_wait is None else time.monotonic() + max_wait

    @staticmethod
    def _pause(job_id: str, poll_interval: float, deadline: float | None) -> float:
        """Seconds to sleep before the next check; raises ``TimeoutError`` past the deadline."""
        if deadline is None:
            return poll_interval
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"batch job {job_id} did not return its results within max_wait"
            )
        return min(poll_interval, remaining)

    @staticmethod
    def _note_cancelled(error: BaseException, job_id: str) -> None:
        error.add_note(f"Batch job {job_id} was cancelled.")

    @staticmethod
    def _note_cancel_failed(
        error: BaseException, job_id: str, failure: Exception
    ) -> None:
        error.add_note(
            f"Batch job {job_id} could not be cancelled and may still be running: {failure}"
        )

    @staticmethod
    def _note_unread(error: BaseException, job_id: str) -> None:
        error.add_note(
            f"Batch job {job_id} finished, but its results could not be read."
        )
