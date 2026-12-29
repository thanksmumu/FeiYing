"""Interruptible token streams shared by the Web and Arena runners."""

from __future__ import annotations

import asyncio
from typing import Any, AsyncIterable, Generic, Optional, TypeVar

Token = TypeVar("Token")
_NO_EVENT = object()


class StreamInterrupted(Exception):
    """The next user event superseded this generation. The payload is unchanged."""

    def __init__(self, item: Any) -> None:
        super().__init__("generation superseded by user input")
        self.item = item


async def _wait_until_readable(queue: asyncio.Queue) -> None:
    """Wake up on a FIFO event without reserving it during an action.

    asyncio.Queue has no wait-readable operation. Return the head immediately,
    rotating any simultaneous arrivals behind it. There is no await between
    get and put, so even a bounded queue has a free slot and cancellation
    cannot lose an event. Only poll() consumes an interrupt.
    """
    head = await queue.get()
    following = queue.qsize()
    queue.put_nowait(head)
    queue.task_done()
    for _ in range(following):
        queue.put_nowait(queue.get_nowait())
        queue.task_done()


class InterruptibleStream(Generic[Token]):
    """Single-consumer, one-shot async context manager for a model response.

    Use `async for` inside `async with`. Call `poll()` immediately before each
    action, including any final unterminated line. An event wins ties with a
    token or EOF. Catch StreamInterrupted *outside* the context to discard
    unexecuted directives and the parser tail. Already-running actions are
    never cancelled here.
    """

    def __init__(self, source: AsyncIterable[Token], queue: Optional[asyncio.Queue] = None):
        self._source = source.__aiter__()
        self._queue = queue
        self._event: Optional[asyncio.Task] = None
        self._token: Optional[asyncio.Future] = None
        self._item: Any = _NO_EVENT
        self._closed = False

    async def __aenter__(self) -> InterruptibleStream[Token]:
        return self

    def __aiter__(self) -> InterruptibleStream[Token]:
        return self

    def poll(self) -> None:
        """Consume and acknowledge one event, including a falsy payload."""
        if self._item is not _NO_EVENT:
            raise StreamInterrupted(self._item)
        if self._queue is None or self._closed:
            return
        try:
            item = self._queue.get_nowait()
        except asyncio.QueueEmpty:
            return
        self._queue.task_done()
        self._item = item
        raise StreamInterrupted(item)

    async def pause(self, seconds: float) -> None:
        """Wait for a model WAIT directive, waking early on a user update."""
        self.poll()
        if self._queue is None:
            await asyncio.sleep(seconds)
            return
        if self._event is None:
            self._event = asyncio.create_task(_wait_until_readable(self._queue))
        await asyncio.wait((self._event,), timeout=seconds)
        self.poll()

    async def __anext__(self) -> Token:
        if self._closed:
            raise StopAsyncIteration
        self.poll()
        if self._queue is None:
            return await self._source.__anext__()
        # Keep exactly one getter alive between tokens, including while the
        # caller is executing an action. Never overwrite a completed getter.
        if self._event is None:
            self._event = asyncio.create_task(_wait_until_readable(self._queue))
        self._token = asyncio.ensure_future(self._source.__anext__())
        await asyncio.wait((self._event, self._token), return_when=asyncio.FIRST_COMPLETED)
        if self._event.done():
            self._event.result()
        self.poll()
        token, self._token = self._token, None
        return token.result()

    async def __aexit__(self, exc_type, exc, tb) -> None:
        try:
            if exc_type is None:
                # An early break can skip the next __anext__.
                self.poll()
        finally:
            self._closed = True
            tasks = [f for f in (self._event, self._token) if f is not None]
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            self._event = self._token = None
            close = getattr(self._source, "aclose", None)
            if close is not None:
                try:
                    await close()
                except Exception:
                    # A disconnected HTTP stream can fail during cleanup.
                    # Keep the original failure or the winning user event.
                    if exc_type is None and self._item is _NO_EVENT:
                        raise
