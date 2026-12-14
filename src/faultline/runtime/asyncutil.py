"""Cancellation-safe waiting."""

import asyncio
from collections.abc import Coroutine
from typing import Any


async def finish[T](awaitable: Coroutine[Any, Any, T] | asyncio.Future[T]) -> T:
    """Wait for a step to complete even if cancelled, then re-raise the cancellation."""
    task = asyncio.ensure_future(awaitable)
    cancelled = False
    while not task.done():
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError:
            cancelled = True
    if cancelled:
        if not task.cancelled():
            task.exception()  # retrieved; cancellation takes precedence
        raise asyncio.CancelledError
    return task.result()
