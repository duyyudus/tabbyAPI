"""
A request's backend work ends with its response, however the response ends.

- DisconnectHandler.cleanup() runs each cleanup task exactly once, also when
  called concurrently (several choices of one request), and a failing task
  doesn't keep the rest from running.
- Work registered after cleanup ran (a choice still starting its job when the
  response was cancelled) is cleaned up at once instead of generating for
  nobody, and finishing a task after cleanup is not an error.
- Streamed chat and text completions cancel their per-choice tasks when the
  stream ends, shielded from the cancellation sse_starlette ends a stream with,
  so a choice still waiting to start never enqueues a job afterwards.
- A generation cancelled before it was registered as active surfaces its own
  error, not a KeyError from the container's bookkeeping.

The backend container is mocked, as in the other chat completion tests.
"""

import asyncio
import json
import pathlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import anyio

from common.networking import DisconnectHandler, finish_request_tasks
from endpoints.OAI.types.completion import CompletionRequest
from endpoints.OAI.utils import chat_completion as cc
from endpoints.OAI.utils import completion as oai_completion
from test_chat_completion_finish import http_request, make_request


def make_handler():
    async def receive():
        await asyncio.Event().wait()

    return DisconnectHandler(SimpleNamespace(receive=receive), "test request")


class Job:
    """Stands in for an AsyncJob: generates until cancelled."""

    def __init__(self):
        self.cancelled = False
        self.cancels = 0

    async def cancel(self):
        self.cancels += 1
        self.cancelled = True


class DisconnectHandlerCleanupTests(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_cleanups_run_each_task_once(self):
        handler = make_handler()
        jobs = [Job() for _ in range(3)]

        async def slow_cancel(job):
            await asyncio.sleep(0.01)
            await job.cancel()

        for job in jobs:
            await handler.add_cleanup_task(id(job), slow_cancel, (job,))
        await asyncio.gather(handler.cleanup(), handler.cleanup(), handler.cleanup())
        self.assertEqual([job.cancels for job in jobs], [1, 1, 1])
        self.assertFalse(handler.has_cleanup_task(id(jobs[0])))

    async def test_failing_task_does_not_skip_the_rest(self):
        handler = make_handler()
        job = Job()

        async def fail():
            raise RuntimeError("boom")

        await handler.add_cleanup_task("bad", fail, ())
        await handler.add_cleanup_task(id(job), job.cancel, ())
        await handler.cleanup()
        self.assertTrue(job.cancelled)

    async def test_late_registration_is_cleaned_up_at_once(self):
        handler = make_handler()
        await handler.cleanup()
        job = Job()
        await handler.add_cleanup_task(id(job), job.cancel, ())
        self.assertTrue(job.cancelled)
        self.assertFalse(handler.has_cleanup_task(id(job)))
        # Its consumer may still reach its own finish; that is not an error
        await handler.finish(id(job))

    async def test_finish_after_cleanup_is_not_an_error(self):
        handler = make_handler()
        job = Job()
        await handler.add_cleanup_task(id(job), job.cancel, ())
        await handler.cleanup()
        await handler.finish(id(job))
        self.assertEqual(job.cancels, 1)

    async def test_finish_before_cleanup_stays_strict(self):
        handler = make_handler()
        with self.assertRaises(KeyError):
            await handler.finish("never added")
        await handler.cleanup()

    async def test_cleanup_survives_a_cancelled_scope(self):
        # Callers that call cleanup() directly (continuations, the routers'
        # error paths) get the same protection as finish_request_tasks
        handler = make_handler()
        jobs = [Job(), Job()]

        async def cancel_slowly(job):
            await asyncio.sleep(0.01)
            await job.cancel()

        for job in jobs:
            await handler.add_cleanup_task(id(job), cancel_slowly, (job,))
        with anyio.CancelScope() as scope:
            scope.cancel()
            await handler.cleanup()
        self.assertEqual([job.cancels for job in jobs], [1, 1])

        # So does a task registered after cleanup, which runs at once
        late = Job()
        with anyio.CancelScope() as scope:
            scope.cancel()
            await handler.add_cleanup_task(id(late), cancel_slowly, (late,))
        self.assertTrue(late.cancelled)

    async def test_finish_request_tasks_survives_a_cancelled_scope(self):
        handler = make_handler()
        job = Job()
        await handler.add_cleanup_task(id(job), job.cancel, ())

        async def cancel_slowly():
            await asyncio.sleep(0.01)
            await job.cancel()

        await handler.add_cleanup_task("slow", cancel_slowly, ())
        waiting = asyncio.create_task(asyncio.Event().wait())
        with anyio.CancelScope() as scope:
            scope.cancel()
            await finish_request_tasks([waiting], handler)
        self.assertEqual(job.cancels, 2)
        self.assertTrue(waiting.cancelled())


def starting_container(gate: asyncio.Event, jobs: list, chunks=("Hello",)):
    """
    A mocked container whose choice 0 streams at once while every other choice
    waits on gate before enqueueing its job (a model load, prompt encoding or
    grammar compilation), then generates until the job is cancelled.
    """

    async def stream_generate(request_id, prompt, params, disconnect_handler, *args, **kwargs):
        if not request_id.endswith("-1"):
            for chunk in chunks:
                yield {"text": chunk, "token_ids": [1]}
            # Keeps generating: the stream is cancelled before this choice ends
            await asyncio.Event().wait()
        await gate.wait()
        job = Job()
        jobs.append(job)
        await disconnect_handler.add_cleanup_task(id(job), job.cancel, ())
        while not job.cancelled:
            await asyncio.sleep(0.005)
            yield {"text": "x", "token_ids": [1]}

    return SimpleNamespace(
        harmony=False,
        muse_glimmer=False,
        tool_format="qwen3_coder",
        reasoning=False,
        reasoning_start_token=None,
        reasoning_end_token=None,
        reasoning_budget_tokens=None,
        reasoning_budget_message=None,
        tool_calls_in_reasoning=True,
        start_in_reasoning="never",
        stream_tool_arguments=False,
        stream_generate=stream_generate,
        constrain_generation_output=lambda *a, **k: False,
        set_generation_phase=lambda *a, **k: True,
    )


class StreamCancelTests(unittest.IsolatedAsyncioTestCase):
    async def cancel_stream_after_first_chunk(self, stream, module, container):
        """Cancel the stream as sse_starlette does, by cancelling its task group."""

        first = asyncio.Event()

        async def consume():
            async for _ in stream:
                first.set()

        with patch.object(module, "model") as mocked:
            mocked.container = container
            with anyio.fail_after(3):
                async with anyio.create_task_group() as group:
                    group.start_soon(consume)
                    await first.wait()
                    group.cancel_scope.cancel()

    async def check_no_job_outlives_the_stream(self, make_stream, module):
        gate = asyncio.Event()
        jobs = []
        container = starting_container(gate, jobs)
        handler = make_handler()
        tasks_before = asyncio.all_tasks()
        await self.cancel_stream_after_first_chunk(make_stream(handler), module, container)

        # The choice that was still starting would now enqueue its job
        gate.set()
        for _ in range(20):
            await asyncio.sleep(0.005)
        self.assertTrue(all(job.cancelled for job in jobs), jobs)
        leftover = [
            task
            for task in asyncio.all_tasks() - tasks_before
            if task is not asyncio.current_task() and not task.done()
        ]
        self.assertEqual(leftover, [])

    async def test_chat_stream(self):
        data = make_request(stream=True, n=2, tools=None)

        def make_stream(handler):
            return cc.stream_generate_chat_completion(
                "PROMPT", None, data, http_request(), pathlib.Path("m"), handler
            )

        await self.check_no_job_outlives_the_stream(make_stream, cc)

    async def test_text_completion_stream(self):
        data = CompletionRequest(prompt="PROMPT", stream=True, n=2)

        def make_stream(handler):
            return oai_completion.stream_generate_completion(
                "PROMPT", data, http_request(), pathlib.Path("m"), handler
            )

        await self.check_no_job_outlives_the_stream(make_stream, oai_completion)

    async def test_job_registered_before_the_cancel_is_cancelled(self):
        gate = asyncio.Event()
        gate.set()
        jobs = []
        container = starting_container(gate, jobs)
        handler = make_handler()
        data = make_request(stream=True, n=2, tools=None)
        stream = cc.stream_generate_chat_completion(
            "PROMPT", None, data, http_request(), pathlib.Path("m"), handler
        )
        with patch.object(cc, "model") as mocked:
            mocked.container = container
            chunks = []
            async for item in stream:
                chunks.append(json.loads(item))
                if jobs and len(chunks) > 2:
                    break
            await stream.aclose()
        self.assertTrue(jobs)
        self.assertTrue(all(job.cancelled for job in jobs))


class ActiveJobBookkeepingTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancel_while_waiting_for_a_load_is_not_a_key_error(self):
        from backends.exllamav3.model import ExllamaV3Container

        container = ExllamaV3Container.__new__(ExllamaV3Container)
        container.load_lock = asyncio.Lock()
        container.load_condition = asyncio.Condition()
        container.active_job_ids = {}
        container.loaded = True
        await container.load_lock.acquire()

        async def consume():
            async for _ in container.stream_generate("rid", "PROMPT", None):
                pass

        task = asyncio.create_task(consume())
        await asyncio.sleep(0.01)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(container.active_job_ids, {})

    async def test_refused_during_unload_keeps_its_error(self):
        from backends.exllamav3.model import ExllamaV3Container

        container = ExllamaV3Container.__new__(ExllamaV3Container)
        container.load_lock = asyncio.Lock()
        container.load_condition = asyncio.Condition()
        container.active_job_ids = {"other": None}
        container.loaded = False

        with self.assertRaisesRegex(RuntimeError, "being unloaded"):
            async for _ in container.stream_generate("other", "PROMPT", None):
                pass
        # Another request's entry under the same id is left alone
        self.assertEqual(container.active_job_ids, {"other": None})


if __name__ == "__main__":
    unittest.main()
