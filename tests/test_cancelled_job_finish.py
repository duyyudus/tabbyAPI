"""
A job that ends without an EOS result (cancelled by an unload that doesn't wait
for jobs, from the status page, or noticed while merging queued results) must
still finish the response when a caller awaits it: otherwise a streaming client
is left open forever, and a non-streaming one gets partial text as complete.
Nothing is sent once the client is gone or the request was cleaned up.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("exllamav3")

import torch  # noqa: E402
from exllamav3.generator.async_generator import (  # noqa: E402
    _CANCELLED_SENTINEL,
    AsyncJob as EngineAsyncJob,
)

import backends.exllamav3.model as model_module  # noqa: E402
from backends.exllamav3.model import ExllamaV3Container  # noqa: E402
from common.networking import DisconnectHandler  # noqa: E402
from common.sampling import BaseSamplerRequest  # noqa: E402

# What exllamav3's AsyncGenerator.cancel() puts in a job's queue
CANCELLED_SENTINEL = object()


def streaming(text, eos=False):
    return {"stage": "streaming", "text": text, "token_ids": [1] * len(text), "eos": eos}


class FakeAsyncJob:
    """Yields its results, then stops without EOS, as a cancelled AsyncJob does."""

    def __init__(self, results, queued=(), on_end=None):
        self.results = list(results)
        self.queue = asyncio.Queue()
        for item in queued:
            self.queue.put_nowait(item)
        self.on_end = on_end
        self.cancelled = False
        self.job = SimpleNamespace()

    async def cancel(self):
        self.cancelled = True

    async def __aiter__(self):
        for result in self.results:
            await asyncio.sleep(0)
            yield result
        if self.on_end is not None:
            self.on_end()


class FakeJobStatus:
    cancel_requested = False
    finish_reason = None

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def make_container():
    container = ExllamaV3Container.__new__(ExllamaV3Container)
    container.tokenizer = SimpleNamespace(bos_token="", eos_token_id=2)
    container.hf_model = SimpleNamespace(add_bos_token=lambda: False, eos_tokens=lambda: [2])
    container.bos_token_id = None
    container.config = SimpleNamespace(eos_token_id_list=[2])
    container.max_seq_len = 4096
    container.cache = SimpleNamespace(max_num_tokens=4096)
    container.generator = SimpleNamespace(generator=SimpleNamespace(max_draft_tokens=0))
    container.active_job_ids = {}
    container.job_phases = {}
    container.encode_prompt = lambda prompt, **kwargs: torch.zeros((1, 5), dtype=torch.long)
    container.job_max_rq_tokens = lambda max_tokens: None
    return container


def make_disconnect_handler():
    async def receive():
        await asyncio.Event().wait()

    return DisconnectHandler(SimpleNamespace(receive=receive), "test request")


def run(make_job):
    """Drive generate_gen over the job make_job(disconnect_handler) builds; return its chunks."""

    return asyncio.run(_run(make_job))


async def _run(make_job):
    disconnect_handler = make_disconnect_handler()
    job = make_job(disconnect_handler)
    container = make_container()
    sampler_builder = SimpleNamespace(build=lambda greedy: "sampler", settings=[])
    with (
        patch.object(model_module, "AsyncJob", lambda *args, **kwargs: job),
        patch.object(model_module.ExllamaV3SamplerBuilder, "from_params") as from_params,
        patch.object(model_module.status_display, "add_job", lambda *a: FakeJobStatus()),
        patch.object(model_module.status_display, "remove_job", lambda *a: None),
        patch.object(model_module, "log_request_start", lambda *a: None),
        patch.object(model_module, "log_metrics", lambda *a: None),
        patch.object(model_module.MetricsManager, "record_finish", lambda *a: None),
    ):
        from_params.return_value = sampler_builder

        async def collect():
            return [
                chunk
                async for chunk in container.generate_gen(
                    "req", "PROMPT", BaseSamplerRequest(), disconnect_handler, label="test"
                )
            ]

        # A generation that waits for a result that never comes fails here
        chunks = await asyncio.wait_for(collect(), 5)
    await disconnect_handler.cleanup()
    return chunks


def engine_job_after_close(results):
    """
    An exllamav3 AsyncJob on its own iterator, its queue as AsyncGenerator.close()
    leaves it: the results, then the cancellation sentinel, with the job not
    flagged cancelled.
    """

    job = EngineAsyncJob.__new__(EngineAsyncJob)
    job.queue = asyncio.Queue()
    job.cancelled = False
    job.job = SimpleNamespace()

    async def cancel(async_job):
        pass

    job.generator = SimpleNamespace(cancel=cancel)
    for result in results:
        job.queue.put_nowait(result)
    job.queue.put_nowait(_CANCELLED_SENTINEL)
    return job


def test_server_cancel_finishes_with_abort():
    # e.g. /v1/model/unload cancels the job: the iterator just stops
    chunks = run(lambda dh: FakeAsyncJob([streaming("Hel"), streaming("lo")]))

    assert "".join(c.get("text", "") for c in chunks) == "Hello"
    finish = chunks[-1]
    assert finish["finish_reason"] == "abort"
    assert finish["eos_reason"] == "cancelled"
    assert finish["gen_tokens"] == 5
    assert finish["full_text"] == "Hello"


def test_cancel_seen_while_merging_results_still_finishes():
    # The cancellation sentinel turns up while queued results are merged;
    # this used to raise a CancelledError the backend swallowed, ending the
    # generation with no finish at all
    chunks = run(
        lambda dh: FakeAsyncJob([streaming("A")], queued=[streaming("B"), CANCELLED_SENTINEL])
    )

    assert "".join(c.get("text", "") for c in chunks) == "AB"
    assert chunks[-1]["finish_reason"] == "abort"


def test_nothing_sent_once_the_client_is_gone():
    def job(disconnect_handler):
        def client_leaves():
            disconnect_handler.disconnected = True

        return FakeAsyncJob([streaming("Hi")], on_end=client_leaves)

    chunks = run(job)

    assert [c.get("finish_reason") for c in chunks] == [None]


def test_nothing_sent_after_request_cleanup():
    # The request's own cleanup cancelled the job (e.g. another choice of the
    # same request failed): nobody reads the stream, and the strict
    # DisconnectHandler.finish() must not be called for a task it already ran
    def job(disconnect_handler):
        def request_cleaned_up():
            disconnect_handler.cleanup_tasks = {}

        return FakeAsyncJob([streaming("Hi")], on_end=request_cleaned_up)

    chunks = run(job)

    assert [c.get("finish_reason") for c in chunks] == [None]


def test_engine_close_with_queued_results_finishes():
    # The sentinel is drained with the queued results. The job's iterator, not
    # flagged cancelled, would wait on its empty queue for good
    chunks = run(lambda dh: engine_job_after_close([streaming("A"), streaming("B")]))

    assert "".join(c.get("text", "") for c in chunks) == "AB"
    assert chunks[-1]["finish_reason"] == "abort"
