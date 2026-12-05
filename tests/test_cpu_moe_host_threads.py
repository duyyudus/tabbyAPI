"""With CPU MoE offload the server process's torch thread pool follows the cores the engine leaves it."""

import torch

from backends.exllamav3 import utils


def test_cap_defaults_to_one_host_core(monkeypatch):
    monkeypatch.delenv("EXL3_MOE_HOST_CORES", raising=False)
    assert utils.cpu_moe_host_thread_cap() == 1


def test_cap_follows_host_cores_env(monkeypatch):
    monkeypatch.setenv("EXL3_MOE_HOST_CORES", "3")
    assert utils.cpu_moe_host_thread_cap() == 3


def test_no_cap_when_host_is_unconfined(monkeypatch):
    monkeypatch.setenv("EXL3_MOE_HOST_CORES", "0")
    assert utils.cpu_moe_host_thread_cap() is None
    monkeypatch.setattr(torch, "set_num_threads", lambda n: (_ for _ in ()).throw(AssertionError))
    assert utils.cap_host_torch_threads() is None


def test_unreadable_env_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("EXL3_MOE_HOST_CORES", "many")
    assert utils.cpu_moe_host_thread_cap() == 1


def test_threads_lowered_and_previous_count_returned(monkeypatch):
    monkeypatch.delenv("EXL3_MOE_HOST_CORES", raising=False)
    calls = []
    monkeypatch.setattr(torch, "get_num_threads", lambda: 16)
    monkeypatch.setattr(torch, "set_num_threads", calls.append)
    assert utils.cap_host_torch_threads() == 16
    assert calls == [1]


def test_threads_never_raised(monkeypatch):
    monkeypatch.setenv("EXL3_MOE_HOST_CORES", "4")
    calls = []
    monkeypatch.setattr(torch, "get_num_threads", lambda: 2)
    monkeypatch.setattr(torch, "set_num_threads", calls.append)
    assert utils.cap_host_torch_threads() is None
    assert calls == []


def unloading_container(model_unload):
    """A container far enough through loading for unload() to release it."""

    import asyncio
    from types import SimpleNamespace

    from backends.exllamav3.model import ExllamaV3Container

    container = ExllamaV3Container.__new__(ExllamaV3Container)
    container.load_lock = asyncio.Lock()
    container.load_condition = asyncio.Condition()
    container.active_job_ids = {}
    container.generator = None
    container.model = SimpleNamespace(unload=model_unload)
    container.use_draft_model = False
    container.use_vision = False
    container.host_torch_threads = 16
    return container


def test_unload_restores_threads_even_when_releasing_fails(monkeypatch):
    import asyncio

    import pytest

    import backends.exllamav3.model as model_module

    pytest.importorskip("exllamav3")
    calls = []
    monkeypatch.setattr(torch, "set_num_threads", calls.append)
    monkeypatch.setattr(model_module, "clear_image_embedding_cache", lambda: None)

    def fail():
        raise RuntimeError("CUDA error while unloading")

    container = unloading_container(fail)
    with pytest.raises(RuntimeError):
        asyncio.run(container.unload(skip_wait=True))
    assert calls == [16]
    assert container.host_torch_threads is None
    assert not container.load_lock.locked()


def test_unload_that_never_starts_keeps_the_cap(monkeypatch):
    # Cancelled while waiting for the load lock: the model is still loaded and
    # its expert worker still confines the process
    import asyncio

    import pytest

    pytest.importorskip("exllamav3")
    calls = []
    monkeypatch.setattr(torch, "set_num_threads", calls.append)
    container = unloading_container(lambda: None)

    async def wait_for_jobs(skip_wait):
        raise asyncio.CancelledError()

    container.wait_for_jobs = wait_for_jobs
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(container.unload())
    assert calls == []
    assert container.host_torch_threads == 16
