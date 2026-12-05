"""tools/tune_gpu_split.py: test prompt lengths, failure handling, the expert search's floor,
budget lowering and process cleanup, with the server, nvidia-smi and the prompt builder faked."""

import importlib.util
import io
import json
import pathlib
import subprocess
import sys
import urllib.error
from http.client import IncompleteRead
from types import SimpleNamespace

import pytest

TOOL = pathlib.Path(__file__).resolve().parent.parent / "tools" / "tune_gpu_split.py"
_spec = importlib.util.spec_from_file_location("tune_gpu_split", TOOL)
tune = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tune)

GPUS = [dict(index=0, name="a", total=24576, used=0), dict(index=1, name="b", total=24576, used=0)]
OOM_LINE = (
    "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB. "
    "GPU 1 has a total capacity of 23.56 GiB of which 1.06 GiB is free.\n"
)


def make_args(**kw):
    args = dict(
        load_timeout=10,
        decode_tokens=64,
        max_experts=256,
        step=8,
        resolution=1,
        margin_mib=512,
        max_rounds=6,
    )
    args.update(kw)
    return SimpleNamespace(**args)


# --- Test prompt lengths ---------------------------------------------------------------------


def test_parse_test_tokens():
    assert tune.parse_test_tokens("65536,max") == ["65536", "max"]
    assert tune.parse_test_tokens(" MAX , 4096,") == ["max", "4096"]
    for bad in ("", " , ", "0", "-5", "64k", "1.5"):
        with pytest.raises(ValueError):
            tune.parse_test_tokens(bad)


def test_prompt_lengths_follow_the_loaded_limit():
    # The limit is the server's max_seq_len, already capped by cache_size
    assert tune.prompt_lengths(["65536", "max"], 299520, 64) == [65536, 299520 - 64 - 1024]
    # A count over the limit is cut to the longest prompt that fits, and duplicates merge
    assert tune.prompt_lengths(["65536", "max"], 32768, 64) == [32768 - 64 - 1024]
    assert tune.prompt_lengths(["100000"], 65536, 64) == [65536 - 64 - 1024]


def test_prompt_lengths_need_room():
    with pytest.raises(tune.TuneError):
        tune.prompt_lengths(["max"], 1024, 64)


def test_server_max_seq_len_from_model_card():
    srv = tune.Server({}, pathlib.Path("/nonexistent"), "t")
    srv.card = {"id": "m", "parameters": {"max_seq_len": 131072, "cache_size": 262144}}
    assert srv.max_seq_len() == 131072
    srv.card = {"id": "m", "max_model_len": 8192}
    assert srv.max_seq_len() == 8192
    srv.card = {"id": "m", "parameters": {}}
    with pytest.raises(tune.TuneError):
        srv.max_seq_len()


# --- Test runs --------------------------------------------------------------------------------


class FakeServer(tune.Server):
    instances: list = []
    max_seq = 131072
    loads = True
    log_at_start = "model loaded\n"

    def __init__(self, base_cfg, workdir, name):
        super().__init__(base_cfg, workdir, name)
        self.port = 1
        self.stopped = False
        FakeServer.instances.append(self)

    def start(self, split, experts):
        self.log_path.write_text(self.log_at_start)

    def wait_loaded(self, timeout):
        self.card = {"parameters": {"max_seq_len": self.max_seq}}
        return self.loads

    def stop(self):
        self.stopped = True


class FakePoller:
    peaks = {0: 20000, 1: 20000}
    closed = 0
    fail = False

    def __init__(self, interval_ms=200):
        if self.fail:
            raise FileNotFoundError("nvidia-smi")

    def reset(self):
        pass

    def snapshot(self):
        return {}, dict(self.peaks)

    def close(self):
        FakePoller.closed += 1


class FakeMaker:
    fail = False

    def __init__(self, port):
        if self.fail:
            raise urllib.error.URLError(ConnectionRefusedError("refused"))

    def make(self, tokens):
        return "x", tokens


@pytest.fixture
def fake_run(monkeypatch, tmp_path):
    FakeServer.instances = []
    FakeServer.max_seq = 131072
    FakeServer.log_at_start = "model loaded\n"
    FakeServer.loads = True
    FakePoller.peaks = {0: 20000, 1: 20000}
    FakePoller.closed = 0
    FakePoller.fail = False
    FakeMaker.fail = False
    monkeypatch.setattr(tune, "Server", FakeServer)
    monkeypatch.setattr(tune, "MemPoller", FakePoller)
    monkeypatch.setattr(tune, "PromptMaker", FakeMaker)
    monkeypatch.setattr(tune, "wait_gpus_released", lambda baseline, timeout=180: None)
    monkeypatch.setattr(tune.time, "sleep", lambda s: None)
    sent = []

    def run(reply, split=(24, 24), spec=("max",)):
        def fake_http(port, path, body=None, timeout=30):
            sent.append(body)
            return reply(FakeServer.instances[-1])

        monkeypatch.setattr(tune, "http", fake_http)
        tuner = run.tuner = tune.Tuner(make_args(), {}, GPUS, tmp_path)
        return tuner, tuner.runtime_test(list(split), 30, list(spec))

    run.sent = sent
    return run


def ok_reply(srv):
    return {"choices": [{"text": "a"}], "usage": {"prompt_tokens_per_sec": 1000.0}}


def raises(exc):
    def reply(srv):
        raise exc

    return reply


def http_error(code, body):
    return urllib.error.HTTPError("http://x/v1/completions", code, "err", {}, io.BytesIO(body))


def test_run_passes_and_measures(fake_run):
    tuner, res = fake_run(ok_reply, spec=("65536", "max"))
    assert res["ok"] and res["oom_gpu"] is None
    assert tuner.lengths == [65536, 131072 - 64 - 1024]
    assert [p["target"] for p in res["prompts"]] == tuner.lengths
    assert res["free_mib"] == {0: 24576 - 20000, 1: 24576 - 20000}
    assert tuner.trials == [res]
    assert FakeServer.instances[-1].stopped and FakePoller.closed == 1


def test_run_uses_the_loaded_limit_not_the_config(fake_run):
    # e.g. cache_size above max_seq_len, max_seq_len -1, or none in the config: the server's
    # max_seq_len decides
    FakeServer.max_seq = 32768
    tuner, res = fake_run(ok_reply, spec=("65536", "max"))
    assert res["ok"]
    assert tuner.lengths == [32768 - 64 - 1024]
    assert all(b["max_tokens"] == 64 for b in fake_run.sent)


@pytest.mark.parametrize(
    "exc, text",
    [
        (TimeoutError("timed out"), "TimeoutError"),
        (urllib.error.URLError(TimeoutError("timed out")), "timed out"),
        (
            http_error(400, b'{"detail": "prompt too long"}'),
            'HTTP 400: {"detail": "prompt too long"}',
        ),
        (http_error(422, b""), "HTTP 422: err"),
    ],
)
def test_failures_memory_cannot_explain_stop(fake_run, exc, text):
    with pytest.raises(tune.TuneError, match="not for lack of memory") as info:
        fake_run(raises(exc))
    assert text in str(info.value)
    assert FakeServer.instances[-1].stopped and FakePoller.closed == 1


@pytest.mark.parametrize(
    "exc",
    [
        IncompleteRead(b"partial"),
        json.JSONDecodeError("Expecting value", "", 0),
        ConnectionResetError("reset"),
        http_error(503, b'{"detail": "completion aborted"}'),
    ],
)
def test_other_failures_are_caught(fake_run, exc):
    tuner, res = fake_run(raises(exc))
    assert not res["ok"] and res["oom_gpu"] is None
    assert res["prompts"][0]["error"]
    assert FakeServer.instances[-1].stopped


def _no_load():
    FakeServer.loads = False


def _no_limit():
    FakeServer.max_seq = None


def _no_room():
    FakeServer.max_seq = 1024


def _no_reading():
    FakePoller.peaks = {0: 20000}


def _no_poller():
    FakePoller.fail = True


def _no_encode():
    FakeMaker.fail = True


@pytest.mark.parametrize(
    "setup, reply",
    [
        (_no_load, ok_reply),
        (_no_limit, ok_reply),
        (_no_room, ok_reply),
        (_no_reading, ok_reply),
        (_no_poller, ok_reply),
        (_no_encode, ok_reply),
        (lambda: None, raises(http_error(400, b""))),
    ],
)
def test_a_run_that_stops_is_recorded_as_failed(fake_run, setup, reply):
    setup()
    with pytest.raises((tune.TuneError, OSError)):
        fake_run(reply)
    assert len(fake_run.tuner.trials) == 1
    assert fake_run.tuner.trials[0]["ok"] is False
    assert FakeServer.instances[-1].stopped


def test_oom_during_the_request_names_the_gpu(fake_run):
    def reply(srv):
        with open(srv.log_path, "a") as f:
            f.write(OOM_LINE)
        raise http_error(503, b'{"detail": "completion aborted"}')

    _, res = fake_run(reply)
    assert not res["ok"] and res["oom_gpu"] == 1


def test_oom_wins_over_a_4xx(fake_run):
    def reply(srv):
        with open(srv.log_path, "a") as f:
            f.write(OOM_LINE)
        raise http_error(400, b"")

    _, res = fake_run(reply)
    assert res["oom_gpu"] == 1


def test_oom_logged_before_the_request_is_ignored(fake_run):
    FakeServer.log_at_start = "model loaded\n" + OOM_LINE
    _, res = fake_run(ok_reply)
    assert res["ok"]


def test_missing_readings_do_not_pass(fake_run):
    FakePoller.peaks = {0: 20000}
    with pytest.raises(tune.TuneError, match=r"no memory readings for GPU \[1\]"):
        fake_run(ok_reply)


def test_missing_reading_for_a_left_out_gpu_is_fine(fake_run):
    FakePoller.peaks = {0: 20000}
    _, res = fake_run(ok_reply, split=(24, 0))
    assert res["ok"]


# --- Expert search ----------------------------------------------------------------------------


def searcher(threshold, resolution):
    tuner = tune.Tuner(make_args(resolution=resolution), {}, GPUS, pathlib.Path("/nonexistent"))
    probes = []

    def fits(split, n):
        probes.append(n)
        return n >= threshold

    tuner.fits = fits
    return tuner, probes


def test_floor_is_a_count_that_failed():
    tuner, probes = searcher(37, resolution=4)
    experts, floor = tuner.min_experts([24, 24], 31)
    assert (experts, floor) == (39, 35)
    assert floor in probes and floor < 37  # probed and failed (38 was never probed, and fits)
    # The next round starts at the answer and stops within the resolution: one probe
    probes.clear()
    assert tuner.min_experts([24, 23], experts, floor) == (39, 35)
    assert probes == [39]


def test_floor_exact_at_resolution_one():
    tuner, probes = searcher(37, resolution=1)
    assert tuner.min_experts([24, 24], 31) == (37, 36)
    probes.clear()
    # Budgets went down and 37 no longer fits
    tuner.fits = lambda split, n: probes.append(n) or n >= 40
    assert tuner.min_experts([24, 23], 37, 36) == (40, 39)


def test_descending_search_unchanged_at_resolution_one():
    tuner, probes = searcher(10, resolution=1)
    assert tuner.min_experts([24, 24], 31) == (10, 9)
    assert probes[:3] == [31, 23, 7]


# --- Budgets ----------------------------------------------------------------------------------


class FakeTuner:
    """Stands in for Tuner in search(): every round loads, and the tests return `results`."""

    def __init__(self, results, split_len=3, **kw):
        self.args = make_args(**kw)
        self.gpus = [dict(index=i, name="g", total=24576, used=0) for i in range(split_len)]
        self.results = list(results)
        self.floors = []
        self.splits = []

    def min_experts(self, split, start, floor=-1):
        self.floors.append(floor)
        return 30, 26

    def runtime_test(self, split, experts, spec):
        self.splits.append(list(split))
        return self.results.pop(0)


def oom(k):
    return dict(ok=False, oom_gpu=k, free_mib={0: 100, 1: 100, 2: 100})


PASS = dict(ok=True, oom_gpu=None, free_mib={0: 4000, 1: 4000, 2: 4000})


def test_search_lowers_the_named_gpu_and_keeps_fractions():
    tuner = FakeTuner([oom(2), PASS])
    split = [69.5, 24, 23.5]
    assert tune.search(tuner, split, 30, ["max"]) is PASS
    assert tuner.splits == [[69.5, 24, 23.5], [69.5, 24, 22.5]]
    assert tuner.floors == [-1, 26]  # the failed count min_experts reported, not experts - 1


def test_search_stops_when_a_gpu_is_at_one_gib():
    tuner = FakeTuner([oom(1), oom(1)])
    split = [24, 2, 24]
    with pytest.raises(tune.TuneError, match="GPU 1 still runs short with a budget of 1 GiB"):
        tune.search(tuner, split, 30, ["max"])
    assert tuner.splits == [[24, 2, 24], [24, 1, 24]]  # two rounds, not max_rounds


def test_search_never_reenables_a_left_out_gpu():
    tuner = FakeTuner([oom(1)])
    split = [24, 0, 24]
    with pytest.raises(tune.TuneError, match="holds no layers"):
        tune.search(tuner, split, 30, ["max"])
    assert split == [24, 0, 24]


def test_search_rejects_an_unknown_gpu():
    with pytest.raises(tune.TuneError, match="GPU 7"):
        tune.search(FakeTuner([oom(7)]), [24, 24, 24], 30, ["max"])


def test_search_margin_cut_and_card_size_clamp():
    short = dict(ok=True, oom_gpu=None, free_mib={0: 4000, 1: 4000, 2: -1700})
    tuner = FakeTuner([short, PASS])
    split = [24, 24, 100]  # above the card's size means the whole card (24 GiB)
    tune.search(tuner, split, 30, ["max"])
    assert split == [24, 24, 21]  # needed 2212 MiB more: 3 GiB off


def test_lower_budget_floors_at_one():
    split = [1.5, 24]
    tune.lower_budget(split, 0, 1, GPUS)
    assert split == [1, 24]
    split = [24, 3]
    tune.lower_budget(split, 1, 5, GPUS)
    assert split == [24, 1]


def test_as_budget():
    assert [tune.as_budget(x) for x in ("24", 24.0, " 23.5", 23.3 - 1)] == [24, 24, 23.5, 22.3]
    assert isinstance(tune.as_budget(24.0), int)
    assert tune.as_budget("0") == 0


@pytest.mark.parametrize("bad", [True, False, -1, "-0.5", "nan", "inf", float("-inf"), "24GB"])
def test_as_budget_rejects(bad):
    with pytest.raises(ValueError):
        tune.as_budget(bad)


def test_positive_int():
    assert tune.positive_int("4") == 4
    for bad in ("0", "-2"):
        with pytest.raises(tune.argparse.ArgumentTypeError):
            tune.positive_int(bad)


@pytest.mark.parametrize("flag", ["--resolution", "--step"])
def test_cli_refuses_counts_below_one(flag):
    # Either would loop forever in the expert search; argparse stops before anything runs
    run = subprocess.run(
        [sys.executable, str(TOOL), "--config", "unused.yml", flag, "0"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run.returncode == 2
    assert f"argument {flag}: 0 is less than 1" in run.stderr


def test_describe_failure_closes_the_http_error():
    e = http_error(400, b"too long")
    assert tune.describe_failure(e) == ("HTTP 400: too long", True)
    assert e.fp.closed


def test_model_path_blank_model_dir():
    assert tune.model_path({"model_dir": None, "model_name": "M"}) == (tune.REPO / "models" / "M")
    assert tune.model_path({"model_name": "M"}) == (tune.REPO / "models" / "M")
    assert tune.model_path({"model_dir": "/abs/dir", "model_name": "M"}) == pathlib.Path(
        "/abs/dir/M"
    )


# --- Processes and files ----------------------------------------------------------------------


def test_mem_poller_close_reaps_and_closes(monkeypatch):
    real_popen = subprocess.Popen
    script = "import time\nwhile True:\n    print('0, 1234', flush=True)\n    time.sleep(0.05)\n"

    def fake_popen(cmd, **kw):
        assert cmd[0] == "nvidia-smi"
        return real_popen([sys.executable, "-c", script], **kw)

    monkeypatch.setattr(tune.subprocess, "Popen", fake_popen)
    poller = tune.MemPoller()
    for _ in range(100):
        if poller.snapshot()[0]:
            break
        tune.time.sleep(0.05)
    assert poller.snapshot()[0] == {0: 1234}
    poller.close()
    assert poller.proc.returncode is not None
    assert not poller.reader.is_alive()
    assert poller.proc.stdout.closed


def test_server_start_closes_its_log_handle(monkeypatch, tmp_path):
    seen = {}

    class Proc:
        pid = 0

    def fake_popen(cmd, **kw):
        seen["stdout"] = kw["stdout"]
        assert not kw["stdout"].closed
        return Proc()

    monkeypatch.setattr(tune.subprocess, "Popen", fake_popen)
    cfg = {"model": {"model_name": "M", "cpu_moe_offload_layers": 10, "gpu_split": [1]}}
    srv = tune.Server(cfg, tmp_path, "trial01")
    srv.start([69.5, 24], 31)
    assert seen["stdout"].closed
    trial = tune.YAML(typ="safe").load((tmp_path / "trial01.yml").read_text())
    assert trial["model"]["gpu_split"] == [69.5, 24]
    assert trial["model"]["cpu_moe_split_experts"] == 31
    assert "cpu_moe_offload_layers" not in trial["model"]
    assert cfg["model"]["gpu_split"] == [1]  # the base config is not changed
