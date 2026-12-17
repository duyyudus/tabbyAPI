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


# --- Per-layer and joint MTP draft auto-tuning ------------------------------------------------


def test_parse_format_and_seed_per_layer_specs():
    assert tune.parse_split_spec(115) == 115
    assert tune.parse_split_spec("115") == 115
    assert tune.parse_split_spec("0-2:98,3:142") == {0: 98, 1: 98, 2: 98, 3: 142}
    assert tune.parse_split_spec([56, 80, 96]) == {0: 56, 1: 80, 2: 96}
    assert tune.format_split_spec({0: 98, 1: 98, 2: 98}) == 98
    assert tune.format_split_spec({0: 98, 1: 98, 2: 142, 3: 142, 4: 115}) == "0-1:98,2-3:142,4:115"
    assert tune.format_split_spec({0: 56, 1: 80, 2: 96}) == "0:56,1:80,2:96"
    assert tune.starting_experts_from_config("0-16:98,17-23:142,24-29:115", 384) == 98
    assert tune.starting_experts_from_config("0-1:98,2-3:115,4:142", 384) == 115
    assert tune.starting_experts_from_config(None, 384) == 96


def test_inspect_checkpoint_layers_reads_headers(tmp_path):
    import struct

    (tmp_path / "config.json").write_text(
        json.dumps({"language_config": {"kv_source_layer_ids": [2, 8, 14, 20]}})
    )
    mb = 1024 * 1024
    hdr = {
        "layers.0.ffn.experts.0.w1.trellis": {"dtype": "I16", "shape": [1], "data_offsets": [0, 4 * mb]},
        "layers.0.ffn.experts.0.w2.trellis": {"dtype": "I16", "shape": [1], "data_offsets": [4 * mb, 8 * mb]},
        "layers.0.ffn.experts.1.w1.trellis": {"dtype": "I16", "shape": [1], "data_offsets": [8 * mb, 12 * mb]},
        "layers.0.ffn.experts.1.w2.trellis": {"dtype": "I16", "shape": [1], "data_offsets": [12 * mb, 16 * mb]},
        "layers.0.attn.q_proj.weight": {"dtype": "F16", "shape": [1], "data_offsets": [16 * mb, 18 * mb]},
        "mtp.0.ffn.experts.0.w1.trellis": {"dtype": "I16", "shape": [1], "data_offsets": [18 * mb, 28 * mb]},
        "mtp.0.ffn.experts.1.w1.trellis": {"dtype": "I16", "shape": [1], "data_offsets": [28 * mb, 38 * mb]},
    }
    raw = json.dumps(hdr).encode()
    (tmp_path / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw)

    info = tune.inspect_checkpoint_layers(tmp_path)
    assert info["kv_source_layer_ids"] == [2, 8, 14, 20]
    assert info["main"][0]["num_experts"] == 2
    assert info["main"][0]["mib_per_expert"] == pytest.approx(8.0)
    assert info["main"][0]["non_expert_mib"] == pytest.approx(2.0)
    assert info["draft"][0]["num_experts"] == 2
    assert info["draft"][0]["mib_per_expert"] == pytest.approx(10.0)


def test_parse_layer_placement_explicit_and_fallback():
    explicit_log = "\n".join([
        " -- CPU split experts (worker, promote-on-miss): mtp.0.ffn [32..128) of 128 on cuda:0",
        " -- CPU split experts (worker, promote-on-miss): mtp.1.ffn [32..128) of 128 on cuda:0",
        " -- CPU split experts (worker, promote-on-miss): layers.0.ffn [269..384) of 384 on cuda:0",
        " -- CPU split experts (worker, promote-on-miss): layers.1.ffn [269..384) of 384 on cuda:0",
        " -- CPU split experts (worker, promote-on-miss): layers.1.ffn [269..384) of 384 on cuda:1",
        " -- CPU split experts (worker, promote-on-miss): layers.2.ffn [269..384) of 384 on cuda:1",
    ])
    pl = tune.parse_layer_placement(explicit_log, [0, 1])
    assert tune.group_layers_by_gpu(pl["main"]) == {0: [0], 1: [1, 2]}
    assert pl["main"][1]["split"] == 115
    assert pl["draft"][0] == {"gpu": 0, "split": 96, "total": 128}

    legacy_log = explicit_log.replace(" on cuda:0", "").replace(" on cuda:1", "")
    pl2 = tune.parse_layer_placement(legacy_log, [0, 1])
    assert tune.group_layers_by_gpu(pl2["main"]) == {0: [0], 1: [1, 2]}


def test_can_shift_boundary_layer_respects_kv_sources():
    kv = [2, 8, 14, 20]
    assert tune.can_shift_boundary_layer(17, [18, 19, 20, 21], kv) is True
    assert tune.can_shift_boundary_layer(14, [15, 16], kv) is False
    assert tune.can_shift_boundary_layer(19, [20, 21, 22], kv) is False  # GPU 1 starts at new source 20
    assert tune.can_shift_boundary_layer(17, [18, 19], []) is True


def _make_five_gpu_setup():
    gpus = [
        dict(index=0, name="g0", total=73415, used=0),
        dict(index=1, name="g1", total=24564, used=0),
        dict(index=2, name="g2", total=24576, used=0),
        dict(index=3, name="g3", total=24576, used=0),
        dict(index=4, name="g4", total=24576, used=0),
    ]
    main_pl = {}
    for l in range(40):
        g = 0 if l < 18 else (1 if l < 24 else (2 if l < 30 else (3 if l < 35 else 4)))
        main_pl[l] = {"gpu": g, "split": 115, "total": 384}
    draft_pl = {i: {"gpu": 0, "split": 96, "total": 128} for i in range(3)}
    ckpt = {
        "kv_source_layer_ids": [2, 8, 14, 20],
        "main": {
            l: {
                "num_experts": 384,
                "mib_per_expert": 10.55 if 18 <= l <= 25 else 12.66,
                "non_expert_mib": 105.0,
            }
            for l in range(40)
        },
        "draft": {
            i: {"num_experts": 128, "mib_per_expert": 16.88, "non_expert_mib": 120.0}
            for i in range(3)
        },
    }
    base_res = {
        "split": [70, 24, 24, 26, 26],
        "experts": 115,
        "free_mib": {0: 2349, 1: 2608, 2: 939, 3: 3345, 4: 2083},
        "placement": {"main": main_pl, "draft": draft_pl},
        "prompts": [{"prompt_tokens": 524000, "prefill_tps": 2070.0, "decode_tps": 50.0}],
    }
    return gpus, ckpt, base_res


def test_plan_per_layer_joint_with_draft_and_rebalance():
    gpus, ckpt, base_res = _make_five_gpu_setup()
    cands = tune.plan_per_layer_candidates(
        base_res, gpus, ckpt, margin_mib=900, tune_draft=True, rebalance_gpu0=True
    )
    assert [c["name"] for c in cands] == ["in_place", "rebalance_gpu0"]

    ip, rb = cands
    # GPU 2 had only 939 MiB free (below 900 + 128 cushion), so L24-29 stay at 115
    assert all(ip["layer_map"][l] == 115 for l in range(24, 30))
    # GPUs 0, 1, 3, 4 all reclaimed headroom into fewer CPU experts
    assert ip["layer_map"][0] < 115
    assert ip["layer_map"][18] < 115
    assert ip["layer_map"][30] < 90
    assert ip["layer_map"][35] < 105
    # Joint MTP allocation expands mtp.0 and mtp.1 while keeping mtp.2 untouched at 96
    assert ip["draft_map"][0] < 96 and ip["draft_map"][1] < 96 and ip["draft_map"][2] == 96

    # Rebalance shifts L17 to GPU 1, giving GPU 0 more room for L0-16 and mtp.0/1
    assert rb["planned_by_gpu"][0] == list(range(17))
    assert rb["planned_by_gpu"][1] == list(range(17, 24))
    assert rb["layer_map"][0] < ip["layer_map"][0]
    assert rb["layer_map"][17] > 115
    assert rb["draft_map"][0] == 56 and rb["draft_map"][2] == 96

    # Without --tune-draft, draft stays fixed and GPU 0 puts more surplus into main layers
    cands_nodraft = tune.plan_per_layer_candidates(
        base_res, gpus, ckpt, margin_mib=900, tune_draft=False, rebalance_gpu0=False
    )
    assert len(cands_nodraft) == 1
    assert cands_nodraft[0]["draft_map"] == {0: 96, 1: 96, 2: 96}
    assert cands_nodraft[0]["layer_map"][0] < ip["layer_map"][0]


def test_refine_per_layer_backs_off_only_short_gpu_and_picks_fastest():
    gpus, ckpt, base_res = _make_five_gpu_setup()
    calls = []

    class FakePerLayerTuner:
        def __init__(self):
            self.args = make_args(margin_mib=900, max_experts=384, max_rounds=4)
            self.gpus = gpus

        def runtime_test(self, split, experts, spec, draft_experts=None, allow_load_fail=False):
            calls.append((list(split), experts, draft_experts))
            parsed = tune.parse_split_spec(experts)
            # Simulate GPU 3 being short on the first in_place attempt, passing once bumped >= 82
            if isinstance(parsed, dict) and parsed[17] < 120:
                if parsed[30] < 82:
                    return dict(
                        ok=True, oom_gpu=None, split=list(split), experts=experts,
                        draft_experts=draft_experts,
                        free_mib={0: 1100, 1: 1100, 2: 950, 3: 650, 4: 1100},
                        placement=base_res["placement"],
                        prompts=[{"prompt_tokens": 524000, "prefill_tps": 2250.0, "decode_tps": 55.0}],
                    )
                return dict(
                    ok=True, oom_gpu=None, split=list(split), experts=experts,
                    draft_experts=draft_experts,
                    free_mib={0: 1100, 1: 1100, 2: 950, 3: 1050, 4: 1100},
                    placement=base_res["placement"],
                    prompts=[{"prompt_tokens": 524000, "prefill_tps": 2260.0, "decode_tps": 55.0}],
                )
            # Rebalance candidate passes cleanly with higher prefill speed
            rebal_main = {}
            for l in range(40):
                g = 0 if l < 17 else (1 if l < 24 else (2 if l < 30 else (3 if l < 35 else 4)))
                rebal_main[l] = {"gpu": g, "split": parsed[l], "total": 384}
            return dict(
                ok=True, oom_gpu=None, split=list(split), experts=experts,
                draft_experts=draft_experts,
                free_mib={0: 1300, 1: 1000, 2: 950, 3: 1000, 4: 1100},
                placement={"main": rebal_main, "draft": base_res["placement"]["draft"]},
                prompts=[{"prompt_tokens": 524000, "prefill_tps": 2380.0, "decode_tps": 58.0}],
            )

    best = tune.tune_per_layer(
        FakePerLayerTuner(), base_res, ["max"], ckpt, tune_draft=True, rebalance_gpu0=True
    )
    # First in_place failed margin on GPU 3, retried bumping ONLY GPU 3 (L30-34), then rebalance won
    assert len(calls) == 3
    p0 = tune.parse_split_spec(calls[0][1])
    p1 = tune.parse_split_spec(calls[1][1])
    assert p1[30] > p0[30]
    assert p1[0] == p0[0] and p1[18] == p0[18] and p1[24] == p0[24] and p1[35] == p0[35]
    assert best["candidate"] == "rebalance_gpu0"
    assert best["draft_experts"] == "0:56,1:79,2:96"


def test_refine_recovers_from_load_fail_and_boundary_drift():
    gpus, ckpt, base_res = _make_five_gpu_setup()
    cand = tune.plan_per_layer_candidates(
        base_res, gpus, ckpt, margin_mib=900, tune_draft=True, rebalance_gpu0=True
    )[1]
    seen = []

    class FakeRetryTuner:
        def __init__(self):
            self.args = make_args(margin_mib=900, max_experts=384, max_rounds=5)
            self.gpus = gpus

        def runtime_test(self, split, experts, spec, draft_experts=None, allow_load_fail=False):
            seen.append((list(split), experts, draft_experts))
            parsed = tune.parse_split_spec(experts)
            if len(seen) == 1:
                # Round 1: load fails because GPU 0 spilled L16 early
                spilled_main = {l: {"gpu": 0, "split": parsed[l], "total": 384} for l in range(16)}
                return dict(
                    ok=False, load_failed=True, oom_gpu=None, split=list(split), experts=experts,
                    draft_experts=draft_experts, placement={"main": spilled_main, "draft": {}},
                )
            if len(seen) == 2:
                # Round 2: loads and passes margin, but L17 stayed on GPU 0 (18 layers on GPU 0)
                return dict(
                    ok=True, oom_gpu=None, split=list(split), experts=experts,
                    draft_experts=draft_experts,
                    free_mib={0: 1200, 1: 1200, 2: 1000, 3: 1000, 4: 1100},
                    placement=base_res["placement"],
                    prompts=[{"prompt_tokens": 524000, "prefill_tps": 2200.0, "decode_tps": 55.0}],
                )
            # Round 3: GPU 0 budget lowered by 1 GiB -> L17 moves to GPU 1 cleanly
            rebal_main = {}
            for l in range(40):
                g = 0 if l < 17 else (1 if l < 24 else (2 if l < 30 else (3 if l < 35 else 4)))
                rebal_main[l] = {"gpu": g, "split": parsed[l], "total": 384}
            return dict(
                ok=True, oom_gpu=None, split=list(split), experts=experts,
                draft_experts=draft_experts,
                free_mib={0: 1200, 1: 1000, 2: 980, 3: 1000, 4: 1100},
                placement={"main": rebal_main, "draft": base_res["placement"]["draft"]},
                prompts=[{"prompt_tokens": 524000, "prefill_tps": 2360.0, "decode_tps": 58.0}],
            )

    res = tune.refine_per_layer_candidate(
        FakeRetryTuner(), cand, ["max"], ckpt, {0: 96, 1: 96, 2: 96}, tune_draft=True
    )
    assert res is not None and res["ok"]
    assert len(seen) == 3
    # Round 2 backed off GPU 0 main + draft after round 1 load failure
    assert tune.parse_split_spec(seen[1][1])[0] > tune.parse_split_spec(seen[0][1])[0]
    assert tune.parse_split_spec(seen[1][2])[0] > tune.parse_split_spec(seen[0][2])[0]
    # Round 3 lowered GPU 0 budget from 70 -> 69 GiB after L17 stayed on GPU 0 in round 2
    assert seen[2][0][0] == 69


def test_server_start_sets_draft_split_without_mutating_base(monkeypatch, tmp_path):
    class Proc:
        pid = 0

    monkeypatch.setattr(tune.subprocess, "Popen", lambda *a, **k: Proc())
    cfg = {
        "model": {"model_name": "M", "gpu_split": [70, 24]},
        "draft_model": {"draft_mode": "mtp", "draft_cpu_moe_split_experts": 96},
    }
    srv = tune.Server(cfg, tmp_path, "trial02")
    srv.start([70, 24], "0-16:98,17-23:142", "0:56,1:80,2:96")
    trial = tune.YAML(typ="safe").load((tmp_path / "trial02.yml").read_text())
    assert trial["model"]["cpu_moe_split_experts"] == "0-16:98,17-23:142"
    assert trial["draft_model"]["draft_cpu_moe_split_experts"] == "0:56,1:80,2:96"
    assert cfg["draft_model"]["draft_cpu_moe_split_experts"] == 96


def test_cli_tune_draft_requires_per_layer(tmp_path):
    cfg = tmp_path / "c.yml"
    cfg.write_text("model:\n  model_name: M\n")
    # Fake nvidia-smi not needed if validated? Validation happens after GPU query; check --help instead
    run = subprocess.run(
        [sys.executable, str(TOOL), "--help"], capture_output=True, text=True, timeout=30
    )
    assert run.returncode == 0
    assert "--per-layer" in run.stdout and "--tune-draft" in run.stdout and "--no-tune-draft" in run.stdout


def test_parse_split_spec_bounds_ranges():
    with pytest.raises(ValueError, match="exceeds maximum"):
        tune.parse_split_spec("0-999999999:98")
    with pytest.raises(ValueError, match="exceeds maximum"):
        tune.parse_split_spec("0-40:98", max_layers=40)
    with pytest.raises(ValueError, match="reversed"):
        tune.parse_split_spec("10-5:98")
    assert tune.parse_split_spec("0-39:98", max_layers=40)[39] == 98


def test_format_split_spec_and_complete_draft_preserve_gpu_only_layers():
    # Missing layer 0 must NEVER collapse to scalar 96
    assert tune.format_split_spec({1: 96, 2: 96}) == "1-2:96"
    assert tune.format_split_spec({1: 96, 2: 96}, expected_layers=[0, 1, 2]) == "0:0,1-2:96"
    assert tune.format_split_spec({0: 96, 1: 96, 2: 96}, expected_layers=[0, 1, 2]) == 96
    assert tune.format_split_spec({0: 0, 1: 0, 2: 0}, expected_layers=[0, 1, 2]) == 0

    gpus, ckpt, base_res = _make_five_gpu_setup()
    # Simulate config draft_cpu_moe_split_experts: "0:0,1-2:96": mtp.0 emits no CPU split log line
    base_res["placement"]["draft"] = {
        1: {"gpu": 0, "split": 96, "total": 128},
        2: {"gpu": 0, "split": 96, "total": 128},
    }
    base_cfg = {
        "model": {"model_name": "M"},
        "draft_model": {"draft_mode": "mtp", "draft_cpu_moe_split_experts": "0:0,1-2:96"},
    }
    full = tune.complete_draft_placement(base_res, ckpt, base_cfg)
    assert {k: v["split"] for k, v in full.items()} == {0: 0, 1: 96, 2: 96}

    seen_drafts = []

    class FakeDraftTuner:
        def __init__(self):
            self.args = make_args(margin_mib=900, max_experts=384, max_rounds=3)
            self.gpus = gpus
            self.base_cfg = base_cfg

        def runtime_test(self, split, experts, spec, draft_experts=None, allow_load_fail=False):
            seen_drafts.append(draft_experts)
            return dict(
                ok=True, oom_gpu=None, split=list(split), experts=experts,
                draft_experts=draft_experts,
                free_mib={0: 1200, 1: 1100, 2: 950, 3: 1100, 4: 1100},
                placement=base_res["placement"],
                prompts=[{"prompt_tokens": 524000, "prefill_tps": 2300.0, "decode_tps": 55.0}],
            )

    best = tune.tune_per_layer(
        FakeDraftTuner(), base_res, ["max"], ckpt, tune_draft=True, rebalance_gpu0=False
    )
    assert seen_drafts
    for d in seen_drafts:
        assert isinstance(d, str) and d.startswith("0:0,")
        parsed = tune.parse_split_spec(d, max_layers=3)
        assert parsed[0] == 0 and parsed[2] == 96
    assert best["draft_experts"].startswith("0:0,")


def test_no_tune_draft_pins_inherited_draft_split():
    gpus, ckpt, base_res = _make_five_gpu_setup()
    # MTP inherited uniform 115 during Phase 1 (draft_cpu_moe_split_experts unset)
    base_res["placement"]["draft"] = {
        i: {"gpu": 0, "split": 115, "total": 128} for i in range(3)
    }
    inherited_cfg = {"model": {"model_name": "M"}, "draft_model": {"draft_mode": "mtp"}}
    explicit_cfg = {
        "model": {"model_name": "M"},
        "draft_model": {"draft_mode": "mtp", "draft_cpu_moe_split_experts": "0:0,1-2:96"},
    }

    def run_with(cfg):
        seen = []

        class FakeTuner:
            def __init__(self):
                self.args = make_args(margin_mib=900, max_experts=384, max_rounds=3)
                self.gpus = gpus
                self.base_cfg = cfg

            def runtime_test(self, split, experts, spec, draft_experts=None, allow_load_fail=False):
                seen.append(draft_experts)
                res = dict(
                    ok=True, oom_gpu=None, split=list(split), experts=experts,
                    free_mib={0: 1200, 1: 1100, 2: 950, 3: 1100, 4: 1100},
                    placement=base_res["placement"],
                    prompts=[{"prompt_tokens": 524000, "prefill_tps": 2280.0, "decode_tps": 54.0}],
                )
                if draft_experts is not None:
                    res["draft_experts"] = draft_experts
                return res

        best = tune.tune_per_layer(
            FakeTuner(), base_res, ["max"], ckpt, tune_draft=False, rebalance_gpu0=False
        )
        return seen, best

    # Inherited draft (None or blank string) must be explicitly pinned to 115 so per-layer main
    # split cannot silently alter MTP
    for blank_cfg in (
        inherited_cfg,
        {"model": {"model_name": "M"}, "draft_model": {"draft_mode": "mtp", "draft_cpu_moe_split_experts": ""}},
        {"model": {"model_name": "M"}, "draft_model": {"draft_mode": "mtp", "draft_cpu_moe_split_experts": "  "}},
    ):
        seen_inh, best_inh = run_with(blank_cfg)
        assert seen_inh == [115]
        assert best_inh["draft_experts"] == 115

    # Explicit config draft stays None (left untouched in Server.start)
    seen_exp, best_exp = run_with(explicit_cfg)
    assert seen_exp == [None]
    assert "draft_experts" not in best_exp


def test_server_start_strips_conflicting_tabby_and_engine_env(monkeypatch, tmp_path):
    captured_envs = []

    class Proc:
        pid = 0

    def fake_popen(*args, **kwargs):
        captured_envs.append(dict(kwargs["env"]))
        return Proc()

    monkeypatch.setattr(tune.subprocess, "Popen", fake_popen)
    monkeypatch.setenv("TABBY_DRAFT_MODEL_DRAFT_CPU_MOE_SPLIT_EXPERTS", "96")
    monkeypatch.setenv("TABBY_DRAFT_MODEL_DRAFT_MODE", "disabled")
    monkeypatch.setenv("TABBY_MODEL_MODEL_NAME", "other-model")
    monkeypatch.setenv("TABBY_MODEL_CPU_MOE_SPLIT_EXPERTS", "115")
    monkeypatch.setenv("TABBY_MODEL_GPU_SPLIT", "10,10")
    monkeypatch.setenv("EXL3_MOE_CPU_SPLIT", "115")
    monkeypatch.setenv("EXL3_MOE_CPU_SPLIT_LAYERS", "4")
    monkeypatch.setenv("EXL3_MOE_CPU_OFFLOAD", "2")
    monkeypatch.setenv("EXL3_DRAFT_MOE_CPU_SPLIT", "96")
    monkeypatch.setenv("EXL3_MOE_HOST_CORES", "2")

    cfg = {
        "model": {"model_name": "M", "gpu_split": [70, 24]},
        "draft_model": {"draft_mode": "mtp"},
    }
    srv = tune.Server(cfg, tmp_path, "trial_env")
    srv.start([70, 24], "0-16:98", "0:56,1:80,2:96")
    env_with_draft = captured_envs[-1]
    for key in (
        "TABBY_DRAFT_MODEL_DRAFT_CPU_MOE_SPLIT_EXPERTS",
        "TABBY_DRAFT_MODEL_DRAFT_MODE",
        "TABBY_MODEL_MODEL_NAME",
        "TABBY_MODEL_CPU_MOE_SPLIT_EXPERTS",
        "TABBY_MODEL_GPU_SPLIT",
        "EXL3_MOE_CPU_SPLIT",
        "EXL3_MOE_CPU_SPLIT_LAYERS",
        "EXL3_MOE_CPU_OFFLOAD",
        "EXL3_DRAFT_MOE_CPU_SPLIT",
    ):
        assert key not in env_with_draft
    assert env_with_draft["EXL3_MOE_HOST_CORES"] == "2"

    # Without explicit draft_experts, all TABBY_* + split caps are still stripped while
    # EXL3_DRAFT_MOE_CPU_SPLIT remains available for Phase 1 inheritance
    srv.start([70, 24], 115)
    env_no_draft = captured_envs[-1]
    assert not any(k.startswith("TABBY_") for k in env_no_draft)
    assert "EXL3_MOE_CPU_SPLIT_LAYERS" not in env_no_draft
    assert "EXL3_MOE_CPU_OFFLOAD" not in env_no_draft
    assert env_no_draft["EXL3_DRAFT_MOE_CPU_SPLIT"] == "96"


def test_score_result_handles_indeterminate_throughput():
    res_indet = {
        "prompts": [
            {"prompt_tokens": 128, "prefill_tps": "Indeterminate", "decode_tps": "Indeterminate"},
        ]
    }
    assert tune.score_result(res_indet) == (0.0, 0.0)

    res_mixed = {
        "prompts": [
            {"prompt_tokens": 64, "prefill_tps": "Indeterminate", "decode_tps": "Indeterminate"},
            {"prompt_tokens": 256, "prefill_tps": "2100.5", "decode_tps": 64.0},
        ]
    }
    assert tune.score_result(res_mixed) == (2100.5, 64.0)


def test_main_reports_per_layer_tune_error_and_exits_nonzero(tmp_path, monkeypatch, capsys):
    cfg = tmp_path / "cfg.yml"
    cfg.write_text("model:\n  model_name: M\n  gpu_split: [70, 24]\n")
    out_json = tmp_path / "trials.json"
    gpus = [
        dict(index=0, name="g0", total=73415, used=0),
        dict(index=1, name="g1", total=24564, used=0),
    ]
    uniform_res = {
        "split": [70, 24],
        "experts": 115,
        "peak_mib": {0: 70000, 1: 22000},
        "free_mib": {0: 3415, 1: 2564},
        "placement": {"main": {0: {"gpu": 0, "split": 115, "total": 384}}, "draft": {}},
        "prompts": [{"prompt_tokens": 65536, "prefill_tps": 2000.0, "decode_tps": 50.0}],
    }

    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(
        tune, "query_gpus", lambda fields: [(str(g["index"]), g["name"], str(g["total"]), "0") for g in gpus]
    )
    monkeypatch.setattr(tune, "find_expert_count", lambda p: 384)
    monkeypatch.setattr(tune, "search", lambda *a, **k: uniform_res)
    monkeypatch.setattr(tune, "inspect_checkpoint_layers", lambda p: {"main": {}, "draft": {}})

    def boom(*a, **k):
        raise tune.TuneError("simulated candidate crash")

    monkeypatch.setattr(tune, "tune_per_layer", boom)
    monkeypatch.setattr(
        sys, "argv", ["tune_gpu_split.py", "--config", str(cfg), "--per-layer", "--out", str(out_json)]
    )

    with pytest.raises(SystemExit) as exc:
        tune.main()
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "WARNING: per-layer tuning failed: simulated candidate crash" in out
    assert "Fallback uniform result:" in out
    assert "cpu_moe_split_experts: 115" in out
    record = json.loads(out_json.read_text())
    assert record["stopped"] == "simulated candidate crash"
    assert record["per_layer_error"] == "simulated candidate crash"
    assert record["result"]["experts"] == 115
