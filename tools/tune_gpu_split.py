#!/usr/bin/env python3
"""
Find gpu_split and cpu_moe_split_experts for a CPU-offloaded MoE model on this machine's GPUs.

Run it with tabbyAPI's interpreter, from the repository root, with the same environment variables
you serve with (pipeline depth, copy-ahead buffer and attention options change memory use), while
nothing else uses the GPUs:

    CUDA_DEVICE_ORDER=PCI_BUS_ID EXL3_MOE_HOST_CORES=2 \\
        venv/bin/python tools/tune_gpu_split.py --config config_ds_1017_2.68bpw.yml

Every trial starts the server with a copy of the config that only changes gpu_split,
cpu_moe_split_experts and the network settings, so the draft model, cache size, chunk size,
batch size and attention options are the ones you will serve with.

1. For the current GPU budgets, it searches for the fewest experts per layer on the CPU that still
   load (fewer is faster for prefill and decode). Each probe is one model load.
2. It loads that layout and sends long test prompts (by default about 64K tokens and one near
   max_seq_len), recording each GPU's peak memory use with nvidia-smi.
3. If a GPU runs out of memory or ends with less free memory than --margin-mib, it lowers that
   GPU's budget and searches again: layers move to later GPUs, or more experts go to the CPU if
   they have no room.

It prints the layout that passed, with each GPU's peak use and the test prompts' speeds, and writes
a JSON record of every trial. Budgets are GiB per GPU in CUDA_DEVICE_ORDER=PCI_BUS_ID order, as in
config.yml; a budget at or above a card's size means all of it, and 0 leaves a card out.
"""

import argparse
import copy
import json
import math
import os
import pathlib
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.client import HTTPException

from ruamel.yaml import YAML

REPO = pathlib.Path(__file__).resolve().parent.parent

# Room each test prompt leaves below max_seq_len besides the reply: the prompt builder's estimate
# and the drafter's tokens
PROMPT_SLACK = 1024


class TuneError(RuntimeError):
    """The search stops here: what the trials found cannot be fixed by changing budgets."""


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def as_budget(x) -> int | float:
    """A GiB budget, whole numbers as int so splits print as [68, 24, 23.5]. Raises ValueError
    for anything but a finite size of 0 or more (a YAML true is not 1)."""
    if isinstance(x, bool):
        raise ValueError(f"{x!r} is not a GPU budget")
    x = round(float(x), 3)
    if not math.isfinite(x) or x < 0:
        raise ValueError(f"{x} is not a GPU budget")
    return int(x) if x.is_integer() else x


def positive_int(text: str) -> int:
    """argparse type for counts that must be 1 or more."""
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError(f"{text} is less than 1")
    return n


# --- GPUs ---------------------------------------------------------------------------------------


def query_gpus(fields: str) -> list[list[str]]:
    out = subprocess.run(
        ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout
    return [[x.strip() for x in line.split(",")] for line in out.strip().splitlines()]


class MemPoller:
    """Streams nvidia-smi memory readings and keeps each GPU's peak since the last reset."""

    def __init__(self, interval_ms: int = 200):
        self.proc = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits",
             f"--loop-ms={interval_ms}"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )
        self.current: dict[int, int] = {}
        self.peak: dict[int, int] = {}
        self.lock = threading.Lock()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        for line in self.proc.stdout:
            try:
                i, used = (int(x) for x in line.split(","))
            except ValueError:
                continue
            with self.lock:
                self.current[i] = used
                self.peak[i] = max(self.peak.get(i, 0), used)

    def reset(self):
        with self.lock:
            self.peak = dict(self.current)

    def snapshot(self) -> tuple[dict[int, int], dict[int, int]]:
        with self.lock:
            return dict(self.current), dict(self.peak)

    def close(self):
        """Stop nvidia-smi, reap it, and close its pipe once the reader has seen the end."""
        if self.proc.poll() is None:
            self.proc.terminate()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.reader.join(timeout=5)
        if not self.reader.is_alive():
            self.proc.stdout.close()


# --- Server -------------------------------------------------------------------------------------


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http(port: int, path: str, body: dict | None = None, timeout: float = 30):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", data, {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def flat_log(path: pathlib.Path, start: int = 0) -> str:
    """The server log from byte `start` on, with loguru's line wrapping undone, for matching."""
    with open(path, "rb") as f:
        f.seek(start)
        text = f.read().decode(errors="replace")
    return re.sub(r"\s+", " ", text)


def describe_failure(e: BaseException) -> tuple[str, bool]:
    """A failed request's description, and whether it rules memory out as the cause: the server
    refused the request (HTTP 4xx, such as a prompt over max_seq_len), or gave no answer in time."""
    if isinstance(e, urllib.error.HTTPError):
        try:
            body = e.read().decode(errors="replace").strip()
        except (OSError, HTTPException):
            body = ""
        finally:
            e.close()  # release the connection now, not at garbage collection
        return f"HTTP {e.code}: {body or e.reason}"[:300], 400 <= e.code < 500
    timed_out = isinstance(e, TimeoutError) or (
        isinstance(e, urllib.error.URLError) and isinstance(e.reason, TimeoutError)
    )
    return f"{type(e).__name__}: {e}"[:300], timed_out


class Server:
    def __init__(self, base_cfg: dict, workdir: pathlib.Path, name: str):
        self.base_cfg, self.workdir, self.name = base_cfg, workdir, name
        self.proc = None
        self.port = None
        self.card: dict = {}
        self.log_path = workdir / f"{name}.log"

    def start(self, split: list, experts: int):
        cfg = copy.deepcopy(self.base_cfg)
        self.port = free_port()
        net = cfg.setdefault("network", {})
        net.update(host="127.0.0.1", port=self.port, disable_auth=True)
        mdl = cfg.setdefault("model", {})
        mdl.update(gpu_split=list(split), gpu_split_auto=False, cpu_moe_split_experts=experts)
        mdl.pop("cpu_moe_offload_layers", None)
        cfg.setdefault("logging", {})["log_live_status"] = False
        cfg_path = self.workdir / f"{self.name}.yml"
        with open(cfg_path, "w") as f:
            YAML(typ="safe").dump(cfg, f)
        # The child keeps its own copy of the descriptor
        with open(self.log_path, "w") as log_file:
            self.proc = subprocess.Popen(
                [sys.executable, "main.py", "--config", str(cfg_path)],
                cwd=REPO, env=os.environ.copy(), start_new_session=True,
                stdout=log_file, stderr=subprocess.STDOUT,
            )

    def wait_loaded(self, timeout: float) -> bool:
        """True once the model answers (its card is kept in self.card), False if the server
        exited (a failed load exits)."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                return False
            try:
                self.card = http(self.port, "/v1/model", timeout=5)
                return True
            except (OSError, HTTPException, ValueError):
                time.sleep(3)
        raise TuneError(f"model did not load within {timeout:.0f} s; see {self.log_path}")

    def max_seq_len(self) -> int:
        """The loaded model's context limit, after max_seq_len -1, the model's default, inline
        defaults and the cache_size cap."""
        params = self.card.get("parameters") or {}
        n = params.get("max_seq_len") or self.card.get("max_model_len")
        if not isinstance(n, int) or n <= 0:
            raise TuneError(f"the server reported no max_seq_len; see {self.log_path}")
        return n

    def stop(self):
        if self.proc is None:
            return
        if self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGINT)
                self.proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
            except ProcessLookupError:
                pass
        # The expert worker and other children share the process group
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        self.proc = None


def wait_gpus_released(baseline: dict[int, int], timeout: float = 180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        used = {int(i): int(u) for i, u in query_gpus("index,memory.used")}
        if all(used[i] <= baseline.get(i, 0) + 512 for i in used):
            return
        time.sleep(2)
    log("warning: GPU memory not back to its starting level after the server exited")


# --- Model facts --------------------------------------------------------------------------------


def find_expert_count(model_dir: pathlib.Path) -> int | None:
    """Routed experts per MoE layer from config.json (ignores drafter-specific keys)."""
    try:
        cfg = json.loads((model_dir / "config.json").read_text())
    except (OSError, ValueError):
        return None
    keys = ("n_routed_experts", "num_experts", "num_local_experts")

    def walk(d):
        if isinstance(d, dict):
            for k in keys:
                if isinstance(d.get(k), int) and d[k] > 1:
                    return d[k]
            for k, v in d.items():
                if "dspark" in k or "mtp" in k or "draft" in k:
                    continue
                r = walk(v)
                if r:
                    return r
        return None

    return walk(cfg)


# --- Test prompts -------------------------------------------------------------------------------


def parse_test_tokens(text: str) -> list[str]:
    """--test-tokens as a list of positive token counts and 'max'."""
    spec = []
    for x in text.split(","):
        x = x.strip().lower()
        if not x:
            continue
        if x != "max" and not (x.isdigit() and int(x) > 0):
            raise ValueError(f"--test-tokens: {x!r} is neither a positive token count nor 'max'")
        spec.append(x)
    if not spec:
        raise ValueError("--test-tokens names no prompt length")
    return spec


def prompt_lengths(spec: list[str], limit: int, decode_tokens: int) -> list[int]:
    """Prompt lengths for the loaded model, whose max_seq_len is `limit`. 'max' is the longest
    prompt that leaves room for the reply and PROMPT_SLACK; longer counts are cut to it."""
    longest = limit - decode_tokens - PROMPT_SLACK
    if longest <= 0:
        raise TuneError(f"max_seq_len {limit} leaves no room for a test prompt and "
                        f"{decode_tokens} generated tokens")
    lengths = set()
    for x in spec:
        n = longest if x == "max" else int(x)
        if n > longest:
            log(f"a {n}-token test prompt does not fit max_seq_len {limit}: testing {longest}")
            n = longest
        lengths.add(n)
    return sorted(lengths)


def corpus_text() -> str:
    files = subprocess.run(
        ["git", "-C", str(REPO), "ls-files", "*.py", "*.md"], capture_output=True, text=True
    ).stdout.split()
    if not files:
        files = [str(p.relative_to(REPO)) for p in REPO.rglob("*.py")]
    parts = []
    for f in sorted(files):
        try:
            parts.append(f"\n\n===== {f} =====\n" + (REPO / f).read_text(errors="replace"))
        except OSError:
            pass
    return "".join(parts)


class PromptMaker:
    """Builds uncached prompts of a given token length from this repository's source files."""

    def __init__(self, port: int):
        self.port = port
        self.base = corpus_text()
        sample = self.base[:200_000]
        n = http(port, "/v1/token/encode", {"text": sample}, timeout=120)["length"]
        self.chars_per_token = len(sample) / max(n, 1)

    def make(self, tokens: int) -> tuple[str, int]:
        tail = "\n\nSummarize the text above in one sentence."
        chars = int(tokens * self.chars_per_token * 0.98)
        for _ in range(4):
            body = (self.base * (chars // len(self.base) + 1))[:chars]
            text = f"[{uuid.uuid4().hex}]\n{body}{tail}"
            n = http(self.port, "/v1/token/encode", {"text": text}, timeout=600)["length"]
            if n <= tokens:
                return text, n
            chars = int(chars * tokens / n * 0.995)
        raise RuntimeError("could not build a prompt of the requested length")


# --- Trials -------------------------------------------------------------------------------------


class Tuner:
    def __init__(self, args, base_cfg: dict, gpus: list[dict], workdir: pathlib.Path):
        self.args, self.base_cfg, self.gpus, self.workdir = args, base_cfg, gpus, workdir
        self.baseline = {g["index"]: g["used"] for g in gpus}
        self.trials: list[dict] = []
        self.fit_cache: dict[tuple, bool] = {}
        self.lengths: list[int] | None = None
        self.n = 0

    def _server(self) -> Server:
        self.n += 1
        return Server(self.base_cfg, self.workdir, f"trial{self.n:02d}")

    def fits(self, split: list, experts: int) -> bool:
        key = (tuple(split), experts)
        if key in self.fit_cache:
            return self.fit_cache[key]
        srv = self._server()
        t0 = time.time()
        srv.start(split, experts)
        try:
            ok = srv.wait_loaded(self.args.load_timeout)
            used = {}
            if ok:
                used = {int(i): int(u) for i, u in query_gpus("index,memory.used")}
                # The drafter's layers may have fewer experts than the model's: take the largest
                m = re.findall(r"CPU split experts[^\[]*\[\d+\.\.\d+\) of (\d+)", flat_log(srv.log_path))
                if m and not self.args.max_experts:
                    self.args.max_experts = max(int(x) for x in m)
        finally:
            srv.stop()
            wait_gpus_released(self.baseline)
        if not ok:
            text = flat_log(srv.log_path)
            if not re.search(r"Insufficient VRAM|OutOfMemoryError|CUDA out of memory", text):
                tail = srv.log_path.read_text(errors="replace")[-3000:]
                raise TuneError(f"server exited for another reason ({srv.log_path}):\n{tail}")
        self.fit_cache[key] = ok
        self.trials.append(dict(kind="load", split=list(split), experts=experts, loads=ok,
                                seconds=round(time.time() - t0), used_mib=used, log=str(srv.log_path)))
        log(f"load  split {split}  experts {experts:4d}: {'loads' if ok else 'does not fit'}"
            f"  ({time.time() - t0:.0f} s)")
        return ok

    def min_experts(self, split: list, start: int, floor: int = -1) -> tuple[int, int]:
        """Fewest CPU experts per layer that load with this split (one load per probe), and the
        largest count known not to fit: one that failed here, or `floor`. `floor` is a count
        already known not to fit: lowering a budget never lets fewer experts fit. The search stops
        once the two are within --resolution."""
        hi_bound = self.args.max_experts or 1024
        start = max(floor + 1, min(start, hi_bound))
        step = self.args.step
        if self.fits(split, start):
            hi, lo = start, floor
            while hi - lo > self.args.resolution:
                t = max(lo + 1, hi - step)
                if self.fits(split, t):
                    hi, step = t, step * 2
                else:
                    lo = t
                    break
        else:
            lo = start
            while True:
                hi_bound = self.args.max_experts or hi_bound
                if lo >= hi_bound:
                    raise TuneError(f"split {split} does not fit even with every expert on the CPU")
                t = min(hi_bound, lo + step)
                if self.fits(split, t):
                    hi = t
                    break
                lo, step = t, step * 2
        while hi - lo > self.args.resolution:
            mid = (lo + hi) // 2
            if self.fits(split, mid):
                hi = mid
            else:
                lo = mid
        return hi, lo

    def runtime_test(self, split: list, experts: int, spec: list[str]) -> dict:
        """Load the layout and send the test prompts (`spec` as from parse_test_tokens). Raises
        TuneError when a prompt fails for a reason a smaller budget cannot fix."""
        srv = self._server()
        # In the record from the start, as failed until every prompt has passed, so a run that
        # stops the search is not recorded as a pass
        result = dict(kind="test", split=list(split), experts=experts, prompts=[], ok=False,
                      oom_gpu=None, log=str(srv.log_path))
        self.trials.append(result)
        poller = None
        try:
            poller = MemPoller()
            srv.start(split, experts)
            if not srv.wait_loaded(self.args.load_timeout):
                raise TuneError(f"layout that loaded before failed to load now; see {srv.log_path}")
            if self.lengths is None:
                limit = srv.max_seq_len()
                self.lengths = prompt_lengths(spec, limit, self.args.decode_tokens)
                log(f"max_seq_len {limit}: test prompts {self.lengths}")
            maker = PromptMaker(srv.port)
            peak_all: dict[int, int] = {}
            all_ok = True
            for target in self.lengths:
                text, n = maker.make(target)
                poller.reset()
                log_start = srv.log_path.stat().st_size
                t0 = time.time()
                rec = dict(target=target, prompt_tokens=n)
                not_memory = False
                try:
                    r = http(srv.port, "/v1/completions",
                             {"prompt": text, "max_tokens": self.args.decode_tokens,
                              "temperature": 0.0, "top_k": 1}, timeout=7200)
                    u = r.get("usage") or {}
                    ok = bool(r.get("choices")) and "error" not in r
                    rec.update(prefill_tps=u.get("prompt_tokens_per_sec"),
                               decode_tps=u.get("completion_tokens_per_sec"), ok=ok)
                    if not ok:
                        rec["error"] = json.dumps(r)[:200]
                except (OSError, HTTPException, ValueError) as e:
                    # HTTP errors, timeouts, a dropped connection, a reply that is not JSON
                    error, not_memory = describe_failure(e)
                    rec.update(ok=False, error=error)
                time.sleep(1)
                _, peak = poller.snapshot()
                rec.update(seconds=round(time.time() - t0, 1), peak_mib=peak)
                for i, p in peak.items():
                    peak_all[i] = max(peak_all.get(i, 0), p)
                # Only this request's part of the log
                text_log = flat_log(srv.log_path, log_start)
                oom = re.findall(r"GPU (\d+) has a total capacity", text_log)
                if not rec["ok"] or oom or "completion aborted" in text_log:
                    rec["ok"] = all_ok = False
                    result["oom_gpu"] = int(oom[-1]) if oom else None
                result["prompts"].append(rec)
                if rec["ok"]:
                    log(f"test  split {split}  experts {experts:4d}: {n:7d}-token prompt ok, "
                        f"prefill {rec.get('prefill_tps')} T/s, decode {rec.get('decode_tps')} T/s")
                    continue
                if result["oom_gpu"] is None and not_memory:
                    raise TuneError(f"the {n}-token test prompt failed, not for lack of memory: "
                                    f"{rec['error']}; see {srv.log_path}")
                log(f"test  split {split}  experts {experts:4d}: {n:7d}-token prompt FAILED ("
                    + (f"out of memory on GPU {result['oom_gpu']}" if result["oom_gpu"] is not None
                       else f"no out-of-memory message: {rec.get('error', 'see the log')}") + ")")
                break
            result["peak_mib"] = peak_all
            result["free_mib"] = {g["index"]: g["total"] - peak_all.get(g["index"], 0)
                                  for g in self.gpus}
            unread = [i for i, b in enumerate(split) if b > 0 and i not in peak_all]
            if all_ok and unread:
                raise TuneError(f"nvidia-smi gave no memory readings for GPU {unread} during the "
                                "test prompts, so their peaks are unknown")
            result["ok"] = all_ok
        finally:
            if poller is not None:
                poller.close()
            srv.stop()
            wait_gpus_released(self.baseline)
        return result


def lower_budget(split: list, k: int, cut, gpus: list[dict]):
    """Lower GPU k's budget by `cut` GiB in place, to no less than 1 GiB. Raises TuneError when
    that cannot help: the GPU holds no layers (budget 0), or its budget is already 1 GiB."""
    if not 0 <= k < len(split):
        raise TuneError(f"the server named GPU {k}, but the split covers GPUs 0-{len(split) - 1}")
    if split[k] <= 0:
        raise TuneError(
            f"GPU {k} ran out of memory but holds no layers (budget {split[k]}): something else is "
            "placed on it, such as draft_gpu_split, attn_device or the copy-ahead buffer "
            "(EXL3_MOE_STREAM_AHEAD_MB)")
    budget = min(split[k], g_size(gpus[k]))
    if budget <= 1:
        raise TuneError(
            f"GPU {k} still runs short with a budget of {split[k]} GiB, so lowering it will not "
            "help: check what else is placed on it (draft_gpu_split, attn_device, "
            "EXL3_MOE_STREAM_AHEAD_MB), or leave it out with a 0 budget (--split)")
    split[k] = as_budget(max(1, budget - cut))


def search(tuner: Tuner, split: list, start: int, spec: list[str]) -> dict | None:
    """Rounds of expert search and test prompts, lowering one GPU's budget after each failed test
    (`split` changes in place). Returns the test that passed, or None after max_rounds."""
    args = tuner.args
    used_gpus = [i for i, b in enumerate(split) if b > 0]
    floor = -1
    for rnd in range(args.max_rounds):
        # Budgets only go down from here, so a count that failed will not fit in later rounds
        experts, floor = tuner.min_experts(split, start, floor)
        log(f"round {rnd + 1}: split {split} loads with {experts} experts on the CPU; "
            "testing prompts")
        res = tuner.runtime_test(split, experts, spec)
        free = res.get("free_mib", {})
        short = {i: free[i] for i in used_gpus if i in free and free[i] < args.margin_mib}
        if res["ok"] and not short:
            return res
        if res["oom_gpu"] is not None:
            k, cut = res["oom_gpu"], 1
            why = "ran out of memory"
        elif short:
            k = min(short, key=short.get)
            cut = max(1, math.ceil((args.margin_mib - short[k]) / 1024))
            why = f"kept only {free[k]} MiB free"
        else:
            # Failed without a recognisable out-of-memory message: blame the fullest GPU
            k = min(used_gpus, key=lambda i: free.get(i, 0))
            cut = 1
            why = f"is the fullest ({free.get(k)} MiB free) after a failure"
        lower_budget(split, k, cut, tuner.gpus)
        log(f"GPU {k} {why}; its budget is now {split[k]} GiB")
        start = experts
    return None


def model_path(mdl: dict) -> pathlib.Path:
    """The model's directory, as the server finds it from the repository root (a blank
    model_dir means the default, models)."""
    return (REPO / (mdl.get("model_dir") or "models") / mdl["model_name"]).resolve()


# --- Main ---------------------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="tabbyAPI config to tune (a copy is used per trial)")
    ap.add_argument("--split", help="starting budgets in GiB, e.g. 70,24,24,24,24 (default: the config's "
                    "gpu_split if it has one entry per GPU, else each card's size)")
    ap.add_argument("--experts-start", type=int, help="first expert count to try (default: the config's)")
    ap.add_argument("--max-experts", type=int, help="experts per layer (default: from the model)")
    ap.add_argument("--resolution", type=positive_int, default=1,
                    help="stop the expert search within this many experts (default 1; 2 or 4 "
                         "save loads)")
    ap.add_argument("--step", type=positive_int, default=8,
                    help="first step of the expert search (default 8)")
    ap.add_argument("--test-tokens", default="65536,max",
                    help="test prompt lengths, comma-separated; 'max' is the longest prompt the "
                         "loaded model's max_seq_len allows, and longer counts are cut to it "
                         "(default 65536,max)")
    ap.add_argument("--decode-tokens", type=int, default=64, help="tokens generated after each test prompt")
    ap.add_argument("--margin-mib", type=int, default=512,
                    help="free memory each GPU must keep at the test prompts' peak (default 512; peaks vary "
                         "by a few hundred MiB between runs)")
    ap.add_argument("--max-rounds", type=int, default=6, help="budget adjustments before giving up")
    ap.add_argument("--load-timeout", type=float, default=1800, help="seconds to wait for a model load")
    ap.add_argument("--out", help="JSON record of every trial (default: next to the trial logs)")
    args = ap.parse_args()
    try:
        spec = parse_test_tokens(args.test_tokens)
    except ValueError as e:
        sys.exit(str(e))

    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        log("CUDA_DEVICE_ORDER is not PCI_BUS_ID: setting it, so budgets follow nvidia-smi's order")
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        sys.exit("Unset CUDA_VISIBLE_DEVICES: leave a card out with a 0 budget instead")

    cfg_path = pathlib.Path(args.config).resolve()
    base_cfg = YAML(typ="safe").load(cfg_path.read_text())
    mdl = base_cfg.get("model") or {}
    if mdl.get("tensor_parallel"):
        sys.exit("This tool tunes layer splits; tensor_parallel is on in the config")
    if not mdl.get("model_name"):
        sys.exit("The config names no model (model.model_name)")
    model_dir = model_path(mdl)

    gpus = [dict(index=int(i), name=n, total=int(t), used=int(u))
            for i, n, t, u in query_gpus("index,name,memory.total,memory.used")]
    busy = [g for g in gpus if g["used"] > 1024]
    if busy:
        sys.exit("GPUs in use: " + ", ".join(f"{g['index']} ({g['used']} MiB)" for g in busy)
                 + ". Stop other GPU work first.")
    for g in gpus:
        log(f"GPU {g['index']}: {g['name']}, {g['total']} MiB")

    # Budgets keep their fractions, as the server reads them
    try:
        if args.split:
            split = [as_budget(x) for x in args.split.split(",")]
        elif isinstance(mdl.get("gpu_split"), list) and len(mdl["gpu_split"]) == len(gpus):
            split = [as_budget(x) for x in mdl["gpu_split"]]
        else:
            split = [round(g["total"] / 1024) for g in gpus]
    except (TypeError, ValueError):
        sys.exit("GPU budgets must be sizes in GiB of 0 or more (0 leaves a card out), "
                 "e.g. 70,24,23.5,24,24")
    if len(split) != len(gpus):
        sys.exit(f"--split has {len(split)} entries for {len(gpus)} GPUs")
    if not any(b > 0 for b in split):
        sys.exit("Every GPU budget is 0: give at least one GPU a budget")

    args.max_experts = args.max_experts or find_expert_count(model_dir)
    start = args.experts_start if args.experts_start is not None else (
        mdl.get("cpu_moe_split_experts") or (args.max_experts or 256) // 4)

    workdir = pathlib.Path(tempfile.mkdtemp(prefix="tune_gpu_split_"))
    out_path = pathlib.Path(args.out) if args.out else workdir / "trials.json"
    log(f"model {mdl['model_name']}, {args.max_experts or '?'} experts per layer; start split "
        f"{split}, experts {start}; test prompts {','.join(spec)} (resolved against the loaded "
        f"model's max_seq_len); logs in {workdir}")

    tuner = Tuner(args, base_cfg, gpus, workdir)
    final, stopped = None, None
    try:
        final = search(tuner, split, start, spec)
    except TuneError as e:
        stopped = str(e)
    finally:
        with open(out_path, "w") as f:
            json.dump(dict(config=str(cfg_path), gpus=gpus, trials=tuner.trials, result=final,
                           stopped=stopped), f, indent=1)

    print()
    if final is None:
        log(f"stopped: {stopped}" if stopped else
            f"no layout passed within {args.max_rounds} rounds")
        log(f"record in {out_path}")
        sys.exit(1)
    log("Result:")
    print(f"\n  gpu_split: [{','.join(str(x) for x in final['split'])}]")
    print(f"  cpu_moe_split_experts: {final['experts']}\n")
    print("  GPU  peak MiB  free MiB")
    for g in gpus:
        i = g["index"]
        print(f"  {i:3d}  {final['peak_mib'].get(i, 0):8d}  {final['free_mib'].get(i, 0):8d}")
    print()
    for p in final["prompts"]:
        print(f"  {p['prompt_tokens']:7d}-token prompt: prefill {p.get('prefill_tps')} T/s, "
              f"decode {p.get('decode_tps')} T/s")
    loads = sum(1 for t in tuner.trials if t["kind"] == "load")
    print(f"\n  {loads} load probes, {sum(1 for t in tuner.trials if t['kind'] == 'test')} test runs; "
          f"record in {out_path}")


def g_size(gpu: dict) -> int:
    """A card's size in whole GiB: budgets above it all mean 'the whole card'."""
    return round(gpu["total"] / 1024)


if __name__ == "__main__":
    main()
