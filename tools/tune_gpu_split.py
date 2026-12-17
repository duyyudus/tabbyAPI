#!/usr/bin/env python3
"""
Find gpu_split, cpu_moe_split_experts (uniform or per-layer) and draft_cpu_moe_split_experts for
a CPU-offloaded MoE model on this machine's GPUs.

Run it with tabbyAPI's interpreter, from the repository root, with the same environment variables
you serve with (pipeline depth, copy-ahead buffer and attention options change memory use), while
nothing else uses the GPUs:

    CUDA_DEVICE_ORDER=PCI_BUS_ID EXL3_MOE_HOST_CORES=2 \\
        venv/bin/python tools/tune_gpu_split.py --config config_ds_1214_2.92bpw.yml --per-layer

Every trial starts the server with a copy of the config that only changes gpu_split,
cpu_moe_split_experts, optional draft_cpu_moe_split_experts and the network settings, so the draft
model, cache size, chunk size, batch size and attention options are the ones you will serve with.

1. For the current GPU budgets, it searches for the fewest uniform experts per layer on the CPU
   that still load (fewer is faster for prefill and decode). Each probe is one model load.
2. It loads that layout and sends long test prompts (by default about 64K tokens and one near
   max_seq_len), recording each GPU's peak memory use with nvidia-smi.
3. If a GPU runs out of memory or ends with less free memory than --margin-mib, it lowers that
   GPU's budget and searches again: layers move to later GPUs, or more experts go to the CPU if
   they have no room.
4. With --per-layer, it inspects per-layer expert sizes from the checkpoint headers and reclaims
   each GPU's remaining VRAM headroom into a per-layer cpu_moe_split_experts spec (jointly
   allocating GPU 0 headroom with draft_cpu_moe_split_experts for MTP when --tune-draft is active,
   and testing a 1-layer GPU 0 -> GPU 1 rebalance when beneficial), verifying every candidate at
   full context with targeted per-GPU backoff.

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
import struct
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
    # Engine env vars that alter which layers/experts get split and would make the tuner report
    # a layout different from what actually ran. All TABBY_* env vars are also stripped so the
    # trial YAML (built from --config) is the sole source of TabbyAPI config settings.
    _TRIAL_STRIP_ENGINE_ENV = frozenset(
        {
            "EXL3_MOE_CPU_SPLIT",
            "EXL3_MOE_CPU_SPLIT_LAYERS",
            "EXL3_MOE_CPU_OFFLOAD",
        }
    )

    @classmethod
    def _is_conflicting_env(cls, key: str) -> bool:
        return key.startswith("TABBY_") or key in cls._TRIAL_STRIP_ENGINE_ENV

    def __init__(self, base_cfg: dict, workdir: pathlib.Path, name: str):
        self.base_cfg, self.workdir, self.name = base_cfg, workdir, name
        self.proc = None
        self.port = None
        self.card: dict = {}
        self.log_path = workdir / f"{name}.log"

    def _trial_env(self, draft_experts: int | str | None) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if not self._is_conflicting_env(k)}
        if draft_experts is not None:
            env.pop("EXL3_DRAFT_MOE_CPU_SPLIT", None)
        return env

    def start(
        self,
        split: list,
        experts: int | str,
        draft_experts: int | str | None = None,
    ):
        cfg = copy.deepcopy(self.base_cfg)
        self.port = free_port()
        net = cfg.setdefault("network", {})
        net.update(host="127.0.0.1", port=self.port, disable_auth=True)
        mdl = cfg.setdefault("model", {})
        mdl.update(gpu_split=list(split), gpu_split_auto=False, cpu_moe_split_experts=experts)
        mdl.pop("cpu_moe_offload_layers", None)
        if draft_experts is not None:
            cfg.setdefault("draft_model", {})["draft_cpu_moe_split_experts"] = draft_experts
        cfg.setdefault("logging", {})["log_live_status"] = False
        cfg_path = self.workdir / f"{self.name}.yml"
        with open(cfg_path, "w") as f:
            YAML(typ="safe").dump(cfg, f)
        # The child keeps its own copy of the descriptor
        with open(self.log_path, "w") as log_file:
            self.proc = subprocess.Popen(
                [sys.executable, "main.py", "--config", str(cfg_path)],
                cwd=REPO, env=self._trial_env(draft_experts), start_new_session=True,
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


_SPLIT_RANGE_RE = re.compile(r"^(\d+)(?:(?:-|\.\.)(\d+))?$")
_EXPERT_KEY_RE = re.compile(r"(?:^|\.)(layers|mtp)\.(\d+)\.[^.]*\.experts\.(\d+)\.(.+)$")
_LAYER_KEY_RE = re.compile(r"(?:^|\.)(layers|mtp)\.(\d+)\.")
_PLACEMENT_LOG_RE = re.compile(
    r"CPU split experts[^:]*:\s*(\S+)\s+\[(\d+)\.\.(\d+)\)\s+of\s+(\d+)"
    r"(?:\s+on\s+cuda:(\d+))?"
)


MAX_SPLIT_LAYER_IDX = 4096


def parse_split_spec(value, max_layers: int | None = None) -> int | dict[int, int] | None:
    """Parse an integer, list, or per-layer range spec from config.yml with bounded ranges."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"invalid cpu_moe_split_experts value: {value!r}")
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"negative cpu_moe_split_experts: {value}")
        return value
    upper = (
        min(MAX_SPLIT_LAYER_IDX, max_layers - 1)
        if max_layers is not None
        else MAX_SPLIT_LAYER_IDX
    )
    if isinstance(value, (list, tuple)):
        if len(value) - 1 > upper:
            raise ValueError(
                f"cpu_moe_split_experts list length {len(value)} exceeds maximum {upper + 1}"
            )
        out_list: dict[int, int] = {}
        for i, v in enumerate(value):
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise ValueError(f"invalid cpu_moe_split_experts entry at {i}: {v!r}")
            out_list[i] = v
        return out_list
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if ":" not in text:
            n = int(text)
            if n < 0:
                raise ValueError(f"negative cpu_moe_split_experts: {n}")
            return n
        out: dict[int, int] = {}
        default: int | None = None
        for part in text.split(","):
            seg = part.strip()
            if not seg or ":" not in seg:
                raise ValueError(f"invalid split segment: {part!r}")
            lhs, rhs = (s.strip() for s in seg.split(":", 1))
            count = int(rhs)
            if count < 0:
                raise ValueError(f"negative split count in {part!r}")
            if lhs == "*":
                default = count
                continue
            m = _SPLIT_RANGE_RE.match(lhs)
            if not m:
                raise ValueError(f"invalid split layer selector: {lhs!r}")
            a = int(m.group(1))
            b = int(m.group(2)) if m.group(2) is not None else a
            if b < a:
                raise ValueError(f"reversed split layer range: {lhs!r}")
            if b > upper:
                raise ValueError(
                    f"split layer index {b} in {lhs!r} exceeds maximum {upper}"
                )
            for i in range(a, b + 1):
                out[i] = count
        if default is not None:
            if max_layers is not None:
                for i in range(max_layers):
                    out.setdefault(i, default)
            elif not out:
                return default
        return out
    raise ValueError(f"unsupported cpu_moe_split_experts type: {type(value).__name__}")


def format_split_spec(
    counts: dict[int, int], expected_layers: list[int] | range | int | None = None
) -> int | str:
    """Compact per-layer counts into a range spec string, or a scalar int when uniform across
    all expected layers (or a contiguous 0..N-1 map when expected_layers is omitted)."""
    if expected_layers is not None:
        exp = (
            list(range(expected_layers))
            if isinstance(expected_layers, int)
            else sorted(set(expected_layers))
        )
        all_keys = sorted(set(exp) | set(counts.keys()))
        full = {idx: counts.get(idx, 0) for idx in all_keys}
    else:
        full = dict(counts)
    if not full:
        return 0
    ordered = sorted(full.items())
    vals = {v for _, v in ordered}
    if len(vals) == 1:
        if expected_layers is not None:
            return ordered[0][1]
        # Without expected_layers, only collapse to a scalar when keys cover 0..N-1 contiguously;
        # otherwise layer 0 (or an interior gap) would be implicitly offloaded by a scalar spec.
        if ordered[0][0] == 0 and ordered[-1][0] == len(ordered) - 1:
            return ordered[0][1]
    runs: list[tuple[int, int, int]] = []
    for idx, val in ordered:
        if runs and runs[-1][1] + 1 == idx and runs[-1][2] == val:
            a, _, v = runs[-1]
            runs[-1] = (a, idx, v)
        else:
            runs.append((idx, idx, val))
    return ",".join(f"{a}:{v}" if a == b else f"{a}-{b}:{v}" for a, b, v in runs)


def starting_experts_from_config(raw, max_experts: int | None) -> int:
    """Derive a scalar seed for uniform Phase 1 search from an int or per-layer config spec."""
    parsed = parse_split_spec(raw)
    if isinstance(parsed, int) and parsed > 0:
        return parsed
    if isinstance(parsed, dict) and parsed:
        vals = sorted(parsed.values())
        return vals[len(vals) // 2]
    return (max_experts or 256) // 4


def inspect_checkpoint_layers(model_dir: pathlib.Path) -> dict:
    """Read per-layer expert counts, MiB/expert, non-expert MiB, and shared-KV sources
    directly from config.json and safetensors JSON headers (zero tensor reads)."""
    kv_sources: list[int] = []
    try:
        cfg = json.loads((model_dir / "config.json").read_text())

        def find_kv(d):
            if isinstance(d, dict):
                if isinstance(d.get("kv_source_layer_ids"), list):
                    return [int(x) for x in d["kv_source_layer_ids"]]
                for v in d.values():
                    r = find_kv(v)
                    if r is not None:
                        return r
            return None

        found = find_kv(cfg)
        if found:
            kv_sources = sorted(found)
    except (OSError, ValueError):
        pass

    trellis_bytes: dict[tuple[str, int], int] = {}
    all_exp_bytes: dict[tuple[str, int], int] = {}
    max_exp_idx: dict[tuple[str, int], int] = {}
    non_exp_bytes: dict[tuple[str, int], int] = {}

    if model_dir.is_dir():
        for sf in sorted(model_dir.glob("*.safetensors")):
            try:
                with open(sf, "rb") as f:
                    raw_len = f.read(8)
                    if len(raw_len) < 8:
                        continue
                    hdr_len = struct.unpack("<Q", raw_len)[0]
                    hdr = json.loads(f.read(hdr_len))
            except (OSError, ValueError, struct.error):
                continue
            for key, meta in hdr.items():
                if key == "__metadata__" or not isinstance(meta, dict):
                    continue
                offs = meta.get("data_offsets")
                if not isinstance(offs, list) or len(offs) != 2:
                    continue
                nbytes = int(offs[1]) - int(offs[0])
                em = _EXPERT_KEY_RE.search(key)
                if em:
                    comp, lidx, eidx, suffix = (
                        em.group(1),
                        int(em.group(2)),
                        int(em.group(3)),
                        em.group(4),
                    )
                    lk = (comp, lidx)
                    all_exp_bytes[lk] = all_exp_bytes.get(lk, 0) + nbytes
                    if suffix.endswith(".trellis") or suffix == "trellis":
                        trellis_bytes[lk] = trellis_bytes.get(lk, 0) + nbytes
                    if eidx > max_exp_idx.get(lk, -1):
                        max_exp_idx[lk] = eidx
                    continue
                lm = _LAYER_KEY_RE.search(key)
                if lm:
                    lk = (lm.group(1), int(lm.group(2)))
                    non_exp_bytes[lk] = non_exp_bytes.get(lk, 0) + nbytes

    main_layers: dict[int, dict] = {}
    draft_layers: dict[int, dict] = {}
    for (comp, lidx), max_e in sorted(max_exp_idx.items()):
        n_exp = max_e + 1
        eb = trellis_bytes.get((comp, lidx)) or all_exp_bytes.get((comp, lidx), 0)
        entry = {
            "num_experts": n_exp,
            "mib_per_expert": eb / n_exp / (1024 * 1024),
            "non_expert_mib": non_exp_bytes.get((comp, lidx), 0) / (1024 * 1024),
        }
        if comp == "layers":
            main_layers[lidx] = entry
        else:
            draft_layers[lidx] = entry
    return {"main": main_layers, "draft": draft_layers, "kv_source_layer_ids": kv_sources}


def parse_layer_placement(log_text: str, active_gpus: list[int]) -> dict:
    """Parse final layer -> GPU placement and split counts from a server startup log.
    Uses explicit 'on cuda:N' when logged; falls back to sequential rollover tracking."""
    matches = list(_PLACEMENT_LOG_RE.finditer(log_text))
    main: dict[int, dict] = {}
    draft: dict[int, dict] = {}
    has_explicit_dev = any(m.group(5) is not None for m in matches)

    gpu_pos = 0
    seen_main: set[int] = set()
    for m in matches:
        key = m.group(1)
        first, end_idx, total = int(m.group(2)), int(m.group(3)), int(m.group(4))
        explicit = int(m.group(5)) if m.group(5) is not None else None
        lm = _LAYER_KEY_RE.search(key)
        if not lm:
            continue
        comp, lidx = lm.group(1), int(lm.group(2))
        split_k = end_idx - first
        if comp == "mtp":
            gpu = explicit if explicit is not None else (active_gpus[0] if active_gpus else 0)
            draft[lidx] = {"gpu": gpu, "split": split_k, "total": total}
        else:
            if has_explicit_dev and explicit is not None:
                gpu = explicit
            else:
                if lidx in seen_main and gpu_pos + 1 < len(active_gpus):
                    gpu_pos += 1
                seen_main.add(lidx)
                gpu = active_gpus[gpu_pos] if active_gpus else 0
            main[lidx] = {"gpu": gpu, "split": split_k, "total": total}
    return {"main": main, "draft": draft}


def group_layers_by_gpu(placement_main: dict[int, dict]) -> dict[int, list[int]]:
    """Map GPU index -> sorted list of main layer indices resident on that GPU."""
    by_gpu: dict[int, list[int]] = {}
    for lidx, info in sorted(placement_main.items()):
        by_gpu.setdefault(info["gpu"], []).append(lidx)
    return by_gpu


def can_shift_boundary_layer(
    l_move: int, next_gpu_layers: list[int], kv_sources: list[int]
) -> bool:
    """True when moving l_move onto the next GPU avoids adding a new shared KV pool replica."""
    if not kv_sources:
        return True
    if l_move in kv_sources:
        return False
    prev_sources = [s for s in kv_sources if s < l_move]
    if not prev_sources:
        return False
    src = prev_sources[-1]
    next_sources = [s for s in kv_sources if s > l_move]
    upper = next_sources[0] if next_sources else 10**9
    # Next GPU already reads `src` iff it holds at least one layer in (l_move, upper)
    return any(l_move < l < upper for l in next_gpu_layers)


def _layer_mib(layer_info: dict[int, dict], lidx: int, fallback: float) -> float:
    info = layer_info.get(lidx)
    if info and info.get("mib_per_expert", 0) > 0:
        return info["mib_per_expert"]
    return fallback


def allocate_gpu0_budget(
    surplus_mib: float,
    main_layers: list[int],
    main_base_k: int,
    main_info: dict[int, dict],
    draft_placement: dict[int, dict],
    draft_info: dict[int, dict],
    tune_draft: bool,
    fallback_mib: float = 12.7,
) -> tuple[int, dict[int, int]]:
    """Jointly allocate GPU 0 surplus MiB between MTP draft layers and GPU 0's main layers.

    Returns (new_main_k_for_gpu0, new_draft_map). Never shrinks any MTP layer's GPU slots
    below its baseline, prioritizes mtp.0 then mtp.1, and leaves mtp.2+ unchanged.
    """
    draft_map = {idx: info["split"] for idx, info in sorted(draft_placement.items())}
    rem = max(0.0, surplus_mib)

    if tune_draft and draft_map and rem > 0:
        d_idxs = sorted(draft_map)
        n_d = len(d_idxs)
        if n_d == 1:
            weights = [1.0]
            gpu_caps = [0.56]
        elif n_d == 2:
            weights = [0.7, 0.3]
            gpu_caps = [0.56, 0.38]
        else:
            # Stage 4/5 finding: mtp.0 draws the largest decode stall, mtp.1 second,
            # while mtp.2+ already hits >99% at baseline GPU slots and must not shrink.
            weights = [0.7, 0.3] + [0.0] * (n_d - 2)
            gpu_caps = [0.56, 0.38] + [0.0] * (n_d - 2)

        mtp_budget = rem * 0.45
        spent = 0.0
        for pos, midx in enumerate(d_idxs):
            w = weights[pos]
            if w <= 0:
                continue
            cur_k = draft_map[midx]
            d_total = draft_placement[midx]["total"]
            mib_e = _layer_mib(draft_info, midx, 16.9)
            min_k = max(0, d_total - max(1, int(round(d_total * gpu_caps[pos]))))
            max_reduce = max(0, cur_k - min_k)
            want_reduce = int((mtp_budget * w) // mib_e)
            reduce = min(max_reduce, want_reduce)
            if reduce > 0:
                draft_map[midx] = cur_k - reduce
                spent += reduce * mib_e
        rem = max(0.0, rem - spent)

    step_mib = sum(_layer_mib(main_info, l, fallback_mib) for l in main_layers)
    delta_main = int(rem // step_mib) if step_mib > 0 else 0
    new_main_k = max(0, main_base_k - delta_main)
    return new_main_k, draft_map


def _is_unset_split(value) -> bool:
    """True when a split config value is unset (None or blank string, matching TabbyConfig)."""
    return value is None or (isinstance(value, str) and not value.strip())


def complete_draft_placement(
    base_res: dict, ckpt_info: dict, base_cfg: dict | None = None
) -> dict[int, dict]:
    """Build a complete per-layer MTP draft placement map including GPU-only (split=0) layers.

    GPU-only draft layers emit no 'CPU split experts' log line during load, so reconstructing
    only from parsed log entries would drop zero-count layers and risk collapsing e.g.
    '0:0,1-2:96' into scalar 96.
    """
    raw_draft = (base_res.get("placement") or {}).get("draft") or {}
    draft_info = ckpt_info.get("draft") or {}
    draft_cfg = (base_cfg or {}).get("draft_model") or {}
    is_mtp = draft_cfg.get("draft_mode") == "mtp"
    if not raw_draft and not is_mtp:
        return {}

    indices: set[int] = set(raw_draft.keys())
    indices.update(draft_info.keys())
    cfg_raw = draft_cfg.get("draft_cpu_moe_split_experts")
    if not _is_unset_split(cfg_raw):
        try:
            parsed_cfg = parse_split_spec(
                cfg_raw, max_layers=len(draft_info) if draft_info else None
            )
        except ValueError:
            parsed_cfg = None
        if isinstance(parsed_cfg, dict):
            indices.update(parsed_cfg.keys())
    if not indices:
        return {}

    active_gpus = [i for i, b in enumerate(base_res.get("split") or []) if b > 0]
    default_gpu = (
        next(iter(raw_draft.values()))["gpu"]
        if raw_draft
        else (active_gpus[0] if active_gpus else 0)
    )
    default_total = (
        next(iter(raw_draft.values()))["total"]
        if raw_draft
        else next((v["num_experts"] for v in draft_info.values() if v.get("num_experts")), 256)
    )
    out: dict[int, dict] = {}
    for idx in sorted(indices):
        if idx in raw_draft:
            out[idx] = dict(raw_draft[idx])
        else:
            total = (draft_info.get(idx) or {}).get("num_experts") or default_total
            out[idx] = {"gpu": default_gpu, "split": 0, "total": total}
    return out


def plan_per_layer_candidates(
    base_res: dict,
    gpus: list[dict],
    ckpt_info: dict,
    margin_mib: int,
    tune_draft: bool,
    rebalance_gpu0: bool = True,
    base_cfg: dict | None = None,
) -> list[dict]:
    """Build per-layer (+ optional joint MTP draft) candidates from a passing uniform run."""
    placement = base_res.get("placement") or {}
    main_pl = placement.get("main") or {}
    draft_pl = complete_draft_placement(base_res, ckpt_info, base_cfg)
    if not main_pl:
        return []

    by_gpu = group_layers_by_gpu(main_pl)
    active_gpus = [i for i, b in enumerate(base_res["split"]) if b > 0 and i in by_gpu]
    if not active_gpus:
        return []

    base_k = base_res["experts"]
    if not isinstance(base_k, int):
        return []

    main_info = ckpt_info.get("main") or {}
    draft_info = ckpt_info.get("draft") or {}
    kv_sources = ckpt_info.get("kv_source_layer_ids") or []
    free_mib = base_res.get("free_mib") or {}
    # Reserve a 128 MiB cushion above margin_mib so minor run-to-run jitter passes first try
    target_margin = margin_mib + 128
    fallback_mib = (
        sum(v["mib_per_expert"] for v in main_info.values()) / len(main_info)
        if main_info
        else 12.7
    )
    draft_gpu = next(iter(draft_pl.values()))["gpu"] if draft_pl else active_gpus[0]

    # Candidate 1: in-place per-GPU reclamation (preserves layer -> GPU boundaries)
    in_place_layers: dict[int, int] = {}
    in_place_draft = {idx: info["split"] for idx, info in sorted(draft_pl.items())}
    in_place_split = list(base_res["split"])
    for g in active_gpus:
        layers_g = by_gpu[g]
        surplus = max(0.0, free_mib.get(g, 0) - target_margin)
        if g == draft_gpu and draft_pl:
            k_g, in_place_draft = allocate_gpu0_budget(
                surplus, layers_g, base_k, main_info, draft_pl, draft_info,
                tune_draft, fallback_mib,
            )
            layer_step = sum(_layer_mib(main_info, l, fallback_mib) for l in layers_g)
            added_mib = (base_k - k_g) * layer_step
            added_mib += sum(
                (draft_pl[i]["split"] - in_place_draft[i]) * _layer_mib(draft_info, i, 16.9)
                for i in in_place_draft
            )
        else:
            step_mib = sum(_layer_mib(main_info, l, fallback_mib) for l in layers_g)
            delta = int(surplus // step_mib) if step_mib > 0 else 0
            k_g = max(0, base_k - delta)
            added_mib = (base_k - k_g) * step_mib
        for l in layers_g:
            in_place_layers[l] = k_g
        if added_mib > 0:
            max_card = g_size(gpus[g])
            need_gib = as_budget(min(max_card, in_place_split[g] + math.ceil(added_mib / 1024)))
            if need_gib > in_place_split[g]:
                in_place_split[g] = need_gib

    candidates: list[dict] = []
    base_draft_map = {idx: info["split"] for idx, info in sorted(draft_pl.items())}
    if any(v != base_k for v in in_place_layers.values()) or in_place_draft != base_draft_map:
        candidates.append(
            dict(
                name="in_place",
                split=in_place_split,
                layer_map=in_place_layers,
                draft_map=in_place_draft,
                planned_by_gpu={g: list(ls) for g, ls in by_gpu.items()},
                rebalanced=False,
            )
        )

    # Candidate 2: shift GPU 0's last layer onto GPU 1 when GPU 0 holds many more layers
    if rebalance_gpu0 and len(active_gpus) >= 2:
        g0, g1 = active_gpus[0], active_gpus[1]
        l0, l1 = by_gpu[g0], by_gpu[g1]
        if len(l0) >= len(l1) + 4 and len(l0) >= 2 and can_shift_boundary_layer(
            l0[-1], l1, kv_sources
        ):
            l_move = l0[-1]
            e_total = main_pl[l_move]["total"]
            move_mib_e = _layer_mib(main_info, l_move, fallback_mib)
            move_non_exp = (main_info.get(l_move) or {}).get("non_expert_mib", 350.0)
            if move_non_exp <= 0:
                move_non_exp = 350.0
            move_vram = (e_total - base_k) * move_mib_e + move_non_exp
            l1_new = [l_move] + list(l1)
            l0_new = list(l0[:-1])

            g1_surplus = free_mib.get(g1, 0) - target_margin
            g1_need = move_vram - g1_surplus
            g1_step = sum(_layer_mib(main_info, l, fallback_mib) for l in l1_new)
            if g1_need > 0 and g1_step > 0:
                k1 = base_k + math.ceil(g1_need / g1_step)
            elif g1_need < 0 and g1_step > 0:
                k1 = max(0, base_k - int((-g1_need) // g1_step))
            else:
                k1 = base_k

            k1_cap = min(e_total - 32, int(e_total * 0.45)) if e_total >= 64 else e_total - 1
            if k1 <= k1_cap:
                g0_surplus = max(0.0, free_mib.get(g0, 0) - target_margin + move_vram)
                k0, rebal_draft = allocate_gpu0_budget(
                    g0_surplus, l0_new, base_k, main_info,
                    draft_pl if g0 == draft_gpu else {}, draft_info,
                    tune_draft and g0 == draft_gpu, fallback_mib,
                )
                rebal_layers = dict(in_place_layers)
                for l in l0_new:
                    rebal_layers[l] = k0
                for l in l1_new:
                    rebal_layers[l] = k1
                rebal_split = list(base_res["split"])
                for g in active_gpus[2:]:
                    rebal_split[g] = in_place_split[g]
                planned_rebal = {g: list(ls) for g, ls in by_gpu.items()}
                planned_rebal[g0] = l0_new
                planned_rebal[g1] = l1_new
                candidates.append(
                    dict(
                        name="rebalance_gpu0",
                        split=rebal_split,
                        layer_map=rebal_layers,
                        draft_map=rebal_draft if g0 == draft_gpu else dict(base_draft_map),
                        planned_by_gpu=planned_rebal,
                        rebalanced=True,
                    )
                )

    return candidates


def _float_tps(value) -> float | None:
    """Parse a finite numeric throughput value; ignore non-numeric markers like 'Indeterminate'."""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def score_result(res: dict) -> tuple[float, float]:
    """Compare passing test results: prioritize longest-prompt prefill T/s, then mean decode."""
    prompts = res.get("prompts") or []
    if not prompts:
        return (0.0, 0.0)
    longest = max(prompts, key=lambda p: p.get("prompt_tokens", 0))
    pf = _float_tps(longest.get("prefill_tps")) or 0.0
    decs = [v for p in prompts if (v := _float_tps(p.get("decode_tps"))) is not None]
    dec = sum(decs) / len(decs) if decs else 0.0
    return (pf, dec)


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

    def runtime_test(
        self,
        split: list,
        experts: int | str,
        spec: list[str],
        draft_experts: int | str | None = None,
        allow_load_fail: bool = False,
    ) -> dict:
        """Load the layout and send the test prompts (`spec` as from parse_test_tokens). Raises
        TuneError when a prompt fails for a reason a smaller budget cannot fix."""
        srv = self._server()
        # In the record from the start, as failed until every prompt has passed, so a run that
        # stops the search is not recorded as a pass
        result = dict(
            kind="test", split=list(split), experts=experts, prompts=[], ok=False,
            oom_gpu=None, log=str(srv.log_path),
        )
        if draft_experts is not None:
            result["draft_experts"] = draft_experts
        self.trials.append(result)
        poller = None
        exp_label = f"{experts:4d}" if isinstance(experts, int) else str(experts)
        try:
            poller = MemPoller()
            if draft_experts is None:
                srv.start(split, experts)
            else:
                srv.start(split, experts, draft_experts)
            if not srv.wait_loaded(self.args.load_timeout):
                if allow_load_fail:
                    text = flat_log(srv.log_path)
                    vram_err = r"Insufficient VRAM|OutOfMemoryError|CUDA out of memory"
                    if not re.search(vram_err, text):
                        tail = srv.log_path.read_text(errors="replace")[-3000:]
                        raise TuneError(
                            f"server exited for another reason ({srv.log_path}):\n{tail}"
                        )
                    oom = re.findall(r"GPU (\d+) has a total capacity", text)
                    result["load_failed"] = True
                    result["oom_gpu"] = int(oom[-1]) if oom else None
                    active = [i for i, b in enumerate(split) if b > 0]
                    result["placement"] = parse_layer_placement(text, active)
                    return result
                raise TuneError(f"layout that loaded before failed to load now; see {srv.log_path}")
            active = [i for i, b in enumerate(split) if b > 0]
            result["placement"] = parse_layer_placement(flat_log(srv.log_path), active)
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
                    log(f"test  split {split}  experts {exp_label}: {n:7d}-token prompt ok, "
                        f"prefill {rec.get('prefill_tps')} T/s, decode {rec.get('decode_tps')} T/s")
                    continue
                if result["oom_gpu"] is None and not_memory:
                    raise TuneError(f"the {n}-token test prompt failed, not for lack of memory: "
                                    f"{rec['error']}; see {srv.log_path}")
                log(f"test  split {split}  experts {exp_label}: {n:7d}-token prompt FAILED ("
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


def _bump_gpu_layers(
    layer_map: dict[int, int],
    layers_on_gpu: list[int],
    deficit_mib: float,
    main_info: dict[int, dict],
    max_experts: int,
    fallback_mib: float,
) -> bool:
    """Increase CPU expert counts on `layers_on_gpu` to recover `deficit_mib`."""
    if not layers_on_gpu:
        return False
    step_mib = sum(_layer_mib(main_info, l, fallback_mib) for l in layers_on_gpu)
    bump = max(2, math.ceil(deficit_mib / step_mib)) if step_mib > 0 else 4
    cap = max(1, max_experts - 1)
    changed = False
    for l in layers_on_gpu:
        nxt = min(cap, layer_map[l] + bump)
        if nxt > layer_map[l]:
            layer_map[l] = nxt
            changed = True
    return changed


def _step_back_draft(draft_map: dict[int, int], base_draft: dict[int, int]) -> bool:
    """Move expanded MTP draft layers halfway back toward their baseline CPU split."""
    changed = False
    for idx, base_k in base_draft.items():
        cur_k = draft_map.get(idx, base_k)
        if cur_k < base_k:
            draft_map[idx] = cur_k + max(4, (base_k - cur_k + 1) // 2)
            if draft_map[idx] > base_k:
                draft_map[idx] = base_k
            changed = True
    return changed


def refine_per_layer_candidate(
    tuner: Tuner,
    candidate: dict,
    spec: list[str],
    ckpt_info: dict,
    base_draft: dict[int, int],
    tune_draft: bool,
    pin_draft: bool | None = None,
) -> dict | None:
    """Verify a per-layer (+ optional draft) candidate with closed-loop backoff."""
    args = tuner.args
    main_info = ckpt_info.get("main") or {}
    fallback_mib = (
        sum(v["mib_per_expert"] for v in main_info.values()) / len(main_info)
        if main_info
        else 12.7
    )
    max_exp = args.max_experts or 384

    cand_split = list(candidate["split"])
    layer_map = dict(candidate["layer_map"])
    draft_map = dict(candidate["draft_map"])
    planned = candidate["planned_by_gpu"]
    rebalanced = candidate["rebalanced"]
    active_gpus = [i for i, b in enumerate(cand_split) if b > 0]
    draft_gpu = active_gpus[0]
    emit_draft = (tune_draft if pin_draft is None else pin_draft) and bool(draft_map)
    main_layers_all = sorted(layer_map)
    draft_layers_all = sorted(set(base_draft) | set(draft_map))

    for rnd in range(args.max_rounds):
        exp_spec = format_split_spec(layer_map, expected_layers=main_layers_all)
        d_spec = (
            format_split_spec(draft_map, expected_layers=draft_layers_all)
            if emit_draft
            else None
        )
        log(
            f"per-layer [{candidate['name']}] round {rnd + 1}: split {cand_split} "
            f"experts={exp_spec}" + (f" draft={d_spec}" if d_spec is not None else "")
        )
        res = tuner.runtime_test(
            cand_split, exp_spec, spec, draft_experts=d_spec, allow_load_fail=True
        )
        actual_main = (res.get("placement") or {}).get("main") or {}
        actual_by_gpu = group_layers_by_gpu(actual_main) if actual_main else planned

        if res.get("load_failed"):
            g_fail = res.get("oom_gpu")
            if g_fail is None and actual_main:
                # If an earlier GPU spilled a layer forward before rollover overflowed the last GPU,
                # back off that spilling GPU first so layers settle onto their planned cards.
                for g in active_gpus[:-1]:
                    if len(actual_by_gpu.get(g, [])) < len(planned.get(g, [])):
                        g_fail = g
                        break
            if g_fail is None or g_fail not in planned:
                g_fail = active_gpus[-1]
            moved = _bump_gpu_layers(
                layer_map, planned.get(g_fail) or actual_by_gpu.get(g_fail, []),
                1024.0, main_info, max_exp, fallback_mib,
            )
            if g_fail == draft_gpu and tune_draft:
                moved = _step_back_draft(draft_map, base_draft) or moved
            if not moved:
                return None
            continue

        free = res.get("free_mib") or {}
        short = {i: free[i] for i in active_gpus if i in free and free[i] < args.margin_mib}
        if res["ok"] and not short:
            # Verify that a requested GPU 0 rebalance actually moved the boundary layer off GPU 0
            if rebalanced and actual_main:
                g0 = active_gpus[0]
                if len(actual_by_gpu.get(g0, [])) > len(planned.get(g0, [])):
                    if cand_split[g0] > 1:
                        lower_budget(cand_split, g0, 1, tuner.gpus)
                        log(f"per-layer [{candidate['name']}]: boundary layer stayed on GPU {g0}; "
                            f"lowering budget to {cand_split[g0]} GiB")
                        continue
            res["candidate"] = candidate["name"]
            return res

        # Back off only the GPU(s) that OOM'd or fell below margin_mib
        changed = False
        if res.get("oom_gpu") is not None:
            g = res["oom_gpu"]
            targets = actual_by_gpu.get(g) or planned.get(g, [])
            changed = _bump_gpu_layers(layer_map, targets, 1024.0, main_info, max_exp, fallback_mib)
            if g == draft_gpu and tune_draft:
                changed = _step_back_draft(draft_map, base_draft) or changed
        elif short:
            for g, f_mib in sorted(short.items()):
                deficit = (args.margin_mib - f_mib) + 128.0
                # If an earlier GPU spilled layers onto `g`, back off the spilling GPU too
                spilled = [
                    pg for pg in active_gpus
                    if pg < g and len(actual_by_gpu.get(pg, [])) < len(planned.get(pg, []))
                ]
                targets = actual_by_gpu.get(g) or planned.get(g, [])
                if _bump_gpu_layers(layer_map, targets, deficit, main_info, max_exp, fallback_mib):
                    changed = True
                for pg in spilled:
                    if _bump_gpu_layers(
                        layer_map, planned.get(pg, []), 512.0, main_info, max_exp, fallback_mib
                    ):
                        changed = True
                if g == draft_gpu and tune_draft and deficit > 512:
                    if _step_back_draft(draft_map, base_draft):
                        changed = True
        else:
            g = min(active_gpus, key=lambda i: free.get(i, 0))
            targets = actual_by_gpu.get(g) or planned.get(g, [])
            changed = _bump_gpu_layers(layer_map, targets, 1024.0, main_info, max_exp, fallback_mib)
        if not changed:
            return None
    return None


def tune_per_layer(
    tuner: Tuner,
    base_res: dict,
    spec: list[str],
    ckpt_info: dict,
    tune_draft: bool,
    rebalance_gpu0: bool = True,
    base_cfg: dict | None = None,
) -> dict:
    """Refine a passing uniform baseline into a verified per-layer (+ optional MTP) layout."""
    cfg = base_cfg if base_cfg is not None else getattr(tuner, "base_cfg", None)
    candidates = plan_per_layer_candidates(
        base_res, tuner.gpus, ckpt_info, tuner.args.margin_mib,
        tune_draft=tune_draft, rebalance_gpu0=rebalance_gpu0, base_cfg=cfg,
    )
    if not candidates:
        log("per-layer: no additional headroom to reclaim; keeping uniform layout")
        return base_res

    draft_pl = complete_draft_placement(base_res, ckpt_info, cfg)
    base_draft = {idx: info["split"] for idx, info in sorted(draft_pl.items())}
    draft_cfg = (cfg or {}).get("draft_model") or {}
    # If draft_cpu_moe_split_experts was inherited (None or blank), changing cpu_moe_split_experts
    # to a per-layer string would silently alter MTP's split unless we pin the resolved draft map.
    draft_inherited = _is_unset_split(draft_cfg.get("draft_cpu_moe_split_experts"))
    pin_draft = bool(base_draft) and (tune_draft or draft_inherited)
    best = base_res
    best_score = score_result(base_res)
    for cand in candidates:
        res = refine_per_layer_candidate(
            tuner, cand, spec, ckpt_info, base_draft, tune_draft, pin_draft=pin_draft
        )
        if res is None:
            log(
                f"per-layer [{cand['name']}]: did not converge within "
                f"{tuner.args.max_rounds} rounds"
            )
            continue
        sc = score_result(res)
        log(f"per-layer [{cand['name']}]: PASSED (prefill {sc[0]:.1f} T/s, decode {sc[1]:.1f} T/s)")
        if sc > best_score:
            best, best_score = res, sc
    return best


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
    ap.add_argument(
        "--per-layer",
        action="store_true",
        help="after finding a passing uniform split, reclaim per-GPU VRAM headroom into a "
             "per-layer cpu_moe_split_experts spec (and test shifting one layer off GPU 0)",
    )
    ap.add_argument(
        "--tune-draft",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="jointly allocate GPU 0 headroom with draft_cpu_moe_split_experts for MTP "
             "(default: enabled with --per-layer when draft_mode is mtp)",
    )
    ap.add_argument(
        "--no-rebalance-gpu0",
        action="store_true",
        help="with --per-layer, keep uniform layer->GPU boundaries instead of testing a "
             "1-layer shift from GPU 0 to GPU 1",
    )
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
    ignored_env = sorted(k for k in os.environ if Server._is_conflicting_env(k))
    if ignored_env:
        log(
            "ignoring conflicting environment overrides during trials: "
            + ", ".join(ignored_env)
        )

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
    if args.experts_start is not None:
        start = args.experts_start
    else:
        try:
            start = starting_experts_from_config(mdl.get("cpu_moe_split_experts"), args.max_experts)
        except ValueError as e:
            sys.exit(str(e))

    draft_cfg = base_cfg.get("draft_model") or {}
    is_mtp = draft_cfg.get("draft_mode") == "mtp"
    tune_draft = args.tune_draft if args.tune_draft is not None else (args.per_layer and is_mtp)
    if tune_draft and not args.per_layer:
        sys.exit("--tune-draft requires --per-layer")

    workdir = pathlib.Path(tempfile.mkdtemp(prefix="tune_gpu_split_"))
    out_path = pathlib.Path(args.out) if args.out else workdir / "trials.json"
    log(f"model {mdl['model_name']}, {args.max_experts or '?'} experts per layer; start split "
        f"{split}, experts {start}; test prompts {','.join(spec)} (resolved against the loaded "
        f"model's max_seq_len); logs in {workdir}")

    tuner = Tuner(args, base_cfg, gpus, workdir)
    final, stopped, per_layer_error = None, None, None
    try:
        final = search(tuner, split, start, spec)
        if final is not None and args.per_layer:
            ckpt_info = inspect_checkpoint_layers(model_dir)
            try:
                final = tune_per_layer(
                    tuner,
                    final,
                    spec,
                    ckpt_info,
                    tune_draft=tune_draft and is_mtp,
                    rebalance_gpu0=not args.no_rebalance_gpu0,
                    base_cfg=base_cfg,
                )
            except TuneError as e:
                per_layer_error = str(e)
                stopped = per_layer_error
    except TuneError as e:
        stopped = str(e)
    finally:
        with open(out_path, "w") as f:
            json.dump(
                dict(
                    config=str(cfg_path),
                    gpus=gpus,
                    trials=tuner.trials,
                    result=final,
                    stopped=stopped,
                    per_layer_error=per_layer_error,
                ),
                f,
                indent=1,
            )

    print()
    if final is None:
        log(f"stopped: {stopped}" if stopped else
            f"no layout passed within {args.max_rounds} rounds")
        log(f"record in {out_path}")
        sys.exit(1)
    if per_layer_error is not None:
        log(
            f"WARNING: per-layer tuning failed: {per_layer_error}\n"
            "Falling back to the passing uniform layout below "
            "(exiting non-zero because --per-layer did not complete)."
        )
        log("Fallback uniform result:")
    else:
        log("Result:")
    print(f"\n  gpu_split: [{','.join(str(x) for x in final['split'])}]")
    exp_out = f'"{final["experts"]}"' if isinstance(final["experts"], str) else final["experts"]
    print(f"  cpu_moe_split_experts: {exp_out}")
    if "draft_experts" in final:
        d_val = final["draft_experts"]
        d_out = f'"{d_val}"' if isinstance(d_val, str) else d_val
        print(f"  draft_cpu_moe_split_experts: {d_out}")
    print()
    by_gpu = group_layers_by_gpu((final.get("placement") or {}).get("main") or {})
    print("  GPU  peak MiB  free MiB  layers")
    for g in gpus:
        i = g["index"]
        ls = by_gpu.get(i) or []
        ltxt = f"L{ls[0]}-L{ls[-1]}" if ls else "-"
        peak_i = final["peak_mib"].get(i, 0)
        free_i = final["free_mib"].get(i, 0)
        print(f"  {i:3d}  {peak_i:8d}  {free_i:8d}  {ltxt}")
    print()
    for p in final["prompts"]:
        print(f"  {p['prompt_tokens']:7d}-token prompt: prefill {p.get('prefill_tps')} T/s, "
              f"decode {p.get('decode_tps')} T/s")
    loads = sum(1 for t in tuner.trials if t["kind"] == "load")
    print(f"\n  {loads} load probes, {sum(1 for t in tuner.trials if t['kind'] == 'test')} test runs; "
          f"record in {out_path}")
    if per_layer_error is not None:
        sys.exit(1)


def g_size(gpu: dict) -> int:
    """A card's size in whole GiB: budgets above it all mean 'the whole card'."""
    return round(gpu["total"] / 1024)


if __name__ == "__main__":
    main()
