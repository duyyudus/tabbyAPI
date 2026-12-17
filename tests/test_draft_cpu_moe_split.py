"""Configure the MTP CPU expert split without loading weights or requiring a GPU."""

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from backends.exllamav3 import model as backend
from common.config_models import DraftModelConfig
from common.tabby_config import TabbyConfig
from endpoints.core.types.model import DraftModelLoadRequest, ModelLoadRequest
from endpoints.core.utils.model import get_load_option_schema


class ReachedMTP(Exception):
    """Stop container creation when the engine receives its MTP config."""


@pytest.fixture
def load_mtp(monkeypatch, tmp_path):
    params = SimpleNamespace(moe_cpu_split=0, draft_moe_cpu_split=None)
    engine = SimpleNamespace(infer_params=params, model_classes={})
    hf = SimpleNamespace(hf_config=None, tokenizer_config=None, generation_config=None)
    monkeypatch.setattr(backend.Config, "from_directory", Mock(return_value=engine))
    monkeypatch.setattr(backend.Tokenizer, "from_config", Mock(return_value=None))
    monkeypatch.setattr(backend.ExllamaV3Container, "find_bos_token", lambda self: None)

    def build(config, component="text"):
        if component == "mtp":
            assert config is engine
            raise ReachedMTP
        return Mock()

    monkeypatch.setattr(backend.Model, "from_config", build)

    def load(draft, **kwargs):
        asyncio.run(backend.ExllamaV3Container.create(tmp_path, hf, draft_model=draft, **kwargs))

    return params, load


@pytest.mark.parametrize(
    "setting,engine_default,expected",
    [("", None, None), ("", 80, 80), ("96", 80, 96), ("0", 80, 0)],
)
def test_yaml_split_reaches_mtp_only(
    tmp_path, monkeypatch, load_mtp, setting, engine_default, expected
):
    params, load = load_mtp
    params.draft_moe_cpu_split = engine_default
    monkeypatch.delenv("TABBY_DRAFT_MODEL_DRAFT_CPU_MOE_SPLIT_EXPERTS", raising=False)
    path = tmp_path / "split.yml"
    path.write_text(
        "model:\n  cpu_moe_split_experts: 115\n"
        f"draft_model:\n  draft_mode: mtp\n  draft_cpu_moe_split_experts: {setting}\n"
    )
    config = TabbyConfig()
    config.load({"config": {"config": str(path)}})
    with pytest.raises(ReachedMTP):
        load(
            config.draft_model.model_dump(exclude_none=True),
            cpu_moe_split_experts=config.model.cpu_moe_split_experts,
        )
    assert params.moe_cpu_split == 115
    assert params.draft_moe_cpu_split == expected


def test_old_engine_only_requires_support_for_explicit_override(load_mtp):
    params, load = load_mtp
    del params.draft_moe_cpu_split
    with pytest.raises(ReachedMTP):
        load({"draft_mode": "mtp"})
    with pytest.raises(ValueError, match="does not support draft_cpu_moe_split_experts"):
        load({"draft_mode": "mtp", "draft_cpu_moe_split_experts": 96})


@pytest.mark.parametrize("kwargs", [{"cpu_moe_offload_layers": 1}, {"tensor_parallel": True}])
def test_draft_only_split_rejects_incompatible_modes(load_mtp, kwargs):
    _, load = load_mtp
    with pytest.raises(ValueError, match="draft_cpu_moe_split_experts"):
        load({"draft_mode": "mtp", "draft_cpu_moe_split_experts": 96}, **kwargs)


def test_config_and_request_schema():
    for schema in (DraftModelConfig, DraftModelLoadRequest):
        assert schema().draft_cpu_moe_split_experts is None
        with pytest.raises(ValidationError):
            schema(draft_cpu_moe_split_experts=-1)
    request = ModelLoadRequest(
        model_name="m", draft_model={"draft_mode": "mtp", "draft_cpu_moe_split_experts": 0}
    )
    assert request.model_dump(exclude_unset=True)["draft_model"]["draft_cpu_moe_split_experts"] == 0
    fields = {f.name: f for group in get_load_option_schema().groups for f in group.fields}
    option = fields["draft_cpu_moe_split_experts"]
    assert option.type == "text" and option.default is None


def test_per_layer_split_specs_validated_and_passed(tmp_path, monkeypatch, load_mtp):
    params, load = load_mtp
    params.resolve_moe_cpu_split = lambda spec, idx: 0
    monkeypatch.delenv("TABBY_DRAFT_MODEL_DRAFT_CPU_MOE_SPLIT_EXPERTS", raising=False)
    path = tmp_path / "per_layer.yml"
    path.write_text(
        "model:\n  cpu_moe_split_experts: '0-16:98,17-23:142,24-29:115,30-34:78,35-39:98'\n"
        "draft_model:\n  draft_mode: mtp\n  draft_cpu_moe_split_experts: '0:56,1:80,2:96'\n"
    )
    config = TabbyConfig()
    config.load({"config": {"config": str(path)}})
    with pytest.raises(ReachedMTP):
        load(
            config.draft_model.model_dump(exclude_none=True),
            cpu_moe_split_experts=config.model.cpu_moe_split_experts,
        )
    assert params.moe_cpu_split == "0-16:98,17-23:142,24-29:115,30-34:78,35-39:98"
    assert params.draft_moe_cpu_split == "0:56,1:80,2:96"

    # List form and invalid specs
    req = ModelLoadRequest(
        model_name="m",
        cpu_moe_split_experts=[98, 98, 142],
        draft_model={"draft_mode": "mtp", "draft_cpu_moe_split_experts": [56, 80, 96]},
    )
    assert req.cpu_moe_split_experts == [98, 98, 142]
    assert req.draft_model.draft_cpu_moe_split_experts == [56, 80, 96]
    for bad in (True, -1, [], [56, -1], "10-5:98", "bad", "0:abc", "0:-1"):
        with pytest.raises(ValidationError):
            DraftModelLoadRequest(draft_cpu_moe_split_experts=bad)


def test_old_engine_rejects_per_layer_split_spec(load_mtp):
    _, load = load_mtp
    with pytest.raises(ValueError, match="per-layer cpu_moe_split_experts"):
        load({"draft_mode": "mtp"}, cpu_moe_split_experts="0-16:98,17-39:115")
    with pytest.raises(ValueError, match="per-layer draft_cpu_moe_split_experts"):
        load({"draft_mode": "mtp", "draft_cpu_moe_split_experts": "0:56,1:80,2:96"})


def test_phase_slots_reach_shared_mtp_config(load_mtp, monkeypatch):
    params, load = load_mtp
    logger = Mock()
    monkeypatch.setattr(backend, "xlogger", logger)
    with pytest.raises(ValueError, match="does not support cpu_moe_prefill_slots"):
        load({"draft_mode": "mtp"}, cpu_moe_prefill_slots=8)
    params.moe_cpu_prefill_slots = None
    params.moe_cpu_decode_slots = None
    with pytest.raises(ReachedMTP):
        load(
            {"draft_mode": "mtp", "draft_cpu_moe_split_experts": 96},
            cpu_moe_prefill_slots=8,
            cpu_moe_decode_slots=4,
        )
    assert (params.moe_cpu_prefill_slots, params.moe_cpu_decode_slots) == (8, 4)
    logger.info.assert_any_call(
        "Using CPU MoE slot overrides (cpu_moe_prefill_slots=8, cpu_moe_decode_slots=4)."
    )


def test_slot_override_warns_without_cpu_moe(load_mtp, monkeypatch):
    params, load = load_mtp
    params.moe_cpu_decode_slots = None
    logger = Mock()
    monkeypatch.setattr(backend, "xlogger", logger)
    with pytest.raises(ReachedMTP):
        load({"draft_mode": "mtp"}, cpu_moe_decode_slots=4)
    assert any("cpu_moe_decode_slots=4" in call.args[0] for call in logger.warning.call_args_list)


def test_cli_split_overrides_match_yaml(tmp_path, monkeypatch):
    from common.args import convert_args_to_dict, init_argparser

    monkeypatch.delenv("TABBY_MODEL_CPU_MOE_SPLIT_EXPERTS", raising=False)
    monkeypatch.delenv("TABBY_DRAFT_MODEL_DRAFT_CPU_MOE_SPLIT_EXPERTS", raising=False)
    cfg_path = tmp_path / "base.yml"
    cfg_path.write_text("model:\n  model_name: M\ndraft_model:\n  draft_mode: mtp\n")
    parser = init_argparser()

    def load_cli(argv):
        ns = parser.parse_args(["--config", str(cfg_path), *argv])
        cfg = TabbyConfig()
        cfg.load(convert_args_to_dict(ns, parser))
        return cfg

    c1 = load_cli(["--cpu-moe-split-experts", "115"])
    assert c1.model.cpu_moe_split_experts == 115

    c2 = load_cli(["--cpu-moe-split-experts", "0-16:98,17-23:142"])
    assert c2.model.cpu_moe_split_experts == "0-16:98,17-23:142"

    c3 = load_cli(["--draft-cpu-moe-split-experts", "96"])
    assert c3.draft_model.draft_cpu_moe_split_experts == 96

    c4 = load_cli(["--draft-cpu-moe-split-experts", "56", "80", "96"])
    assert c4.draft_model.draft_cpu_moe_split_experts == [56, 80, 96]

    c5 = load_cli(["--cpu-moe-split-experts", "0-16:98", "17-23:142"])
    assert c5.model.cpu_moe_split_experts == "0-16:98,17-23:142"


@pytest.mark.parametrize(
    "engine_draft",
    [
        {0: 56, 1: 80, 2: 96},
        SimpleNamespace(enabled=lambda: True),
    ],
)
def test_per_layer_env_override_from_engine_accepted(load_mtp, monkeypatch, engine_draft):
    """Deferring to EXL3_DRAFT_MOE_CPU_SPLIT (dict or MoeCpuSplitSpec) must not raise."""
    params, load = load_mtp
    params.draft_moe_cpu_split = engine_draft
    params.moe_cpu_decode_slots = None
    logger = Mock()
    monkeypatch.setattr(backend, "xlogger", logger)
    with pytest.raises(ReachedMTP):
        load({"draft_mode": "mtp"}, cpu_moe_decode_slots=4)
    assert params.draft_moe_cpu_split is engine_draft
    logger.info.assert_any_call("Using CPU MoE slot overrides (cpu_moe_decode_slots=4).")
    assert not logger.warning.call_args_list


def test_oversized_split_range_rejected():
    for bad in ("0-999999999:98", "0-5000:98", [0] * 5000):
        with pytest.raises(ValidationError):
            ModelLoadRequest(model_name="m", cpu_moe_split_experts=bad)
        with pytest.raises(ValidationError):
            DraftModelLoadRequest(draft_cpu_moe_split_experts=bad)
