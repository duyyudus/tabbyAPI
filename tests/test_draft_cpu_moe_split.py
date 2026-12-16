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
    assert option.type == "int" and option.default is None and option.min == 0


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
