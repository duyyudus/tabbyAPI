"""Configuration and model-load coverage for phase-specific CPU MoE slots."""

import pytest
from pydantic import ValidationError

from common.args import convert_args_to_dict, init_argparser
from common.config_models import ModelConfig
from common.tabby_config import TabbyConfig
from endpoints.core.types.model import ModelLoadRequest
from endpoints.core.utils.model import get_load_option_schema


@pytest.mark.parametrize("name", ["cpu_moe_prefill_slots", "cpu_moe_decode_slots"])
def test_slot_options(name):
    for cls, kwargs in ((ModelConfig, {}), (ModelLoadRequest, {"model_name": "m"})):
        assert getattr(cls(**kwargs), name) is None
        for value in (1, 4, 8, None):
            assert getattr(cls(**kwargs, **{name: value}), name) == value
        for value, expected in ((" 4 ", 4), ("", None), ("   ", None)):
            assert getattr(cls(**kwargs, **{name: value}), name) == expected
        for value in (0, -1, 9, True, 1.5, 4.0, "4.0", "4e0", "0", "9"):
            with pytest.raises(ValidationError):
                cls(**kwargs, **{name: value})

    fields = {f.name: f for group in get_load_option_schema().groups for f in group.fields}
    field = fields[name]
    assert (field.type, field.default, field.min, field.max) == ("int", None, 1, 8)


def test_slot_config_precedence(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TABBY_MODEL_CPU_MOE_DECODE_SLOTS", "4")
    monkeypatch.delenv("TABBY_MODEL_CPU_MOE_PREFILL_SLOTS", raising=False)
    path = tmp_path / "slots.yml"
    path.write_text("model:\n  cpu_moe_prefill_slots: 8\n  cpu_moe_decode_slots: 3\n")
    parser = init_argparser()
    for overrides, expected in (
        ([], 4),
        (["--cpu-moe-decode-slots", "2"], 2),
        (["--cpu-moe-decode-slots", ""], None),
    ):
        config = TabbyConfig()
        args = parser.parse_args(["--config", str(path), *overrides])
        config.load(convert_args_to_dict(args, parser))
        assert config.model.cpu_moe_prefill_slots == 8
        assert config.model.cpu_moe_decode_slots == expected

    monkeypatch.setenv("TABBY_MODEL_CPU_MOE_PREFILL_SLOTS", "")
    config = TabbyConfig()
    config.load({"config": {"config": str(path)}})
    assert config.model.cpu_moe_prefill_slots is None
