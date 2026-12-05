"""
Config sources and their order: the config file (the --config file, else
config.yml), then TABBY_* environment variables, then command line values,
each laid over the ones before.

A --config file replaces config.yml instead of being laid over it: a key it
leaves blank or out takes its default, not config.yml's value (tune_gpu_split.py
removes keys from its trial configs on purpose). Command line values override
the file instead of being ignored.
"""

from unittest.mock import patch

import pytest

from common import tabby_config
from common.tabby_config import TabbyConfig


def write_config(tmp_path, text, name="config_test.yml"):
    path = tmp_path / name
    path.write_text(text)
    return str(path)


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    """A working folder with a config.yml, and no TABBY_* variables set."""

    monkeypatch.chdir(tmp_path)
    for name in list(__import__("os").environ):
        if name.startswith("TABBY_"):
            monkeypatch.delenv(name)
    write_config(
        tmp_path,
        "network:\n  host: 10.0.0.1\n  port: 7000\nmodel:\n  cpu_moe_offload_layers: 12\n"
        "  model_name: from-config-yml\n",
        name="config.yml",
    )
    return tmp_path


def test_cli_values_override_the_config_file(workdir):
    path = write_config(
        workdir,
        "network:\n  host: 0.0.0.0\n  port: 8001\nmodel:\n  model_name: from-file\n"
        "  max_seq_len: 4096\n",
    )
    cfg = TabbyConfig()._merged_sources(
        {
            "config": {"config": path},
            "network": {"port": "9000"},
            "model": {"model_name": "from-cli", "gpu_split": ["20", "24"]},
        }
    )
    assert cfg["network"] == {"host": "0.0.0.0", "port": "9000"}
    assert cfg["model"] == {
        "model_name": "from-cli",
        "max_seq_len": 4096,
        "gpu_split": ["20", "24"],
    }


def test_a_config_file_replaces_config_yml(workdir):
    # Blank and left-out keys take their defaults, not config.yml's values
    path = write_config(workdir, "network:\n  port: 8001\nmodel:\n  cpu_moe_offload_layers:\n")
    cfg = TabbyConfig()._merged_sources({"config": {"config": path}, "network": {}})
    assert cfg["network"] == {"port": 8001}
    assert "model" not in cfg or "cpu_moe_offload_layers" not in cfg["model"]
    assert "model_name" not in cfg.get("model", {})


def test_config_yml_without_a_config_file(workdir):
    cfg = TabbyConfig()._merged_sources({"config": {}, "network": {"port": "9000"}})
    assert cfg["network"] == {"host": "10.0.0.1", "port": "9000"}
    assert cfg["model"]["cpu_moe_offload_layers"] == 12


def test_no_config_yml_for_actions(workdir):
    cfg = TabbyConfig()._merged_sources({"actions": {"export_openapi": True}})
    assert not any(cfg.values())


def test_environment_overrides_the_file_and_the_command_line_overrides_both(workdir, monkeypatch):
    path = write_config(workdir, "network:\n  host: 0.0.0.0\n  port: 8001\n")
    monkeypatch.setenv("TABBY_NETWORK_PORT", "8500")
    monkeypatch.setenv("TABBY_NETWORK_HOST", "127.0.0.1")
    cfg = TabbyConfig()._merged_sources(
        {"config": {"config": path}, "network": {"host": "192.168.1.2"}}
    )
    assert cfg["network"]["port"] == "8500"
    assert cfg["network"]["host"] == "192.168.1.2"


def test_an_empty_config_file_is_an_empty_config(workdir):
    path = write_config(workdir, "")
    with patch.object(tabby_config.logger, "error") as error:
        cfg = TabbyConfig()._merged_sources({"config": {"config": path}})
    # The command line's own config section names the file; nothing else is set
    assert not any(value for key, value in cfg.items() if key != "config")
    error.assert_not_called()


def test_a_config_file_given_with_config_must_load(workdir):
    # It used to be skipped with a message, starting a server on the defaults
    # (port 5000, no model) instead of the one asked for
    with pytest.raises(SystemExit, match="cannot be found"):
        TabbyConfig()._merged_sources({"config": {"config": str(workdir / "missing.yml")}})
    for text in ("network: [unclosed\n", "- a\n- list\n"):
        path = write_config(workdir, text, name="broken.yml")
        with pytest.raises(SystemExit, match="couldn't load"):
            TabbyConfig()._merged_sources({"config": {"config": path}})


def test_a_broken_config_yml_still_falls_back_to_the_defaults(workdir):
    (workdir / "config.yml").write_text("network: [unclosed\n")
    cfg = TabbyConfig()._merged_sources({"config": {}, "network": {"port": "9000"}})
    assert cfg["network"] == {"port": "9000"}
