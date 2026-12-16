"""
ngram_dir: points a model's n-gram / Engram embedding layers at external
safetensors files (single file, per-layer shards, or .shard_N row shards) via
config.yml, TABBY_MODEL_NGRAM_DIR, --ngram-dir, or /v1/model/load.
"""

import json
import pathlib
import struct
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from common.args import convert_args_to_dict, init_argparser
from common.config_models import ModelConfig, normalize_ngram_dir
from common.tabby_config import TabbyConfig
from endpoints.core.types.model import ModelLoadRequest
from endpoints.core.utils.model import get_load_option_schema


def write_safetensors(path: pathlib.Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    """Write a minimal valid safetensors file without needing safetensors.torch."""

    header = {}
    offset = 0
    chunks = []
    for name, (dtype, shape, payload) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(payload)],
        }
        offset += len(payload)
        chunks.append(payload)

    header_bytes = json.dumps(header).encode("utf-8")
    pad = (8 - len(header_bytes) % 8) % 8
    header_bytes += b" " * pad

    with open(path, "wb") as fp:
        fp.write(struct.pack("<Q", len(header_bytes)))
        fp.write(header_bytes)
        for chunk in chunks:
            fp.write(chunk)


class TestNgramDirConfigAndCli:
    @pytest.mark.parametrize("name", ["ngram_scale_ram", "ngram_prefetch_ahead"])
    def test_ngram_optimization_is_opt_in(self, tmp_path, monkeypatch, name):
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv(f"TABBY_MODEL_{name.upper()}", raising=False)
        monkeypatch.delenv("TABBY_MODEL_NGRAM_RAM", raising=False)
        assert getattr(ModelConfig(), name) is False
        config = tmp_path / "config.yml"
        config.write_text(f"model:\n  {name}: true\n", encoding="utf-8")
        parser = init_argparser()
        tc = TabbyConfig()
        tc.load(convert_args_to_dict(parser.parse_args(["--config", str(config)]), parser))
        assert getattr(tc.model, name) is True
        assert tc.model.ngram_ram is False
        assert getattr(ModelLoadRequest(model_name="m", **{name: True}), name) is True

    def test_normalization_and_validation(self):
        for value, expected in (
            (None, None),
            ("", None),
            ("   ", None),
            ("/mnt/nvme/engram", "/mnt/nvme/engram"),
            ("  ~/engram/shards  ", "~/engram/shards"),
        ):
            assert normalize_ngram_dir(value) == expected
            assert ModelConfig(ngram_dir=value).ngram_dir == expected
            assert ModelLoadRequest(model_name="m", ngram_dir=value).ngram_dir == expected

        for bad in (123, True, False, ["/tmp"]):
            with pytest.raises(ValueError):
                normalize_ngram_dir(bad)
            with pytest.raises(ValidationError):
                ModelConfig(ngram_dir=bad)
            with pytest.raises(ValidationError):
                ModelLoadRequest(model_name="m", ngram_dir=bad)

    def test_cli_env_and_file_precedence(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        for name in list(__import__("os").environ):
            if name.startswith("TABBY_"):
                monkeypatch.delenv(name)

        cfg_file = tmp_path / "config_ds.yml"
        cfg_file.write_text("model:\n  ngram_dir: /from/config\n", encoding="utf-8")

        parser = init_argparser()

        # Config file alone
        args = convert_args_to_dict(parser.parse_args(["--config", str(cfg_file)]), parser)
        tc = TabbyConfig()
        tc.load(args)
        assert tc.model.ngram_dir == "/from/config"

        # Environment variable overrides config file
        monkeypatch.setenv("TABBY_MODEL_NGRAM_DIR", "/from/env")
        tc = TabbyConfig()
        tc.load(args)
        assert tc.model.ngram_dir == "/from/env"

        # CLI --ngram-dir overrides both env var and config file
        args_cli = convert_args_to_dict(
            parser.parse_args(["--config", str(cfg_file), "--ngram-dir", "/from/cli"]),
            parser,
        )
        tc = TabbyConfig()
        tc.load(args_cli)
        assert tc.model.ngram_dir == "/from/cli"

        # Blank CLI value unsets config/env value
        args_clear = convert_args_to_dict(
            parser.parse_args(["--config", str(cfg_file), "--ngram-dir", ""]),
            parser,
        )
        tc = TabbyConfig()
        tc.load(args_clear)
        assert tc.model.ngram_dir is None

    def test_load_option_schema_includes_ngram_dir(self):
        schema = get_load_option_schema()
        fields = {field.name: field for group in schema.groups for field in group.fields}
        assert "ngram_dir" in fields
        assert fields["ngram_dir"].type == "string"
        assert fields["ngram_dir"].default is None
        assert fields["ngram_scale_ram"].default is False
        assert fields["ngram_prefetch_ahead"].default is False


class TestApplyNgramDir:
    @pytest.fixture(autouse=True)
    def _import_exllamav3(self):
        pytest.importorskip("exllamav3")
        from exllamav3.loader.safetensors import SafetensorsCollection
        from exllamav3.modules.ngram_embedding import NGramEmbedding

        from backends.exllamav3.model import apply_ngram_dir

        self.SafetensorsCollection = SafetensorsCollection
        self.NGramEmbedding = NGramEmbedding
        self.apply_ngram_dir = apply_ngram_dir

    def test_scale_ram_compatibility(self):
        from backends.exllamav3.model import apply_ngram_ram

        params = SimpleNamespace(ngram_stream_from_disk=True)
        apply_ngram_ram(params, full=False, scales=False, tensor_parallel=False)
        assert params.ngram_stream_from_disk is True
        with pytest.raises(ValueError, match="ExLlamaV3"):
            apply_ngram_ram(params, full=False, scales=True, tensor_parallel=False)
        with pytest.raises(ValueError, match="tensor parallelism"):
            apply_ngram_ram(params, full=False, scales=True, tensor_parallel=True)
        apply_ngram_ram(params, full=True, scales=True, tensor_parallel=False)
        assert params.ngram_stream_from_disk is False

    def test_lookahead_compatibility(self):
        from backends.exllamav3.model import apply_ngram_lookahead

        params = SimpleNamespace(ngram_stream_from_disk=True)
        apply_ngram_lookahead(params, enabled=False, tensor_parallel=False)
        with pytest.raises(ValueError, match="ExLlamaV3 lookahead support"):
            apply_ngram_lookahead(params, enabled=True, tensor_parallel=False)
        params.ngram_prefetch_ahead = False
        apply_ngram_lookahead(params, enabled=True, tensor_parallel=False)
        assert params.ngram_prefetch_ahead is True

    @pytest.mark.parametrize("mode", ["ram", "locked", "tp"])
    def test_lookahead_ignored_without_disk_pipeline(self, mode, monkeypatch):
        from unittest.mock import Mock

        from backends.exllamav3 import model

        params = SimpleNamespace(ngram_stream_from_disk=mode != "ram", ngram_lock=mode == "locked")
        warn = Mock()
        monkeypatch.setattr(model.xlogger, "warning", warn)
        model.apply_ngram_lookahead(params, enabled=True, tensor_parallel=mode == "tp")
        assert not hasattr(params, "ngram_prefetch_ahead")
        warn.assert_called_once()

    @pytest.mark.parametrize("scales", [False, True])
    def test_scale_storage_and_row_values(self, tmp_path, scales):
        from exllamav3.model.config import InferParams

        from backends.exllamav3.model import apply_ngram_ram

        params = InferParams()
        if not hasattr(params, "ngram_scale_ram"):
            pytest.skip("ExLlamaV3 build lacks separate scale table support")
        params.ngram_lock = False
        params.ngram_stream_from_disk = True
        apply_ngram_ram(params, full=False, scales=scales, tensor_parallel=False)
        assert params.ngram_stream_from_disk is True
        write_safetensors(
            tmp_path / "model.safetensors",
            {
                "layers.1.engram.embed.weight": ("F8_E4M3", [4, 8], b"\x38" * 32),
                "layers.1.engram.embed.scale": ("F8_E8M0", [4, 1], bytes(range(124, 128))),
            },
        )
        stc = self.SafetensorsCollection(str(tmp_path))
        _, layer, _ = self._make_dsv41_modules(SimpleNamespace(stc=stc, infer_params=params))
        layer.stream_from_disk = None
        try:
            layer.load("cpu")
            assert layer.table.on_disk is True
            assert layer.scale.on_disk is not scales
            if scales:
                assert layer.scale.stores[0].flatten().tolist() == list(range(124, 128))
        finally:
            layer.unload()
            stc.close()

    def _make_dsv41_modules(self, cfg):
        # Tiny 2-layer Engram model mirroring DeepSeek-V4.1's layers 1 & 14
        # (2-gram with 1 head, head_dim=8, 4 rows per table)
        m1 = self.NGramEmbedding(
            config=cfg,
            key="layers.1.engram.embed",
            ngram_size=2,
            heads_per_ngram=1,
            ple_embed_dim=8,
            eos_token_id=2,
            stream_from_disk=True,
            head_vocab_sizes=[4],
            layer_multipliers=[1, 3],
        )
        m14 = self.NGramEmbedding(
            config=cfg,
            key="layers.14.engram.embed",
            ngram_size=2,
            heads_per_ngram=1,
            ple_embed_dim=8,
            eos_token_id=2,
            stream_from_disk=True,
            head_vocab_sizes=[4],
            layer_multipliers=[1, 5],
        )
        model = SimpleNamespace(modules=[[m1], [m14]])
        return model, m1, m14

    def test_two_shard_official_layout_and_non_ngram_isolation(self, tmp_path):
        model_dir = tmp_path / "model"
        ngram_dir = tmp_path / "official_engram"
        model_dir.mkdir()
        ngram_dir.mkdir()

        # Base EXL3 model has its own quantized weights (and no ngram file)
        base_file = model_dir / "model-00001-of-00041.safetensors"
        write_safetensors(
            base_file,
            {
                "layers.0.attn.wq_a.trellis": ("I16", [2, 2], b"\x01\x00" * 4),
                "layers.1.engram.wkv.weight": ("F16", [2, 2], b"\x02\x00" * 4),
            },
        )

        # Official 2-shard Engram layout, plus an unrelated checkpoint shard in the
        # same folder to verify non-ngram tensors are ignored
        shard47 = ngram_dir / "model-00047-of-00048.safetensors"
        shard48 = ngram_dir / "model-00048-of-00048.safetensors"
        other_shard = ngram_dir / "model-00001-of-00048.safetensors"

        write_safetensors(
            shard47,
            {
                "layers.1.engram.embed.weight": ("F8_E4M3", [4, 8], b"\x38" * 32),
                "layers.1.engram.embed.scale": ("F8_E8M0", [4, 1], b"\x7f" * 4),
            },
        )
        write_safetensors(
            shard48,
            {
                "layers.14.engram.embed.weight": ("F8_E4M3", [4, 8], b"\x38" * 32),
                "layers.14.engram.embed.scale": ("F8_E8M0", [4, 1], b"\x7f" * 4),
            },
        )
        write_safetensors(
            other_shard,
            {
                "layers.0.attn.wq_a.weight": ("F8_E4M3", [2, 2], b"\x00" * 4),
                "layers.1.engram.wkv.weight": ("F8_E4M3", [2, 2], b"\x00" * 4),
            },
        )

        stc = self.SafetensorsCollection(str(model_dir))
        cfg = SimpleNamespace(stc=stc, infer_params=None)
        model, m1, m14 = self._make_dsv41_modules(cfg)

        count = self.apply_ngram_dir(cfg, model, str(ngram_dir))
        assert count == 4

        # Non-ngram tensors stay pointed at model_dir and extra checkpoint keys are not added
        assert stc.tensor_file_map["layers.1.engram.wkv.weight"] == str(base_file)
        assert "layers.0.attn.wq_a.weight" not in stc.tensor_file_map
        assert str(other_shard) not in stc.tensor_files

        # Engram modules actually open and stream from their respective shards
        m1.load("cpu")
        m14.load("cpu")
        try:
            assert m1.table.on_disk is True
            assert m1.table.stores[0].filename == str(shard47)
            assert m1.scale.stores[0].filename == str(shard47)
            assert m14.table.stores[0].filename == str(shard48)
            assert m14.scale.stores[0].filename == str(shard48)
        finally:
            m1.unload()
            m14.unload()
            stc.close()

    def test_single_file_path_and_replaces_stale_model_dir_table(self, tmp_path):
        model_dir = tmp_path / "model"
        ext_dir = tmp_path / "external"
        model_dir.mkdir()
        ext_dir.mkdir()

        # Model dir has a stale sharded table that would otherwise win RowTable.find
        stale_file = model_dir / "ngram_embedding.safetensors"
        write_safetensors(
            stale_file,
            {
                "layers.1.engram.embed.shard_0.weight": ("F8_E4M3", [4, 8], b"\x00" * 32),
                "layers.14.engram.embed.shard_0.weight": ("F8_E4M3", [4, 8], b"\x00" * 32),
            },
        )

        # Single external safetensors file with unsharded weight+scale
        ext_file = ext_dir / "custom_engram_table.safetensors"
        write_safetensors(
            ext_file,
            {
                "layers.1.engram.embed.weight": ("F8_E4M3", [4, 8], b"\x38" * 32),
                "layers.1.engram.embed.scale": ("F8_E8M0", [4, 1], b"\x7f" * 4),
                "layers.14.engram.embed.weight": ("F8_E4M3", [4, 8], b"\x38" * 32),
                "layers.14.engram.embed.scale": ("F8_E8M0", [4, 1], b"\x7f" * 4),
            },
        )

        stc = self.SafetensorsCollection(str(model_dir))
        # Prime cached trie before apply_ngram_dir to ensure invalidation works
        assert "layers.1.engram.embed.shard_0.weight" in stc.get_tensor_file_map_trie()

        cfg = SimpleNamespace(stc=stc, infer_params=None)
        model, m1, m14 = self._make_dsv41_modules(cfg)

        assert self.apply_ngram_dir(cfg, model, str(ext_file)) == 4
        assert "layers.1.engram.embed.shard_0.weight" not in stc.tensor_file_map
        assert "layers.1.engram.embed.weight" in stc.get_tensor_file_map_trie()

        m1.load("cpu")
        m14.load("cpu")
        try:
            assert m1.table.stores[0].filename == str(ext_file)
            assert m14.table.stores[0].filename == str(ext_file)
        finally:
            m1.unload()
            m14.unload()
            stc.close()

    def test_row_sharded_multi_file_table(self, tmp_path):
        model_dir = tmp_path / "model"
        ngram_dir = tmp_path / "row_shards"
        model_dir.mkdir()
        ngram_dir.mkdir()

        write_safetensors(
            model_dir / "base.safetensors",
            {"embed.weight": ("F16", [2, 2], b"\x00\x00" * 4)},
        )

        # Split each layer into 2 row shards across 4 files (2 rows each -> 4 rows total)
        for layer in (1, 14):
            for shard in (0, 1):
                write_safetensors(
                    ngram_dir / f"engram_l{layer}_s{shard}.safetensors",
                    {
                        f"layers.{layer}.engram.embed.shard_{shard}.weight": (
                            "F8_E4M3",
                            [2, 8],
                            b"\x38" * 16,
                        ),
                        f"layers.{layer}.engram.embed.shard_{shard}.scale": (
                            "F8_E8M0",
                            [2, 1],
                            b"\x7f" * 2,
                        ),
                    },
                )

        stc = self.SafetensorsCollection(str(model_dir))
        cfg = SimpleNamespace(stc=stc, infer_params=None)
        model, m1, m14 = self._make_dsv41_modules(cfg)

        assert self.apply_ngram_dir(cfg, model, str(ngram_dir)) == 8
        m1.load("cpu")
        m14.load("cpu")
        try:
            assert len(m1.table.stores) == 2
            assert m1.table.num_rows == 4
            assert len(m1.scale.stores) == 2
            assert len(m14.table.stores) == 2
            assert m14.table.num_rows == 4
        finally:
            m1.unload()
            m14.unload()
            stc.close()

    def test_aux_keys_preserved_from_model_dir_when_not_in_ngram_dir(self, tmp_path):
        model_dir = tmp_path / "model"
        ngram_dir = tmp_path / "ext"
        model_dir.mkdir()
        ngram_dir.mkdir()

        # Qwen-style NGramEmbedding (hash_params=None): aux keys live on parent prefix
        parent = "layers.1.ple.ple_embedding"
        key = f"{parent}.ngram_embedding"
        aux_file = model_dir / "model-00001.safetensors"
        write_safetensors(
            aux_file,
            {
                f"{parent}.ngram_heads_offsets": ("I64", [1], struct.pack("<q", 0)),
                f"{parent}.ngram_heads_vocab_sizes": ("I64", [1], struct.pack("<q", 4)),
                f"{parent}.layer_multipliers": ("I64", [2], struct.pack("<qq", 1, 3)),
            },
        )
        weight_file = ngram_dir / "table.safetensors"
        write_safetensors(
            weight_file,
            {f"{key}.weight": ("F16", [4, 8], b"\x00\x3c" * 32)},
        )

        stc = self.SafetensorsCollection(str(model_dir))
        cfg = SimpleNamespace(stc=stc, infer_params=None)
        mod = self.NGramEmbedding(
            config=cfg,
            key=key,
            ngram_size=2,
            heads_per_ngram=1,
            ple_embed_dim=8,
            eos_token_id=2,
            stream_from_disk=True,
        )
        model = SimpleNamespace(modules=[[mod]])

        assert self.apply_ngram_dir(cfg, model, str(ngram_dir)) == 1
        assert stc.tensor_file_map[f"{parent}.ngram_heads_offsets"] == str(aux_file)
        assert stc.tensor_file_map[f"{key}.weight"] == str(weight_file)
        mod.load("cpu")
        try:
            assert mod.table.stores[0].filename == str(weight_file)
        finally:
            mod.unload()
            stc.close()

    def test_errors_and_no_op_cases(self, tmp_path, monkeypatch):
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        orig_file = model_dir / "ngram_embedding.safetensors"
        write_safetensors(
            orig_file,
            {
                "layers.1.engram.embed.weight": ("F8_E4M3", [4, 8], b"\x38" * 32),
                "layers.14.engram.embed.weight": ("F8_E4M3", [4, 8], b"\x38" * 32),
            },
        )

        stc = self.SafetensorsCollection(str(model_dir))
        cfg = SimpleNamespace(stc=stc, infer_params=None)
        model, _, _ = self._make_dsv41_modules(cfg)

        # Unset / blank
        assert self.apply_ngram_dir(cfg, model, None) == 0
        assert self.apply_ngram_dir(cfg, model, "  ") == 0

        # Model without NGramEmbedding layers ignores ngram_dir without failing
        plain_model = SimpleNamespace(modules=[[SimpleNamespace(key="layers.0")]])
        assert self.apply_ngram_dir(cfg, plain_model, str(tmp_path / "nonexistent")) == 0

        # Missing path
        with pytest.raises(FileNotFoundError, match="does not exist"):
            self.apply_ngram_dir(cfg, model, str(tmp_path / "missing"))

        # Wrong file suffix
        bad_file = tmp_path / "not_st.bin"
        bad_file.write_bytes(b"abc")
        with pytest.raises(ValueError, match="safetensors"):
            self.apply_ngram_dir(cfg, model, str(bad_file))

        # Empty directory
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        with pytest.raises(ValueError, match="No \\*\\.safetensors"):
            self.apply_ngram_dir(cfg, model, str(empty_dir))

        # Incomplete shards (missing layer 14) fails without mutating existing stc
        partial_dir = tmp_path / "partial"
        partial_dir.mkdir()
        write_safetensors(
            partial_dir / "model-00047-of-00048.safetensors",
            {"layers.1.engram.embed.weight": ("F8_E4M3", [4, 8], b"\x38" * 32)},
        )
        with pytest.raises(ValueError, match="layers\\.14\\.engram\\.embed"):
            self.apply_ngram_dir(cfg, model, str(partial_dir))
        assert stc.tensor_file_map["layers.1.engram.embed.weight"] == str(orig_file)

        # Tilde expansion works
        home_dir = tmp_path / "home"
        home_engram = home_dir / "engram"
        home_engram.mkdir(parents=True)
        home_file = home_engram / "engram.safetensors"
        write_safetensors(
            home_file,
            {
                "layers.1.engram.embed.weight": ("F8_E4M3", [4, 8], b"\x38" * 32),
                "layers.14.engram.embed.weight": ("F8_E4M3", [4, 8], b"\x38" * 32),
            },
        )
        monkeypatch.setenv("HOME", str(home_dir))
        assert self.apply_ngram_dir(cfg, model, "~/engram") == 2
        assert stc.tensor_file_map["layers.1.engram.embed.weight"] == str(home_file)
        stc.close()
