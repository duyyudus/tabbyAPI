"""
attn_device: validated where it is set (config, load requests, saved load
settings), and checked against the model and the engine before a layer split
loads, so a wrong value fails with a clear message instead of deep in the load.
"""

import pathlib
import unittest
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from common.config_models import ModelConfig, normalize_attn_device
from endpoints.core.types.model import ModelLoadRequest


class ValidationTests(unittest.TestCase):
    def test_accepted_values(self):
        for value, expected in (
            (None, None),
            ("", None),
            (0, 0),
            (3, 3),
            ("2", 2),
            (" local ", "local"),
            ("LOCAL", "local"),
        ):
            with self.subTest(value=value):
                self.assertEqual(normalize_attn_device(value), expected)
                self.assertEqual(ModelConfig(attn_device=value).attn_device, expected)
                request = ModelLoadRequest(model_name="m", attn_device=value)
                self.assertEqual(request.attn_device, expected)

    def test_refused_values(self):
        # pydantic alone would make true GPU 1 and false GPU 0
        for value in (True, False, -1, "-1", "x", "gpu0", 1.5, "²", [0]):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    normalize_attn_device(value)
                with self.assertRaises(ValidationError):
                    ModelConfig(attn_device=value)
                with self.assertRaises(ValidationError):
                    ModelLoadRequest(model_name="m", attn_device=value)


class SavedSettingsTests(unittest.IsolatedAsyncioTestCase):
    async def test_invalid_value_is_not_saved(self):
        import tempfile

        from endpoints.core.utils.model import save_model_load_config

        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder)
            for value in ("x", True, -1):
                with self.subTest(value=value):
                    with self.assertRaisesRegex(ValueError, "attn_device"):
                        await save_model_load_config("m", path, {"attn_device": value})
            self.assertEqual(list(path.iterdir()), [])


def module(caps=None, **attrs):
    return SimpleNamespace(caps=caps or {}, **attrs)


def model_of(*modules):
    """A model whose single block iterates over the given modules, as exllamav3's do."""

    return SimpleNamespace(modules=[list(modules)])


class LayerSplitTests(unittest.TestCase):
    def setUp(self):
        pytest.importorskip("exllamav3")
        from backends.exllamav3.model import layer_split_attn_device

        self.check = layer_split_attn_device

    def test_no_effect_on_models_without_shared_pools(self):
        model = model_of(module(), module({"other": True}))
        self.assertIsNone(self.check(model, "local"))
        self.assertIsNone(self.check(model, 1))

    def test_local_needs_an_engine_with_local_attention(self):
        # Stock ExLlamaV3 1.6.7 marks the attention layers but can only pin them
        stock = model_of(module(), module({"attn_device": True}))
        with self.assertRaisesRegex(ValueError, "local attention"):
            self.check(stock, "local")
        # A GPU index works on it
        self.assertEqual(self.check(stock, 1), 1)

        fork = model_of(module({"attn_device": True}, split_local=False))
        self.assertEqual(self.check(fork, "local"), "local")


if __name__ == "__main__":
    unittest.main()
