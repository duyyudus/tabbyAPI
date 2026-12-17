"""
Warn when TabbyAPI loads a multi-GPU layer split on an older ExLlamaV3 build that
still marks shared-KV attention layers with caps["attn_device"] (pinning to GPU 0).
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pytest


def _model_with(*caps_list):
    return SimpleNamespace(modules=[[SimpleNamespace(caps=caps) for caps in caps_list]])


class LegacyPinnedAttentionWarningTests(unittest.TestCase):
    def setUp(self):
        pytest.importorskip("exllamav3")
        from backends.exllamav3.model import warn_if_legacy_pinned_attention

        self.warn = warn_if_legacy_pinned_attention

    def test_warns_on_multi_gpu_layer_split_with_legacy_caps(self):
        legacy = _model_with({}, {"attn_device": True})
        with patch("backends.exllamav3.model.xlogger.warning") as mock_warn:
            self.assertTrue(self.warn(legacy, use_tp=False, gpu_count=2))
            self.assertTrue(
                self.warn(legacy, use_tp=False, gpu_count=3, gpu_split=[0, 24, 24])
            )
            self.assertEqual(mock_warn.call_count, 2)
            self.assertIn("first active GPU", mock_warn.call_args.args[0])

    def test_silent_on_updated_backend_single_gpu_or_tp(self):
        legacy = _model_with({"attn_device": True})
        updated = _model_with({}, {"other": True})
        with patch("backends.exllamav3.model.xlogger.warning") as mock_warn:
            self.assertFalse(self.warn(updated, use_tp=False, gpu_count=5))
            self.assertFalse(self.warn(legacy, use_tp=True, gpu_count=5))
            self.assertFalse(self.warn(legacy, use_tp=False, gpu_count=1))
            self.assertFalse(
                self.warn(legacy, use_tp=False, gpu_count=3, gpu_split=[0, 24, 0])
            )
            self.assertFalse(
                self.warn(legacy, use_tp=False, gpu_count=3, autosplit_reserve=[-1, 0.1, -1])
            )
            mock_warn.assert_not_called()


if __name__ == "__main__":
    unittest.main()
