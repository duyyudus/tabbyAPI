"""
A token the sampler was made to pick (forced by a reasoning budget, or allowed
only by a grammar) can have probability 0. Its logprob, -inf, has no JSON form:
FastAPI's JSONResponse refuses it (a 500 for non-streaming chat and text
completions) and json.dumps writes a bare -Infinity into a stream. The backend
reports such logprobs as -1000, for the sampled token as for its alternatives.
"""

import json
import unittest
from types import SimpleNamespace

import pytest

pytest.importorskip("exllamav3")

import torch  # noqa: E402

from backends.exllamav3.model import ExllamaV3Container  # noqa: E402


def make_container():
    container = ExllamaV3Container.__new__(ExllamaV3Container)
    vocab = ["a", "b", "c", "d"]
    container.tokenizer = SimpleNamespace(
        get_id_to_piece_list=lambda decode: vocab,
        tokenizer=SimpleNamespace(id_to_token=lambda token_id: vocab[token_id]),
    )
    return container


class FiniteLogprobTests(unittest.TestCase):
    def test_impossible_tokens_get_a_finite_logprob(self):
        result = {
            "token_ids": torch.tensor([[0, 1]]),
            # The second token was forced: probability 0
            "token_probs": torch.tensor([[0.5, 0.0]]),
            "top_k_tokens": torch.tensor([[[0, 2], [3, 1]]]),
            "top_k_probs": torch.tensor([[[0.5, 0.0], [1.0, 0.0]]]),
        }
        generation = {}
        make_container().handle_logprobs(result, generation)
        content = generation["logprobs_content"]

        self.assertAlmostEqual(content[0].logprob, -0.6931, places=3)
        self.assertEqual(content[1].logprob, -1000.0)
        self.assertEqual([leaf.logprob for leaf in content[1].top_logprobs], [0.0, -1000.0])
        self.assertEqual(content[0].top_logprobs[1].logprob, -1000.0)

        # Strict JSON, as JSONResponse renders it
        payload = [entry.model_dump() for entry in content]
        json.dumps(payload, allow_nan=False)

    def test_nan_is_finite_too(self):
        result = {"token_ids": torch.tensor([[2]]), "token_probs": torch.tensor([[float("nan")]])}
        generation = {}
        make_container().handle_logprobs(result, generation)
        self.assertEqual(generation["logprobs_content"][0].logprob, -1000.0)


if __name__ == "__main__":
    unittest.main()
