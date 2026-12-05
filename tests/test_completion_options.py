"""
The /v1/completions options that used to be accepted and ignored:

- suffix fills in the middle between the prompt and the suffix, in the FIM format
  the model's vocabulary has; a model without FIM tokens fails the request.
- echo returns the prompt in front of the completion.
- best_of isn't implemented, so any value but null or n is refused.

They aren't chat completion options.
"""

import asyncio
import json
import pathlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import ValidationError

from common import model
from common.auth import check_api_key
from common.networking import add_request_id
from endpoints.OAI.router import router
from endpoints.OAI.types.chat_completion import ChatCompletionRequest
from endpoints.OAI.types.completion import CompletionRequest, CompletionResponse
from endpoints.OAI.utils import completion as oai_completion
from endpoints.OAI.utils.fim import FORMATS, detect_format, fill_in_middle_prompts
from test_chat_completion_finish import FakeDisconnectHandler, http_request, make_mc
from test_chat_tool_choice import server_overrides

QWEN_VOCAB = {
    "<|fim_prefix|>": 151659,
    "<|fim_middle|>": 151660,
    "<|fim_suffix|>": 151661,
    "<|fim_pad|>": 151662,
    "<|repo_name|>": 151663,
    "<|file_sep|>": 151664,
    "<|endoftext|>": 151643,
}
DEEPSEEK_VOCAB = {
    "<｜fim▁hole｜>": 128799,
    "<｜fim▁begin｜>": 128800,
    "<｜fim▁end｜>": 128801,
    "<｜end▁of▁sentence｜>": 1,
}
GLM_VOCAB = {
    "<|endoftext|>": 151329,
    "<|code_prefix|>": 151344,
    "<|code_middle|>": 151345,
    "<|code_suffix|>": 151346,
    "<|user|>": 151336,
    "<|observation|>": 151338,
}
STARCODER_VOCAB = {
    "<|endoftext|>": 0,
    "<fim_prefix>": 1,
    "<fim_middle>": 2,
    "<fim_suffix>": 3,
    "<fim_pad>": 4,
}
CODESTRAL_VOCAB = {"[SUFFIX]": 20, "[PREFIX]": 21}


def tokenizer_container(vocab):
    """A container whose tokenizer knows vocab's special tokens; other text is a token a char."""

    def encode_tokens(text, add_bos_token=None, encode_special_tokens=True):
        if encode_special_tokens and text in vocab:
            return [vocab[text]]
        return [1000 + ord(c) for c in text]

    return SimpleNamespace(encode_tokens=encode_tokens, model_dir=pathlib.Path("m"))


class RequestCheckTests(unittest.TestCase):
    def test_best_of_only_as_n(self):
        CompletionRequest(prompt="x")
        CompletionRequest(prompt="x", best_of=1)
        CompletionRequest(prompt="x", n=3, best_of=3)
        for fields in ({"best_of": 2}, {"n": 2, "best_of": 3}, {"n": 3, "best_of": 1}):
            with self.subTest(fields=fields), self.assertRaises(ValidationError) as caught:
                CompletionRequest(prompt="x", **fields)
            self.assertIn("best_of is not implemented", str(caught.exception))

    def test_echo_combinations_refused(self):
        for fields, reason in (
            ({"suffix": "after"}, "suffix"),
            ({"logprobs": 1}, "prompt's logprobs"),
            # Legacy completions: 0 asks for each token's logprob, with no alternatives
            ({"logprobs": 0}, "prompt's logprobs"),
            ({"top_logprobs": 2}, "prompt's logprobs"),
        ):
            with self.subTest(fields=fields), self.assertRaises(ValidationError) as caught:
                CompletionRequest(prompt="x", echo=True, **fields)
            self.assertIn(reason, str(caught.exception))
        CompletionRequest(prompt="x", echo=True)

    def test_echo_with_max_tokens_zero(self):
        # 0 asks for the prompt alone with echo, but means no limit here
        for field in ("max_tokens", "max_completion_tokens"):
            with self.subTest(field=field), self.assertRaises(ValidationError) as caught:
                CompletionRequest(prompt="x", echo=True, **{field: 0})
            self.assertIn("max_tokens 0", str(caught.exception))
        CompletionRequest(prompt="x", echo=True, max_tokens=5)
        CompletionRequest(prompt="x", max_tokens=0)

    def test_forced_presets_arent_the_request(self):
        # A forced override isn't something the request sent
        for preset in (
            {"logprobs": {"override": 0, "force": True}},
            {"max_tokens": {"override": 0, "force": True}},
        ):
            with self.subTest(preset=preset), server_overrides(preset):
                data = CompletionRequest(prompt="a", echo=True)
                self.assertTrue(data.echo)
                self.assertFalse(data.sent("logprobs") or data.sent("max_tokens"))
        with server_overrides({"logprobs": {"override": 0, "force": True}}):
            self.assertTrue(CompletionRequest(prompt="a", logprobs=0).sent("logprobs"))
            with self.assertRaises(ValidationError):
                CompletionRequest(prompt="a", echo=True, logprobs=0)

    def test_legacy_logprobs_keep_forced_presets(self):
        with server_overrides({"top_logprobs": {"override": 0, "force": True}}):
            data = CompletionRequest(prompt="x", logprobs=4)
        self.assertEqual((data.logprobs, data.top_logprobs), (1, 0))
        with server_overrides({"logprobs": {"override": 0, "force": True}}):
            data = CompletionRequest(prompt="x", logprobs=4)
        self.assertEqual(data.logprobs, 0)

    def test_legacy_logprobs(self):
        # logprobs N: each token's logprob and the N likeliest alternatives
        for sent, expected in ((0, (1, 0)), (1, (1, 1)), (5, (1, 5))):
            data = CompletionRequest(prompt="x", logprobs=sent)
            self.assertEqual((data.logprobs, data.top_logprobs), expected, sent)
        data = CompletionRequest(prompt="x")
        self.assertEqual((data.logprobs, data.top_logprobs), (0, 0))

    def test_empty_suffix_is_none(self):
        self.assertIsNone(CompletionRequest(prompt="x", suffix="").suffix)
        self.assertIsNone(CompletionRequest(prompt="x", suffix=None).suffix)
        self.assertEqual(CompletionRequest(prompt="x", suffix=" ").suffix, " ")

    def test_not_chat_options(self):
        for name in ("suffix", "echo", "best_of"):
            self.assertNotIn(name, ChatCompletionRequest.model_fields)
        self.assertIn("user", ChatCompletionRequest.model_fields)


class FimFormatTests(unittest.TestCase):
    def detect(self, vocab):
        return detect_format(tokenizer_container(vocab))

    def test_formats(self):
        for vocab, name, prompt, stops in (
            (
                QWEN_VOCAB,
                "fim_pipe",
                "<|fim_prefix|>def f(<|fim_suffix|>):\n<|fim_middle|>",
                [151659, 151661, 151660, 151643, 151662, 151664, 151663],
            ),
            (
                DEEPSEEK_VOCAB,
                "deepseek",
                "<｜fim▁begin｜>def f(<｜fim▁hole｜>):\n<｜fim▁end｜>",
                [128800, 128799, 128801, 1],
            ),
            (
                GLM_VOCAB,
                "glm",
                "<|code_suffix|>):\n<|code_prefix|>def f(<|code_middle|>",
                [151346, 151344, 151345, 151329, 151336, 151338],
            ),
            (
                STARCODER_VOCAB,
                "starcoder",
                "<fim_prefix>def f(<fim_suffix>):\n<fim_middle>",
                [1, 3, 2, 0, 4],
            ),
            (CODESTRAL_VOCAB, "codestral", "[SUFFIX]):\n[PREFIX]def f(", [20, 21]),
        ):
            with self.subTest(name=name):
                fmt, stop_ids = self.detect(vocab)
                self.assertEqual(fmt.name, name)
                self.assertEqual(fmt.prompt("def f(", "):\n"), prompt)
                self.assertEqual(stop_ids, stops)

    def test_texts_go_in_as_they_are(self):
        fmt = next(f for f in FORMATS if f.name == "fim_pipe")
        self.assertEqual(
            fmt.prompt("a {prefix} %s", "{suffix}"),
            "<|fim_prefix|>a {prefix} %s<|fim_suffix|>{suffix}<|fim_middle|>",
        )

    def test_no_or_partial_tokens(self):
        self.assertIsNone(self.detect({}))
        partial = {k: v for k, v in QWEN_VOCAB.items() if k != "<|fim_middle|>"}
        self.assertIsNone(self.detect(partial))


class FillInMiddleTests(unittest.TestCase):
    def test_prompts_and_stops(self):
        data = CompletionRequest(prompt=["a", "b"], suffix="z", stop=["\n\n"])
        prompts = fill_in_middle_prompts(
            tokenizer_container(DEEPSEEK_VOCAB), data.prompt, "z", data
        )
        self.assertEqual(
            prompts,
            [
                "<｜fim▁begin｜>a<｜fim▁hole｜>z<｜fim▁end｜>",
                "<｜fim▁begin｜>b<｜fim▁hole｜>z<｜fim▁end｜>",
            ],
        )
        # The client's stop strings stay
        self.assertEqual(data.stop, ["\n\n", 128800, 128799, 128801, 1])

    def test_model_without_fim_tokens(self):
        data = CompletionRequest(prompt="a", suffix="z")
        with self.assertRaises(HTTPException) as caught:
            fill_in_middle_prompts(tokenizer_container({}), "a", "z", data)
        self.assertEqual(caught.exception.status_code, 400)
        self.assertIn("fill-in-the-middle", caught.exception.detail)


class EndpointTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        app = FastAPI()
        app.include_router(router)

        async def no_auth():
            pass

        app.dependency_overrides[check_api_key] = no_auth

        @app.middleware("http")
        async def request_id(request, call_next):
            await add_request_id(request)
            return await call_next(request)

        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )

    async def asyncTearDown(self):
        await self.client.aclose()

    async def post(self, vocab, body):
        seen = []

        async def generate(prompt, data, *args):
            seen.append((prompt, data))
            return CompletionResponse(choices=[], model="m")

        with (
            patch.object(model, "container", tokenizer_container(vocab)),
            patch("endpoints.OAI.router.generate_completion", generate),
            patch.object(model, "check_context_length") as check_context_length,
        ):
            response = await self.client.post("/v1/completions", json=body)
        return response, seen, check_context_length

    async def test_suffix_generates_from_a_fim_prompt(self):
        response, seen, check = await self.post(
            QWEN_VOCAB, {"prompt": "def f(", "suffix": "):\n", "stop": "\n\n"}
        )
        self.assertEqual(response.status_code, 200, response.text)
        prompt, data = seen[0]
        expected = ["<|fim_prefix|>def f(<|fim_suffix|>):\n<|fim_middle|>"]
        self.assertEqual(prompt, expected)
        self.assertEqual(data.stop[0], "\n\n")
        self.assertIn(151643, data.stop)
        # The context length is checked on the prompt that is generated from
        self.assertEqual(check.call_args.args[0], expected)

    async def test_suffix_on_a_model_without_fim_tokens(self):
        response, seen, _ = await self.post({}, {"prompt": "def f(", "suffix": "):\n"})
        self.assertEqual(response.status_code, 400, response.text)
        self.assertIn("fill-in-the-middle", response.text)
        self.assertEqual(seen, [])

    async def test_no_suffix_leaves_the_prompt_alone(self):
        response, seen, _ = await self.post(QWEN_VOCAB, {"prompt": "def f(", "suffix": ""})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(seen[0][0], "def f(")

    async def test_best_of_is_refused(self):
        response, seen, _ = await self.post(QWEN_VOCAB, {"prompt": "x", "best_of": 4})
        self.assertEqual(response.status_code, 422, response.text)
        self.assertIn("best_of is not implemented", response.text)
        self.assertEqual(seen, [])


async def completion(mc, prompts, data):
    with patch.object(oai_completion, "model") as mocked:
        mocked.container = mc
        return await oai_completion.generate_completion(
            prompts, data, http_request(), pathlib.Path("m"), FakeDisconnectHandler()
        )


async def completion_chunks(mc, prompts, data):
    async def collect():
        return [
            item if item == "[DONE]" else json.loads(item)
            async for item in oai_completion.stream_generate_completion(
                prompts, data, http_request(), pathlib.Path("m"), FakeDisconnectHandler()
            )
        ]

    with patch.object(oai_completion, "model") as mocked:
        mocked.container = mc
        return await asyncio.wait_for(collect(), 3.0)


class EchoTests(unittest.IsolatedAsyncioTestCase):
    async def test_non_streaming(self):
        data = CompletionRequest(prompt="Once upon", echo=True)
        response = await completion(make_mc([" a time"]), "Once upon", data)
        self.assertEqual(response.choices[0].text, "Once upon a time")

    async def test_each_choice_echoes_its_prompt(self):
        data = CompletionRequest(prompt=["A", "B"], n=2, echo=True)
        response = await completion(make_mc(["!"]), ["A", "B"], data)
        texts = {choice.index: choice.text for choice in response.choices}
        self.assertEqual(texts, {0: "A!", 1: "A!", 2: "B!", 3: "B!"})

    async def test_streaming_sends_the_prompt_first(self):
        data = CompletionRequest(prompt="Once upon", echo=True, stream=True)
        chunks = await completion_chunks(make_mc([" a", " time"]), "Once upon", data)
        texts = [c["choices"][0]["text"] for c in chunks if c != "[DONE]"]
        self.assertEqual(texts[0], "Once upon")
        self.assertEqual("".join(texts), "Once upon a time")
        self.assertEqual(chunks[-1], "[DONE]")

    async def test_streaming_echo_follows_prefill_progress(self):
        data = CompletionRequest(prompt="Once upon", echo=True, stream=True)
        progress = {"_prefill_progress": {"total": 3, "cache": 0, "processed": 3, "time_ms": 1}}
        chunks = await completion_chunks(make_mc([progress, " a"]), "Once upon", data)
        payloads = [c for c in chunks if c != "[DONE]"]
        progress_at = next(i for i, c in enumerate(payloads) if "prompt_progress" in c)
        texts = [
            (i, c["choices"][0]["text"])
            for i, c in enumerate(payloads)
            if c["choices"] and c["choices"][0]["text"]
        ]
        self.assertEqual(texts[0][1], "Once upon")
        self.assertLess(progress_at, texts[0][0])
        self.assertEqual("".join(t for _, t in texts), "Once upon a")

    async def test_streaming_echo_not_sent_when_generation_fails_to_start(self):
        from common.errors import GrammarParseError

        mc = make_mc([])

        async def failing(*args, **kwargs):
            raise GrammarParseError("The JSON schema could not be compiled: boom")
            yield

        mc.stream_generate = failing
        data = CompletionRequest(prompt="Once upon", echo=True, stream=True)
        chunks = await completion_chunks(mc, "Once upon", data)
        self.assertNotIn("Once upon", json.dumps(chunks))
        self.assertIn("could not be compiled", json.dumps(chunks))

    async def test_streaming_echo_kept_when_aborted_before_any_token(self):
        # As the non-streaming response, which carries the prompt alone
        data = CompletionRequest(prompt="Once upon", echo=True, stream=True)
        chunks = await completion_chunks(make_mc([], finish=None), "Once upon", data)
        payloads = [c for c in chunks if c != "[DONE]" and c["choices"]]
        self.assertEqual(payloads[0]["choices"][0]["text"], "Once upon")
        self.assertEqual(payloads[-1]["choices"][0]["finish_reason"], "abort")

    async def test_whitespace_only_completion(self):
        # All a fill-in-the-middle insertion may be, as in a stream
        data = CompletionRequest(prompt="def f():", suffix="pass")
        response = await completion(make_mc(["\n    "]), "def f():", data)
        self.assertEqual(response.choices[0].text, "\n    ")
        data = CompletionRequest(prompt="a", echo=True)
        response = await completion(make_mc([" "]), "a", data)
        self.assertEqual(response.choices[0].text, "a ")

    async def test_without_echo(self):
        data = CompletionRequest(prompt="Once upon")
        response = await completion(make_mc([" a time"]), "Once upon", data)
        self.assertEqual(response.choices[0].text, " a time")


if __name__ == "__main__":
    unittest.main()
