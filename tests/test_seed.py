"""
The seed request field: the backend job samples with it, each of n choices gets
seed + its index (n copies of one sample would be pointless), and -1 means a random
seed as in llama.cpp. Kobold clients send it as sampler_seed.
"""

import asyncio
import pathlib
import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from common.sampling import SEED_SPACE, BaseSamplerRequest
from endpoints.Kobold.types.generation import GenerateRequest
from endpoints.OAI.types.completion import CompletionRequest
from endpoints.OAI.utils import completion as oai_completion
from test_chat_completion_finish import (
    FakeDisconnectHandler,
    complete,
    http_request,
    make_mc,
    make_request,
)


class SeedFieldTests(unittest.TestCase):
    def test_seed_and_its_absence(self):
        self.assertEqual(BaseSamplerRequest(seed=42).job_seed(), 42)
        self.assertEqual(BaseSamplerRequest(seed=0).job_seed(), 0)
        self.assertIsNone(BaseSamplerRequest().job_seed())
        self.assertIsNone(BaseSamplerRequest(seed=None).job_seed())

    def test_minus_one_is_random(self):
        self.assertIsNone(BaseSamplerRequest(seed=-1).job_seed())
        # Other negative values are seeds like any other, taken modulo 2**64
        self.assertEqual(BaseSamplerRequest(seed=-2).job_seed(), SEED_SPACE - 2)

    def test_negative_seeds_have_their_own_streams(self):
        # random.Random, which the engine seeds, gives -2 and 2 the same stream
        self.assertEqual(random.Random(-2).random(), random.Random(2).random())
        for seed in (-2, -5):
            data = CompletionRequest(prompt="x", n=8, seed=seed)
            streams = {random.Random(data.for_choice(i).job_seed()).random() for i in range(8)}
            self.assertEqual(len(streams), 8)

    def test_kobold_sampler_seed(self):
        self.assertEqual(GenerateRequest(prompt="x", sampler_seed=7).job_seed(), 7)
        self.assertIsNone(GenerateRequest(prompt="x", sampler_seed=-1).job_seed())

    def test_each_choice_gets_its_own_seed(self):
        data = CompletionRequest(prompt="x", n=3, seed=10)
        self.assertEqual([data.for_choice(i).job_seed() for i in range(3)], [10, 11, 12])
        # The request itself is left alone
        self.assertEqual((data.seed, data.job_seed()), (10, 10))

    def test_a_choice_seed_of_minus_one_is_a_seed(self):
        # The second choice of seed -2 samples with -1, which isn't "random" there
        data = CompletionRequest(prompt="x", n=3, seed=-2)
        self.assertEqual(
            [data.for_choice(i).job_seed() for i in range(3)],
            [SEED_SPACE - 2, SEED_SPACE - 1, 0],
        )

    def test_no_seed_stays_random_for_every_choice(self):
        for seed in (None, -1):
            data = CompletionRequest(prompt="x", n=2, seed=seed)
            self.assertEqual([data.for_choice(i).job_seed() for i in range(2)], [None, None])


def record_seeds(mc):
    """Wrap a mocked container's stream_generate to record each request's seed."""

    seeds = {}
    generate = mc.stream_generate

    def stream_generate(request_id, prompt, params, *args, **kwargs):
        seeds[request_id] = params.job_seed()
        return generate(request_id, prompt, params, *args, **kwargs)

    mc.stream_generate = stream_generate
    return seeds


class ChoiceSeedTests(unittest.IsolatedAsyncioTestCase):
    async def test_chat_choices(self):
        mc = make_mc(["hi"])
        seeds = record_seeds(mc)
        await complete(mc, make_request(n=2, seed=5, tools=None))
        self.assertEqual(seeds, {"rid-0": 5, "rid-1": 6})

    async def test_chat_choice_seeds_reach_the_backend_past_minus_one(self):
        mc = make_mc(["hi"])
        seeds = record_seeds(mc)
        await complete(mc, make_request(n=3, seed=-2, tools=None))
        self.assertEqual(seeds, {"rid-0": SEED_SPACE - 2, "rid-1": SEED_SPACE - 1, "rid-2": 0})

    async def test_completion_choices_over_prompts(self):
        mc = make_mc(["hi"])
        seeds = record_seeds(mc)
        with patch.object(oai_completion, "model") as mocked:
            mocked.container = mc
            await oai_completion.generate_completion(
                ["a", "b"],
                CompletionRequest(prompt=["a", "b"], n=2, seed=100),
                http_request(),
                pathlib.Path("m"),
                FakeDisconnectHandler(),
            )
        self.assertEqual(seeds, {"rid-0": 100, "rid-1": 101, "rid-2": 102, "rid-3": 103})


class BackendJobSeedTests(unittest.TestCase):
    """The backend gives the seed to the engine job."""

    def setUp(self):
        pytest.importorskip("exllamav3")

    def job_kwargs(self, params):
        from test_cancelled_job_finish import (
            FakeAsyncJob,
            FakeJobStatus,
            make_container,
            make_disconnect_handler,
            streaming,
        )
        import backends.exllamav3.model as model_module

        seen = {}

        def make_job(*args, **kwargs):
            seen.update(kwargs)
            return FakeAsyncJob([streaming("Hi")])

        async def run():
            disconnect_handler = make_disconnect_handler()
            container = make_container()
            builder = SimpleNamespace(build=lambda greedy: "sampler", settings=[])
            with (
                patch.object(model_module, "AsyncJob", make_job),
                patch.object(model_module.ExllamaV3SamplerBuilder, "from_params") as from_params,
                patch.object(model_module.status_display, "add_job", lambda *a: FakeJobStatus()),
                patch.object(model_module.status_display, "remove_job", lambda *a: None),
                patch.object(model_module, "log_request_start", lambda *a: None),
                patch.object(model_module, "log_metrics", lambda *a: None),
                patch.object(model_module.MetricsManager, "record_finish", lambda *a: None),
            ):
                from_params.return_value = builder
                async for _ in container.generate_gen(
                    "req", "PROMPT", params, disconnect_handler, label="test"
                ):
                    pass
            await disconnect_handler.cleanup()

        asyncio.run(asyncio.wait_for(run(), 5))
        return seen

    def test_seed_reaches_the_job(self):
        self.assertEqual(self.job_kwargs(BaseSamplerRequest(seed=1234))["seed"], 1234)

    def test_random_seed_is_none(self):
        self.assertIsNone(self.job_kwargs(BaseSamplerRequest())["seed"])
        self.assertIsNone(self.job_kwargs(BaseSamplerRequest(seed=-1))["seed"])


if __name__ == "__main__":
    unittest.main()
