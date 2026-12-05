"""
An empty JSON schema ({}) is a constraint like any other: any JSON value. It must
not be taken for "no schema", in the backend, under a forced tool_choice or when
the JSON answer's lead is stripped.
"""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from common.sampling import BaseSamplerRequest
from endpoints.OAI.types.chat_completion import ChatCompletionRequest
from endpoints.OAI.utils.chat_completion import release_text_constraints
from test_generation_phases import JSON_AFTER_REASONING, PhaseContainer, channel_text, run
from endpoints.OAI.utils.stream_parser import CONTENT


class RecordingGrammar:
    """Stands in for ExLlamaV3Grammar, recording the filters asked for."""

    instances = []

    def __init__(self):
        self.filters = []
        self.gate = None
        self.schemas = []
        RecordingGrammar.instances.append(self)

    def add_json_schema_filter(self, schema, *args, **kwargs):
        self.schemas.append(schema)
        self.filters.append("json")

    def add_regex_filter(self, *args, **kwargs):
        self.filters.append("regex")

    def add_grammar_filter(self, *args, **kwargs):
        self.filters.append("grammar")


class BackendTests(unittest.TestCase):
    def setUp(self):
        pytest.importorskip("exllamav3")

    def generate(self, params):
        from test_cancelled_job_finish import (
            FakeAsyncJob,
            FakeJobStatus,
            make_container,
            make_disconnect_handler,
            streaming,
        )
        import backends.exllamav3.model as model_module

        RecordingGrammar.instances = []
        jobs = []

        def make_job(*args, **kwargs):
            jobs.append(kwargs)
            return FakeAsyncJob([streaming("{}")])

        async def go():
            disconnect_handler = make_disconnect_handler()
            builder = SimpleNamespace(build=lambda greedy: "sampler", settings=[])
            with (
                patch.object(model_module, "AsyncJob", make_job),
                patch.object(model_module, "ExLlamaV3Grammar", RecordingGrammar),
                patch.object(model_module.ExllamaV3SamplerBuilder, "from_params") as from_params,
                patch.object(model_module.status_display, "add_job", lambda *a: FakeJobStatus()),
                patch.object(model_module.status_display, "remove_job", lambda *a: None),
                patch.object(model_module, "log_request_start", lambda *a: None),
                patch.object(model_module, "log_metrics", lambda *a: None),
                patch.object(model_module.MetricsManager, "record_finish", lambda *a: None),
            ):
                from_params.return_value = builder
                async for _ in make_container().generate_gen(
                    "req", "PROMPT", params, disconnect_handler, label="test"
                ):
                    pass
            await disconnect_handler.cleanup()

        asyncio.run(asyncio.wait_for(go(), 5))
        return RecordingGrammar.instances[0], jobs[0]

    def test_empty_schema_is_applied(self):
        grammar, job = self.generate(BaseSamplerRequest(json_schema={}))
        self.assertEqual(grammar.schemas, [{}])
        self.assertEqual(job["filters"], ["json"])

    def test_no_schema_applies_nothing(self):
        grammar, job = self.generate(BaseSamplerRequest())
        self.assertEqual(grammar.schemas, [])
        self.assertFalse(job.get("filters"))


class ForcedChoiceTests(unittest.TestCase):
    def test_forced_choice_releases_an_empty_schema(self):
        data = ChatCompletionRequest(
            messages=[{"role": "user", "content": "x"}],
            tools=[{"type": "function", "function": {"name": "read", "parameters": {}}}],
            tool_choice="required",
            json_schema={},
        )
        release_text_constraints(data)
        self.assertIsNone(data.json_schema)


class LeadTests(unittest.IsolatedAsyncioTestCase):
    async def test_json_lead_is_stripped_under_an_empty_schema(self):
        packets = await run(PhaseContainer(JSON_AFTER_REASONING), json_schema={})
        self.assertEqual(channel_text(packets, CONTENT), '{"a": 1}\n')


if __name__ == "__main__":
    unittest.main()
