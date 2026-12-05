"""Anthropic Messages contract tests; no model weights or GPU required."""

import base64
import json
import unittest
import zlib
from unittest.mock import patch

import httpx
from fastapi import FastAPI
from pydantic import ValidationError

from common import model
from common.auth import check_api_key
from common.errors import ContextLengthHTTPException
from common.networking import add_request_id
from endpoints.Anthropic import router as messages_router
from endpoints.Anthropic.router import router
from endpoints.Anthropic.types.messages import CountTokensRequest, MessagesRequest
from endpoints.Anthropic.utils import messages_input
from endpoints.Anthropic.utils.messages import MessagesAccumulator, collect_message
from endpoints.Anthropic.utils.messages_input import MessagesRequestError, adapt_request
from endpoints.Anthropic.utils.signature import (
    PREFIX,
    reasoning_signature,
    signature_reasoning,
)
from endpoints.OAI.utils.responses_input import InvalidModelOutput
from endpoints.OAI.utils.stream_parser import CONTENT, REASONING, TOOL
from common.templating import PromptTemplate
from test_chat_tool_choice import (
    QWEN_TEMPLATE,
    STRICT_TEMPLATE,
    TEMPLATE,
    server_overrides,
    template_container,
)
from test_responses import FakeContainer, finish, packet, tool_text

READ = {
    "name": "Read",
    "description": "Read a file",
    "input_schema": {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
    },
}


WRITE = {
    "name": "Write",
    "input_schema": {
        "type": "object",
        "properties": {"file_path": {"type": "string"}, "content": {"type": "string"}},
        "required": ["file_path", "content"],
    },
}
BASH = {
    "name": "Bash",
    "input_schema": {
        "type": "object",
        "properties": {"command": {"type": "string"}, "timeout": {"type": "number"}},
        "required": ["command"],
    },
}
TODO = {
    "name": "TodoWrite",
    "input_schema": {
        "type": "object",
        "properties": {"todos": {"type": "array", "items": {"type": "object"}}},
        "required": ["todos"],
    },
}
PNG = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}


def glm_tool_text(name, arguments):
    """A glm4_5 call as models write it: string values bare, other values as JSON."""

    pairs = "".join(
        f"<arg_key>{key}</arg_key>"
        f"<arg_value>{item if isinstance(item, str) else json.dumps(item)}</arg_value>"
        for key, item in arguments.items()
    )
    return f"<tool_call>{name}{pairs}</tool_call>"


def request(**fields):
    return MessagesRequest(
        **{
            "model": "test-model",
            "max_tokens": 256,
            "messages": [{"role": "user", "content": "hi"}],
        }
        | fields
    )


class TokenContainer(FakeContainer):
    def encode_tokens(self, text, **kwargs):
        return list(range(len(text.split())))


def make_app():
    app = FastAPI()
    app.include_router(router)

    async def no_auth():
        pass

    app.dependency_overrides[check_api_key] = no_auth

    @app.middleware("http")
    async def request_id(request, call_next):
        await add_request_id(request)
        return await call_next(request)

    return app


def sse_events(text):
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]


class InputTests(unittest.TestCase):
    def test_system_blocks_drop_attribution_header(self):
        data = request(
            system=[
                {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1; cch=abc;"},
                {
                    "type": "text",
                    "text": "You are helpful.",
                    "cache_control": {"type": "ephemeral"},
                },
                {"type": "text", "text": "Be brief."},
            ]
        )
        chat, _ = adapt_request(data)
        self.assertEqual(chat.messages[0].role, "system")
        self.assertEqual(chat.messages[0].content, "You are helpful.\n\nBe brief.")

    def test_tool_round_trip_and_reasoning_replay(self):
        data = request(
            tools=[READ],
            messages=[
                {"role": "user", "content": "read x"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "I should read.", "signature": "sig"},
                        {"type": "text", "text": "Reading."},
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "Read",
                            "input": {"path": "x"},
                        },
                        {
                            "type": "tool_use",
                            "id": "toolu_2",
                            "name": "Read",
                            "input": {"path": "y"},
                        },
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_2", "content": "Y"},
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "content": [{"type": "text", "text": "X"}],
                            "is_error": False,
                        },
                        {"type": "text", "text": "<system-reminder>ok</system-reminder>"},
                    ],
                },
            ],
        )
        chat, tools = adapt_request(data)
        roles = [m.role for m in chat.messages]
        self.assertEqual(roles, ["user", "assistant", "tool", "tool", "user"])
        assistant = chat.messages[1]
        self.assertEqual(assistant.reasoning_content, "I should read.")
        self.assertEqual(assistant.content, "Reading.")
        self.assertEqual([c.id for c in assistant.tool_calls], ["toolu_1", "toolu_2"])
        self.assertEqual(json.loads(assistant.tool_calls[0].function.arguments), {"path": "x"})
        self.assertEqual(chat.messages[3].content, "X")
        self.assertEqual(chat.tools[0].function.parameters, READ["input_schema"])
        self.assertTrue(tools.parallel)

    def test_separate_thinking_blocks_stay_separate(self):
        data = request(
            thinking={"type": "adaptive"},
            messages=[
                {"role": "user", "content": "q"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "First idea.", "signature": "s"},
                        {"type": "text", "text": "a"},
                        {"type": "thinking", "thinking": "", "signature": "s"},
                        {"type": "thinking", "thinking": "Second idea.", "signature": "s"},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "Third idea.", "signature": "s"},
                        {"type": "text", "text": "b"},
                    ],
                },
                {"role": "user", "content": "go"},
            ],
        )
        chat, _ = adapt_request(data)
        self.assertEqual(
            chat.messages[1].reasoning_content, "First idea.\n\nSecond idea.\n\nThird idea."
        )
        self.assertEqual(chat.messages[1].content, "a\n\nb")

    def test_tool_pairing_is_enforced(self):
        use = {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {}}],
        }
        for messages in (
            [{"role": "user", "content": "x"}, use, {"role": "user", "content": "no result"}],
            [
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "toolu_9", "content": "x"}],
                }
            ],
            [{"role": "user", "content": "x"}, use],
        ):
            with self.subTest(messages=messages), self.assertRaises(MessagesRequestError):
                adapt_request(request(tools=[READ], messages=messages))

    def test_consecutive_turns_merge_and_mid_conversation_system(self):
        data = request(
            messages=[
                {"role": "user", "content": "a"},
                {"role": "system", "content": "note"},
                {"role": "user", "content": [{"type": "text", "text": "b"}]},
            ]
        )
        chat, _ = adapt_request(data)
        self.assertEqual([m.role for m in chat.messages], ["user"])
        self.assertEqual(chat.messages[0].content, "a\n\nnote\n\nb")

    def test_leading_system_message_joins_system_prompt(self):
        data = request(
            system="s",
            messages=[{"role": "system", "content": "t"}, {"role": "user", "content": "u"}],
        )
        chat, _ = adapt_request(data)
        self.assertEqual(chat.messages[0].content, "s\n\nt")

    def test_prefill_continues_final_assistant_message(self):
        data = request(
            messages=[
                {"role": "user", "content": "x"},
                {"role": "assistant", "content": "The answer is"},
            ]
        )
        chat, _ = adapt_request(data)
        self.assertTrue(chat.continue_final_message)
        self.assertFalse(chat.add_generation_prompt)
        with self.assertRaises(MessagesRequestError):
            adapt_request(
                request(
                    messages=[
                        {"role": "user", "content": "x"},
                        {"role": "assistant", "content": "trailing "},
                    ]
                )
            )

    def test_thinking_mapping(self):
        chat, _ = adapt_request(request())
        self.assertFalse(chat.enable_thinking)
        chat, _ = adapt_request(
            request(thinking={"type": "adaptive"}, output_config={"effort": "max"})
        )
        self.assertTrue(chat.enable_thinking)
        self.assertEqual(chat.reasoning_effort, "high")
        chat, _ = adapt_request(
            request(max_tokens=4096, thinking={"type": "enabled", "budget_tokens": 2048})
        )
        self.assertEqual(chat.reasoning_budget_tokens, 2048)
        with self.assertRaises(ValidationError):
            request(max_tokens=2048, thinking={"type": "enabled", "budget_tokens": 2048})
        with self.assertRaises(MessagesRequestError):
            adapt_request(
                request(tools=[READ], tool_choice={"type": "any"}, thinking={"type": "adaptive"})
            )
        # How models that cannot disable thinking are asked to turn it off
        chat, _ = adapt_request(request(thinking={"type": "between_tools"}))
        self.assertFalse(chat.enable_thinking)
        chat, _ = adapt_request(request(thinking={"type": "adaptive", "display": "updates"}))
        self.assertTrue(chat.enable_thinking)

    def test_sampling_and_stop_sequences(self):
        chat, _ = adapt_request(
            request(temperature=0.5, top_p=0.9, top_k=20, stop_sequences=["END"])
        )
        self.assertEqual((chat.temperature, chat.top_p, chat.top_k), (0.5, 0.9, 20))
        self.assertEqual(chat.stop, ["END"])
        self.assertEqual(chat.max_tokens, 256)

    def test_tool_choice(self):
        both = [READ, {**READ, "name": "Write"}]
        chat, tools = adapt_request(
            request(
                tools=both,
                tool_choice={"type": "tool", "name": "Write", "disable_parallel_tool_use": True},
            )
        )
        self.assertEqual([t.function.name for t in chat.tools], ["Read", "Write"])
        self.assertEqual(tools.allowed, {"Write"})
        self.assertEqual(tools.instruction, "Call the Write tool in this response.")
        # apply_chat_template places the instruction; the request stays as sent
        self.assertEqual(chat.messages[-1].content, "hi")
        self.assertFalse(tools.parallel)
        chat, tools = adapt_request(request(tools=[READ], tool_choice={"type": "none"}))
        self.assertEqual([t.function.name for t in chat.tools], ["Read"])
        self.assertIn("Do not call any tools", tools.instruction)
        self.assertEqual(chat.tool_choice, "none")
        _, tools = adapt_request(request(tools=[READ], tool_choice={"type": "any"}))
        self.assertEqual(tools.instruction, "Call one of the available tools in this response.")
        chat, _ = adapt_request(request())
        self.assertEqual(chat.tool_choice, "none")
        chat, _ = adapt_request(request(tools=[READ]))
        self.assertEqual(chat.tool_choice, "auto")
        with self.assertRaises(MessagesRequestError):
            adapt_request(request(tools=[READ], tool_choice={"type": "tool", "name": "Nope"}))

    def test_open_lists_are_accepted(self):
        """Claude Code sends fields and tools that have no local meaning."""
        data = request(
            metadata={"user_id": "u"},
            context_management={"edits": []},
            tools=[
                {
                    **READ,
                    "cache_control": {"type": "ephemeral"},
                    "defer_loading": False,
                    "eager_input_streaming": True,
                },
                {"type": "web_search_20250305", "name": "web_search", "max_uses": 8},
            ],
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "hi",
                            "cache_control": {"type": "ephemeral", "ttl": "1h"},
                        },
                        {"type": "tool_reference", "tool_name": "Read"},
                    ],
                }
            ],
        )
        chat, _ = adapt_request(data)
        self.assertEqual([t.function.name for t in chat.tools], ["Read"])
        self.assertEqual(chat.messages[-1].content, "hi")

    def test_rejections(self):
        for fields in (
            {"max_tokens": 0},
            {"messages": []},
            {"messages": [{"role": "tool", "content": "x"}]},
            {"tools": [{"name": "bad name", "input_schema": {"type": "object"}}]},
            {"temperature": 1.5},
            {"thinking": {"type": "enabled", "budget_tokens": 100}},
        ):
            with self.subTest(fields=fields), self.assertRaises(ValidationError):
                request(**fields)
        for fields in (
            {"messages": [{"role": "user", "content": [{"type": "mystery"}]}]},
            {"tools": [{"name": "t", "input_schema": {"type": "string"}}]},
            {"tools": [READ, READ]},
            {
                "tools": [READ],
                "output_config": {"format": {"type": "json_schema", "schema": {"type": "object"}}},
            },
        ):
            with self.subTest(fields=fields), self.assertRaises(MessagesRequestError):
                adapt_request(request(**fields))

    def test_images_and_documents(self):
        chat, _ = adapt_request(
            request(
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": "AA==",
                                },
                            },
                            {
                                "type": "document",
                                "title": "Doc",
                                "source": {"type": "text", "data": "body"},
                            },
                            {"type": "image", "source": {"type": "url", "url": "https://x/y.png"}},
                        ],
                    }
                ]
            ),
            vision=True,
        )
        parts = chat.messages[0].content
        self.assertEqual(parts[0].image_url.url, "data:image/png;base64,AA==")
        self.assertEqual(parts[2].text, "Doc\n\nbody")
        self.assertEqual(parts[4].image_url.url, "https://x/y.png")

    def test_unreadable_content_becomes_placeholders(self):
        """An image or PDF stays in the client's history, so rejecting it would fail
        every later turn of the conversation."""

        pdf = {
            "type": "document",
            "title": "Spec",
            "source": {"type": "base64", "media_type": "application/pdf", "data": "AA=="},
        }
        messages = [
            {"role": "user", "content": [PNG, {"type": "text", "text": "what is this?"}]},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {"path": "a"}}
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": [PNG]},
                    pdf,
                ],
            },
        ]
        image_note = "[Image omitted: this model cannot view images]"
        with patch.object(messages_input.xlogger, "warning") as warning:
            chat, _ = adapt_request(request(tools=[READ], messages=messages))
            self.assertEqual(chat.messages[0].content, image_note + "\n\nwhat is this?")
            self.assertEqual(chat.messages[2].content, image_note)
            self.assertEqual(
                chat.messages[3].content,
                '[Document "Spec" omitted: only plain text documents can be read]',
            )
            # Replayed on later turns, the same blocks are no longer worth a warning
            later = messages + [
                {"role": "assistant", "content": "It is a diagram."},
                {"role": "user", "content": "thanks"},
            ]
            chat, _ = adapt_request(request(tools=[READ], messages=later))
            self.assertEqual(chat.messages[-1].content, "thanks")
        self.assertEqual(warning.call_count, 1)

        file_image = {"type": "image", "source": {"type": "file", "file_id": "file_1"}}
        chat, _ = adapt_request(
            request(messages=[{"role": "user", "content": [file_image]}]), vision=True
        )
        self.assertEqual(
            chat.messages[0].content, "[Image omitted: file sources are not supported]"
        )

    def test_count_tokens_request_has_no_generation_fields(self):
        data = CountTokensRequest(model="m", messages=[{"role": "user", "content": "hi"}])
        chat, _ = adapt_request(data)
        self.assertEqual(chat.messages[0].content, "hi")


TOOL_TURN = [
    {"role": "user", "content": "read x"},
    {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "I should read it.", "signature": "sig"},
            {"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {"path": "x"}},
        ],
    },
    {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "X"}],
    },
]


async def messages_prompt(body, template=TEMPLATE, **container_fields):
    """The prompt the Messages endpoints render for a request body, from count_tokens."""

    mc = template_container()
    mc.prompt_template = PromptTemplate("test", template)
    mc.tool_format = "qwen3_coder"
    for name, value in container_fields.items():
        setattr(mc, name, value)
    prompts = []

    def count(prompt, embeddings):
        prompts.append(prompt)
        return 0

    with (
        patch.object(model, "container", mc),
        patch.object(messages_router, "count_prompt_tokens", count),
    ):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=make_app()), base_url="http://test"
        ) as client:
            response = await client.post(
                "/v1/messages/count_tokens",
                json={"model": "test-model", "messages": [{"role": "user", "content": "hi"}]}
                | body,
            )
    assert response.status_code == 200, response.text
    return prompts[0]


class TurnInstructionTests(unittest.IsolatedAsyncioTestCase):
    """
    tool_choice's instruction is placed by the chat code: after the final user
    message, or as a user message of its own after tool results, unless the
    template would then render the history differently or refuses that turn.
    """

    async def test_no_tools_in_a_prompt_nothing_parses_calls_in(self):
        # A model with no tool parser: with no tool allowed, the tools and the
        # instruction about them stay out of the prompt
        body = {"tools": [READ, WRITE], "tool_choice": {"type": "none"}}
        prompt = await messages_prompt(body, tool_format=None)
        self.assertNotIn("<tools>", prompt)
        self.assertNotIn("Do not call any tools", prompt)
        prompt = await messages_prompt(body)
        self.assertIn("<tools>Read;Write;</tools>", prompt)

    async def test_it_follows_the_final_user_message(self):
        body = {"tools": [READ, WRITE], "tool_choice": {"type": "tool", "name": "Write"}}
        prompt = await messages_prompt(body)
        self.assertIn("<|user|>hi\n\nCall the Write tool in this response.<|end|>", prompt)

    async def test_it_keeps_the_prompt_prefix(self):
        """A forced or disabled choice changes only the end of the prompt, so the
        cached prefix of the conversation (tools, system prompt, history) is reused."""

        body = {"system": "sys", "tools": [READ, WRITE], "messages": TOOL_TURN}
        base = await messages_prompt(body)
        history = base.removesuffix("<|assistant|>")
        for choice, instruction in (
            ({"type": "none"}, "Do not call any tools in this response; reply with text only."),
            ({"type": "any"}, "Call one of the available tools in this response."),
            ({"type": "tool", "name": "Write"}, "Call the Write tool in this response."),
        ):
            with self.subTest(choice=choice):
                prompt = await messages_prompt(body | {"tool_choice": choice})
                # After tool results the instruction is a short user turn of its own
                self.assertEqual(prompt, f"{history}<|user|>{instruction}<|end|><|assistant|>")

    async def test_a_continued_reply_stays_last(self):
        prefill = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "The"}]
        body = {"tools": [READ], "messages": prefill, "tool_choice": {"type": "none"}}
        prompt = await messages_prompt(body)
        self.assertIn("<|user|>q\n\nDo not call any tools", prompt)
        self.assertTrue(prompt.endswith("<|assistant|>The"))

    async def test_reasoning_stays_when_the_template_would_drop_it(self):
        # Qwen's template, set to drop the reasoning of turns before the latest
        # user message: one added after the tool result would drop the
        # reasoning of the turn that made the call, so a system message carries it
        body = {"tools": [READ], "messages": TOOL_TURN, "tool_choice": {"type": "any"}}
        prompt = await messages_prompt(
            body, QWEN_TEMPLATE, template_vars_default={"preserve_thinking": False}
        )
        self.assertIn("I should read it.", prompt)
        self.assertIn(
            "<|im_start|>system\nCall one of the available tools in this response.", prompt
        )
        self.assertEqual(prompt.count("<|im_start|>user"), 2)  # the query, and the tool result

    async def test_switching_the_named_tool_keeps_the_cached_history(self):
        # Also for a result ending in a newline, which Qwen's template trims
        for result in ("X", "X\n"):
            messages = TOOL_TURN[:2] + [
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_1", "content": result}
                    ],
                }
            ]
            prompts = []
            for name in ("Read", "Write"):
                body = {
                    "tools": [READ, WRITE],
                    "messages": messages,
                    "tool_choice": {"type": "tool", "name": name},
                }
                prompts.append(
                    await messages_prompt(
                        body, QWEN_TEMPLATE, template_vars_default={"preserve_thinking": False}
                    )
                )
            with self.subTest(result=result):
                self.assertIn(
                    "<|im_start|>system\nCall the Read tool in this response.", prompts[0]
                )
                end = prompts[0].index("</tool_response>")
                self.assertTrue(prompts[1].startswith(prompts[0][:end]))

    async def test_a_template_refusing_the_turn_gets_a_system_message(self):
        body = {"tools": [READ], "messages": TOOL_TURN, "tool_choice": {"type": "any"}}
        prompt = await messages_prompt(body, STRICT_TEMPLATE)
        self.assertIn("<|user|>read x<|end|>", prompt)
        self.assertTrue(
            prompt.endswith(
                "<|tool|>X<|end|><|system|>Call one of the available tools in this response."
                "<|end|><|assistant|>"
            )
        )


class AccumulatorTests(unittest.TestCase):
    def setUp(self):
        self.data = request(tools=[READ], thinking={"type": "adaptive"})
        _, self.tools = adapt_request(self.data)

    def run_packets(self, accumulator, packets, generation):
        events = accumulator.start()
        for item in packets:
            events += accumulator.consume(item)
        return events + accumulator.finish(generation)

    def test_thinking_text_and_tool_stream(self):
        accumulator = MessagesAccumulator(self.data, self.tools, "test-model", 10)
        events = self.run_packets(
            accumulator,
            [
                packet([(REASONING, "hmm")]),
                packet([(CONTENT, "\n\n"), (CONTENT, "Let me read.")]),
                packet([(TOOL, tool_text("Read", {"path": "x"}))]),
                packet([(CONTENT, "\n")]),
            ],
            finish(),
        )
        kinds = [e["type"] for e in events]
        self.assertEqual(
            kinds,
            [
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            ],
        )
        self.assertEqual(events[3]["delta"]["type"], "signature_delta")
        self.assertEqual(events[6]["delta"]["text"], "\n\nLet me read.")
        self.assertEqual(events[8]["content_block"]["type"], "tool_use")
        self.assertTrue(events[8]["content_block"]["id"].startswith("toolu_"))
        self.assertEqual(json.loads(events[9]["delta"]["partial_json"]), {"path": "x"})
        self.assertEqual(
            [e.get("index") for e in events[1:11] if "index" in e], [0, 0, 0, 0, 1, 1, 1, 2, 2, 2]
        )
        self.assertEqual(events[-2]["delta"], {"stop_reason": "tool_use", "stop_sequence": None})
        self.assertEqual(
            events[-2]["usage"],
            {
                "input_tokens": 7,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 3,
                "output_tokens": 5,
            },
        )
        self.assertEqual(events[0]["message"]["usage"]["input_tokens"], 10)

    def test_thinking_hidden_unless_requested(self):
        for thinking in (None, {"type": "disabled"}, {"type": "between_tools"}):
            with self.subTest(thinking=thinking):
                data = request(thinking=thinking)
                _, tools = adapt_request(data)
                events = self.run_packets(
                    MessagesAccumulator(data, tools, "m", 1),
                    [packet([(REASONING, "secret"), (CONTENT, "hi")])],
                    finish(),
                )
                self.assertEqual(
                    [
                        e["content_block"]["type"]
                        for e in events
                        if e["type"] == "content_block_start"
                    ],
                    ["text"],
                )

    def test_omitted_thinking_display(self):
        for display in ("omitted", "updates"):
            with self.subTest(display=display):
                data = request(thinking={"type": "adaptive", "display": display})
                events = self.run_packets(
                    MessagesAccumulator(data, self.tools, "m", 1),
                    [packet([(REASONING, "secret")])],
                    finish(),
                )
                deltas = [e["delta"]["type"] for e in events if "delta" in e and "index" in e]
                self.assertEqual(deltas, ["signature_delta"])

    def test_omitted_reasoning_survives_replay(self):
        """Claude Code asks for display "omitted" and sends blocks back unchanged: the
        signature carries the reasoning, so the next turn still has it."""

        data = request(thinking={"type": "adaptive", "display": "omitted"})
        events = self.run_packets(
            MessagesAccumulator(data, self.tools, "m", 1),
            [packet([(REASONING, "First, ")]), packet([(REASONING, "read the file.")])],
            finish(),
        )
        signature = next(
            e["delta"]["signature"]
            for e in events
            if e.get("delta", {}).get("type") == "signature_delta"
        )
        self.assertTrue(signature.startswith(PREFIX))
        replay = request(
            thinking={"type": "adaptive", "display": "omitted"},
            messages=[
                {"role": "user", "content": "q"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "", "signature": signature},
                        {"type": "text", "text": "Done."},
                    ],
                },
                {"role": "user", "content": "next"},
            ],
        )
        chat, _ = adapt_request(replay)
        self.assertEqual(chat.messages[1].reasoning_content, "First, read the file.")
        # Shown reasoning keeps a plain signature: the text itself is replayed
        events = self.run_packets(
            MessagesAccumulator(self.data, self.tools, "m", 1),
            [packet([(REASONING, "shown")])],
            finish(),
        )
        signatures = [
            e["delta"]["signature"]
            for e in events
            if e.get("delta", {}).get("type") == "signature_delta"
        ]
        self.assertFalse(signatures[0].startswith(PREFIX))

    def test_signature_decoding_is_bounded(self):
        self.assertEqual(signature_reasoning(reasoning_signature("ok")), "ok")
        self.assertEqual(signature_reasoning("sig-from-elsewhere"), "")
        self.assertEqual(signature_reasoning(PREFIX + "not base64!"), "")
        # A replayed signature is client input: a decompression bomb inflates to nothing
        bomb = PREFIX + base64.urlsafe_b64encode(zlib.compress(b"0" * (64 << 20))).decode()
        self.assertEqual(signature_reasoning(bomb), "")

    def test_cut_or_padded_signatures_carry_nothing(self):
        text = "a longer piece of reasoning, " * 20
        packed = base64.urlsafe_b64decode(reasoning_signature(text)[len(PREFIX) :])
        for name, data in (
            # Cut inside the checksum, then inside the deflate stream
            ("checksum", packed[:-2]),
            ("stream", packed[: len(packed) // 2]),
            ("trailing bytes", packed + b"junk"),
        ):
            with self.subTest(name):
                signature = PREFIX + base64.urlsafe_b64encode(data).decode()
                self.assertEqual(signature_reasoning(signature), "")

    def test_stop_reasons(self):
        cases = [
            (finish(finish_reason="length", eos_reason="max_new_tokens"), "max_tokens", None),
            (finish(eos_reason="stop_string", stop_str="END"), "stop_sequence", "END"),
            (finish(eos_reason="stop_string", stop_str="<|im_end|>"), "end_turn", None),
            (finish(eos_reason="stop_token"), "end_turn", None),
        ]
        data = request(stop_sequences=["END"])
        for generation, reason, sequence in cases:
            with self.subTest(reason=reason):
                events = self.run_packets(
                    MessagesAccumulator(data, self.tools, "m", 1),
                    [packet([(CONTENT, "x")])],
                    generation,
                )
                self.assertEqual(
                    events[-2]["delta"], {"stop_reason": reason, "stop_sequence": sequence}
                )

    def test_limit_never_releases_tool(self):
        events = self.run_packets(
            MessagesAccumulator(self.data, self.tools, "m", 1),
            [packet([(TOOL, "<tool_call><function=Read><parameter=path>")])],
            finish(finish_reason="length"),
        )
        self.assertFalse(any(e["type"] == "content_block_start" for e in events))
        self.assertEqual(events[-2]["delta"]["stop_reason"], "max_tokens")

    def test_cancel_fails_and_never_releases_tool(self):
        # A cancelled job (status page, unload) may stop inside a call, which the
        # parser can close as if complete. No stop reason says the turn was
        # interrupted, so it fails; a stream has sent the text so far
        accumulator = MessagesAccumulator(self.data, self.tools, "m", 1)
        events = accumulator.start()
        events += accumulator.consume(
            packet([(CONTENT, "Reading."), (TOOL, tool_text("Read", {"path": "a"}))])
        )
        with self.assertRaisesRegex(InvalidModelOutput, "cancelled"):
            accumulator.finish(finish(finish_reason="abort", eos_reason="cancelled"))
        self.assertFalse(any(e.get("content_block", {}).get("type") == "tool_use" for e in events))
        texts = [
            e["delta"]["text"] for e in events if e.get("delta", {}).get("type") == "text_delta"
        ]
        self.assertEqual("".join(texts), "Reading.")

    def test_malformed_tool_call_fails(self):
        accumulator = MessagesAccumulator(self.data, self.tools, "m", 1)
        accumulator.consume(packet([(TOOL, "<tool_call><function=Read></tool_call>")]))
        with self.assertRaises(InvalidModelOutput):
            accumulator.finish(finish())

    def test_disabled_parallel_tool_use_keeps_first_call(self):
        data = request(
            tools=[READ], tool_choice={"type": "auto", "disable_parallel_tool_use": True}
        )
        _, tools = adapt_request(data)
        events = self.run_packets(
            MessagesAccumulator(data, tools, "m", 1),
            [
                packet(
                    [(TOOL, tool_text("Read", {"path": "a"}) + tool_text("Read", {"path": "b"}))]
                ),
            ],
            finish(),
        )
        starts = [e for e in events if e["type"] == "content_block_start"]
        self.assertEqual(len(starts), 1)

    def reply(self, choice, events, generation=None, tools=(READ, WRITE)):
        data = request(tools=list(tools), tool_choice=choice)
        _, toolset = adapt_request(data)
        return self.run_packets(
            MessagesAccumulator(data, toolset, "m", 1), [packet(events)], generation or finish()
        )

    def tool_uses(self, events):
        names = [
            e["content_block"]["name"]
            for e in events
            if e.get("content_block", {}).get("type") == "tool_use"
        ]
        inputs = [
            json.loads(e["delta"]["partial_json"])
            for e in events
            if e.get("delta", {}).get("type") == "input_json_delta"
        ]
        return list(zip(names, inputs))

    def test_forced_choice_without_a_call_fails(self):
        # The instruction makes the call likely, not certain: a reply without it
        # fails rather than coming back as if the choice were followed
        for choice in ({"type": "any"}, {"type": "tool", "name": "Write"}):
            with self.subTest(choice=choice):
                with self.assertRaisesRegex(InvalidModelOutput, "but the model called none"):
                    self.reply(choice, [(CONTENT, "I'd rather not.")])
        # A reply cut off by the token limit keeps its max_tokens
        events = self.reply({"type": "any"}, [(CONTENT, "I'd")], finish(finish_reason="length"))
        self.assertEqual(events[-2]["delta"]["stop_reason"], "max_tokens")

    def test_call_to_another_tool_than_named_fails(self):
        with self.assertRaisesRegex(InvalidModelOutput, "named Write, but the model called Read"):
            self.reply(
                {"type": "tool", "name": "Write"}, [(TOOL, tool_text("Read", {"path": "a"}))]
            )

    def test_any_accepts_only_the_request_tools(self):
        grep = tool_text("Grep", {"pattern": "a"})
        events = self.reply({"type": "any"}, [(TOOL, grep + tool_text("Read", {"path": "a"}))])
        self.assertEqual(self.tool_uses(events), [("Read", {"path": "a"})])
        self.assertEqual(events[-2]["delta"]["stop_reason"], "tool_use")
        with self.assertRaisesRegex(
            InvalidModelOutput, "any of Read, Write, but the model called Grep"
        ):
            self.reply({"type": "any"}, [(TOOL, grep)])
        # With auto, the client answers a call to a tool it lacks with an error result
        events = self.reply({"type": "auto"}, [(TOOL, grep)])
        self.assertEqual(self.tool_uses(events), [("Grep", {"pattern": "a"})])

    def test_named_choice_returns_only_its_calls(self):
        # As on the first-party API, a forced choice asks for at least one call;
        # calls to other tools are dropped, and the named tool may be called again
        first = {"file_path": "a", "content": "1"}
        second = {"file_path": "b", "content": "2"}
        text = (
            tool_text("Read", {"path": "a"})
            + tool_text("Write", first)
            + tool_text("Write", second)
        )
        with patch.object(messages_input.xlogger, "warning") as warning:
            events = self.reply(
                {"type": "tool", "name": "Write"}, [(CONTENT, "Writing."), (TOOL, text)]
            )
        self.assertEqual(self.tool_uses(events), [("Write", first), ("Write", second)])
        self.assertIn("the calls to Read", warning.call_args.args[0])
        texts = [
            e["delta"]["text"] for e in events if e.get("delta", {}).get("type") == "text_delta"
        ]
        self.assertEqual(texts, ["Writing."])
        # disable_parallel_tool_use makes it exactly one
        choice = {"type": "tool", "name": "Write", "disable_parallel_tool_use": True}
        events = self.reply(choice, [(TOOL, text)])
        self.assertEqual(self.tool_uses(events), [("Write", first)])

    def test_calls_left_out_are_not_validated(self):
        # A call that is never run can't fail the reply
        write = {"file_path": "a", "content": "1"}
        events = self.reply(
            {"type": "tool", "name": "Write"},
            [(TOOL, tool_text("Read", {"file": "x"}) + tool_text("Write", write))],
            tools=({**READ, "strict": True}, WRITE),
        )
        self.assertEqual(self.tool_uses(events), [("Write", write)])

    def hermes_reply(self, choice, text, tools=(READ, WRITE), tool_format="hermes"):
        data = request(tools=list(tools), tool_choice=choice)
        _, toolset = adapt_request(data)
        accumulator = MessagesAccumulator(data, toolset, "m", 1)
        accumulator.start()
        accumulator.consume(
            {"events": [(TOOL, text)], "generation": {}, "tool_format": tool_format}
        )
        return accumulator.finish(finish())

    def test_malformed_call_left_out_in_one_wrapper(self):
        # Kimi writes every call in one section; its parser names both
        write = {"file_path": "a", "content": "1"}
        text = (
            "<|tool_calls_section_begin|>"
            "<|tool_call_begin|>functions.Read:0<|tool_call_argument_begin|>[]<|tool_call_end|>"
            "<|tool_call_begin|>functions.Write:1<|tool_call_argument_begin|>"
            + json.dumps(write)
            + "<|tool_call_end|><|tool_calls_section_end|>"
        )
        events = self.hermes_reply({"type": "tool", "name": "Write"}, text, tool_format="kimi")
        self.assertEqual(self.tool_uses(events), [("Write", write)])

    def test_malformed_call_left_out_doesnt_fail_the_reply(self):
        # Hermes arguments must be an object; the call to Read is never run
        write = {"file_path": "a", "content": "1"}
        bad_read = '<tool_call>{"name": "Read", "arguments": []}</tool_call>'
        good_write = f"<tool_call>{json.dumps({'name': 'Write', 'arguments': write})}</tool_call>"
        named = {"type": "tool", "name": "Write"}
        events = self.hermes_reply(named, bad_read + good_write)
        self.assertEqual(self.tool_uses(events), [("Write", write)])
        # Nor does one after the first with parallel tool use disabled
        single = {"type": "auto", "disable_parallel_tool_use": True}
        events = self.hermes_reply(single, good_write + bad_read)
        self.assertEqual(self.tool_uses(events), [("Write", write)])

    def test_unclosed_call_after_the_one_returned_doesnt_fail_the_reply(self):
        write = {"file_path": "a", "content": "1"}
        good = tool_text("Write", write)
        unclosed = "\n<tool_call>\n<function=Read>\n<parameter=path>\na"
        single = {"type": "auto", "disable_parallel_tool_use": True}
        data = request(tools=[READ, WRITE], tool_choice=single)
        _, toolset = adapt_request(data)
        events = self.run_packets(
            MessagesAccumulator(data, toolset, "m", 1),
            [packet([(TOOL, good + unclosed)])],
            finish(),
        )
        self.assertEqual(self.tool_uses(events), [("Write", write)])
        # With parallel calls the unclosed one would go out, so the reply fails
        with self.assertRaisesRegex(InvalidModelOutput, "invalid tool call"):
            self.reply({"type": "auto"}, [(TOOL, good + unclosed)])

    def test_malformed_call_that_would_go_out_fails(self):
        write = {"file_path": "a", "content": "1"}
        bad_read = '<tool_call>{"name": "Read", "arguments": []}</tool_call>'
        good_write = f"<tool_call>{json.dumps({'name': 'Write', 'arguments': write})}</tool_call>"
        nameless = '<tool_call>{"arguments": {}}</tool_call>'
        for choice, text in (
            ({"type": "any"}, bad_read + good_write),  # Read is allowed too
            ({"type": "auto"}, bad_read + good_write),
            ({"type": "auto", "disable_parallel_tool_use": True}, bad_read + good_write),
            ({"type": "tool", "name": "Write"}, nameless + good_write),  # it might be Write
        ):
            with self.subTest(choice=choice, text=text):
                with self.assertRaisesRegex(InvalidModelOutput, "invalid tool call"):
                    self.hermes_reply(choice, text)
        # A malformed call to another tool alone doesn't follow the choice either
        with self.assertRaisesRegex(InvalidModelOutput, "named Write, but the model called Read"):
            self.hermes_reply({"type": "tool", "name": "Write"}, bad_read)

    def test_bare_argument_values_keep_declared_types(self):
        """Formats that write values as bare text are parsed with the declared types:
        a JSON file's content or the command "true" must stay strings."""

        calls = [
            ("Write", {"file_path": "a.json", "content": '{"a": 1}'}),
            ("Write", {"file_path": "n.txt", "content": "42"}),
            ("Bash", {"command": "true", "timeout": 5}),
            ("TodoWrite", {"todos": [{"content": "x"}]}),
        ]
        data = request(tools=[WRITE, BASH, TODO])
        _, tools = adapt_request(data)
        for tool_format, write in (("qwen3_coder", tool_text), ("glm4_5", glm_tool_text)):
            with self.subTest(tool_format=tool_format):
                text = "".join(write(n, args) for n, args in calls)
                accumulator = MessagesAccumulator(data, tools, "m", 1)
                accumulator.consume(
                    {"events": [(TOOL, text)], "generation": {}, "tool_format": tool_format}
                )
                inputs = [
                    json.loads(e["delta"]["partial_json"])
                    for e in accumulator.finish(finish())
                    if e.get("delta", {}).get("type") == "input_json_delta"
                ]
                self.assertEqual(inputs, [args for _, args in calls])

    def test_strict_tool_schema_enforced(self):
        data = request(tools=[{**READ, "strict": True}])
        _, tools = adapt_request(data)
        accumulator = MessagesAccumulator(data, tools, "m", 1)
        accumulator.consume(packet([(TOOL, tool_text("Read", {"file": "x"}))]))
        with self.assertRaises(InvalidModelOutput):
            accumulator.finish(finish())


class EndpointTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.container = TokenContainer()
        self.patches = [
            patch.object(model, "container", self.container),
            patch.object(model, "check_context_length"),
        ]
        for item in self.patches:
            item.start()
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=make_app()), base_url="http://test"
        )

    async def asyncTearDown(self):
        await self.client.aclose()
        for item in self.patches:
            item.stop()

    def body(self, **fields):
        return {
            "model": "test-model",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "hi"}],
        } | fields

    async def test_json_and_sse_agree(self):
        self.container.chunks = [{"text": "<think>hmm</think>hello"}, finish()]
        body = self.body(thinking={"type": "adaptive"})
        response = await self.client.post("/v1/messages?beta=true", json=body)
        self.assertEqual(response.status_code, 200, response.text)
        message = response.json()
        self.assertEqual(message["type"], "message")
        self.assertTrue(message["id"].startswith("msg_"))
        self.assertEqual(message["model"], "test-model")
        self.assertEqual([b["type"] for b in message["content"]], ["thinking", "text"])
        self.assertEqual(message["content"][1]["text"], "hello")
        self.assertEqual(message["stop_reason"], "end_turn")

        streamed = await self.client.post("/v1/messages", json=body | {"stream": True})
        self.assertIn("event: message_start", streamed.text)
        self.assertIn("event: message_stop", streamed.text)
        self.assertTrue(streamed.headers["content-type"].startswith("text/event-stream"))

        async def replay():
            for event in sse_events(streamed.text):
                yield event

        folded = await collect_message(replay())
        self.assertEqual(folded["content"][1], message["content"][1])
        self.assertEqual(folded["content"][0]["thinking"], "hmm")
        self.assertEqual(folded["usage"], message["usage"])

    async def test_cancel_streams_the_text_held_behind_a_call(self):
        # Output after a call waits for the finish; a cancel releases its text
        # (never the call) before the error
        self.container.chunks = [
            {"text": "Before" + tool_text("Read", {"path": "a"})},
            {"text": "After"},
            finish(finish_reason="abort", eos_reason="cancelled"),
        ]
        body = self.body(tools=[READ], stream=True)
        streamed = await self.client.post("/v1/messages", json=body)
        events = sse_events(streamed.text)
        texts = [
            e["delta"]["text"] for e in events if e.get("delta", {}).get("type") == "text_delta"
        ]
        self.assertEqual("".join(texts), "BeforeAfter")
        self.assertFalse(
            [e for e in events if e.get("content_block", {}).get("type") == "tool_use"]
        )
        self.assertEqual(events[-1]["type"], "error")
        self.assertIn("cancelled", events[-1]["error"]["message"])

    async def test_tool_use_response(self):
        self.container.chunks = [{"text": tool_text("Read", {"path": "x"})}, finish()]
        response = await self.client.post("/v1/messages", json=self.body(tools=[READ]))
        message = response.json()
        self.assertEqual(message["stop_reason"], "tool_use")
        self.assertEqual(message["content"][0]["input"], {"path": "x"})
        self.assertEqual(message["content"][0]["name"], "Read")

    async def test_error_shapes(self):
        response = await self.client.post("/v1/messages", json={"model": "m", "messages": []})
        self.assertEqual(response.status_code, 400)
        body = response.json()
        self.assertEqual(body["type"], "error")
        self.assertEqual(body["error"]["type"], "invalid_request_error")

        response = await self.client.post(
            "/v1/messages",
            json=self.body(messages=[{"role": "user", "content": [{"type": "text"}]}]),
        )
        self.assertEqual(
            response.json()["error"]["message"], "messages.0.content.0.text: Field required"
        )

        response = await self.client.post("/v1/messages", content=b"{not json")
        self.assertEqual(response.status_code, 400)

        with patch.object(
            model,
            "check_context_length",
            side_effect=ContextLengthHTTPException("Prompt length 9 exceeds 8", 9, 8),
        ):
            response = await self.client.post("/v1/messages", json=self.body())
        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.json()["error"]["message"], "prompt is too long: 9 tokens > 8 maximum"
        )
        with patch.object(
            model,
            "check_context_length",
            side_effect=ContextLengthHTTPException("Prompt length 9 exceeds 8"),
        ):
            response = await self.client.post("/v1/messages", json=self.body())
        self.assertEqual(
            response.json()["error"]["message"], "prompt is too long: Prompt length 9 exceeds 8"
        )

    async def test_tool_call_without_available_tools_stays_text(self):
        call = tool_text("Read", {"path": "x"})
        for fields in ({}, {"tools": [READ], "tool_choice": {"type": "none"}}):
            with self.subTest(fields=fields):
                self.container.chunks = [{"text": "Sure. " + call}, finish()]
                response = await self.client.post("/v1/messages", json=self.body(**fields))
                message = response.json()
                self.assertEqual(message["stop_reason"], "end_turn")
                self.assertEqual(message["content"], [{"type": "text", "text": "Sure. " + call}])

    async def test_unfollowed_tool_choice_fails(self):
        prompts = []
        generate = self.container.stream_generate

        def capture(request_id, prompt, *args, **kwargs):
            prompts.append(prompt)
            return generate(request_id, prompt, *args, **kwargs)

        self.container.stream_generate = capture
        body = self.body(tools=[READ], tool_choice={"type": "any"})
        self.container.chunks = [{"text": "No tools today."}, finish()]
        response = await self.client.post("/v1/messages", json=body)
        self.assertIn("Call one of the available tools in this response.", prompts[0])
        self.assertEqual(response.status_code, 500)
        error = response.json()["error"]
        self.assertEqual(error["type"], "api_error")
        self.assertEqual(error["message"], "tool_choice any of Read, but the model called none")

        # A stream has sent the text so far; the error is its last event
        self.container.chunks = [{"text": "No tools today."}, finish()]
        streamed = await self.client.post("/v1/messages", json=body | {"stream": True})
        events = sse_events(streamed.text)
        texts = [
            e["delta"]["text"] for e in events if e.get("delta", {}).get("type") == "text_delta"
        ]
        self.assertEqual("".join(texts), "No tools today.")
        self.assertEqual(events[-1]["type"], "error")
        self.assertIn("but the model called none", events[-1]["error"]["message"])

    async def test_forced_choice_drops_default_text_constraints(self):
        # A sampler default that only allows "done" would refuse the call on every try
        seen = []
        generate = self.container.stream_generate

        def capture(request_id, prompt, params, *args, **kwargs):
            seen.append((params.regex_pattern, params.grammar_string))
            return generate(request_id, prompt, params, *args, **kwargs)

        self.container.stream_generate = capture
        grammar = 'root ::= "done"'
        defaults = {
            "regex_pattern": {"override": "done", "force": False},
            "grammar_string": {"override": grammar, "force": False},
        }
        forced = {"regex_pattern": {"override": "done", "force": True}}
        for overrides, choice in ((defaults, "any"), (defaults, "auto"), (forced, "any")):
            self.container.chunks = [{"text": tool_text("Read", {"path": "x"})}, finish()]
            with server_overrides(overrides):
                response = await self.client.post(
                    "/v1/messages", json=self.body(tools=[READ], tool_choice={"type": choice})
                )
            self.assertEqual(response.status_code, 200, response.text)
        # A constraint the server forces stays, as in chat completions
        self.assertEqual(seen, [(None, None), ("done", grammar), ("done", None)])

    async def test_none_without_a_parser_sends_no_tools(self):
        seen = []
        generate = self.container.stream_generate

        def capture(request_id, prompt, params, *args, **kwargs):
            seen.append(params.tools)
            return generate(request_id, prompt, params, *args, **kwargs)

        self.container.stream_generate = capture
        self.container.tool_format = None
        body = self.body(tools=[READ], tool_choice={"type": "none"})
        response = await self.client.post("/v1/messages", json=body)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(seen, [None])
        # A tool the model may call still needs a parser
        response = await self.client.post("/v1/messages", json=self.body(tools=[READ]))
        self.assertEqual(response.status_code, 400)

    async def test_auth_error_shape(self):
        app = make_app()
        app.dependency_overrides.clear()
        with patch("common.auth.DISABLE_AUTH", False), patch("common.auth.AUTH_KEYS", None):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                response = await client.post("/v1/messages", json=self.body())
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.json()["error"]["type"], "authentication_error")

    async def test_generation_failure(self):
        self.container.chunks = [{"text": "partial"}, RuntimeError("boom")]
        response = await self.client.post("/v1/messages", json=self.body())
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["error"]["type"], "api_error")
        self.container.chunks = [{"text": "partial"}, RuntimeError("boom")]
        streamed = await self.client.post("/v1/messages", json=self.body(stream=True))
        events = sse_events(streamed.text)
        self.assertEqual(events[-1]["type"], "error")
        self.assertIn("event: error", streamed.text)
        self.assertTrue(self.container.closed)

    async def test_count_tokens(self):
        response = await self.client.post(
            "/v1/messages/count_tokens",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "one two three"}],
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertGreater(response.json()["input_tokens"], 0)

    async def test_count_tokens_counts_the_tool_choice_instruction(self):
        counts = {}
        for choice in ("auto", "any"):
            response = await self.client.post(
                "/v1/messages/count_tokens",
                json={
                    "model": "test-model",
                    "tools": [READ],
                    "tool_choice": {"type": choice},
                    "messages": [{"role": "user", "content": "one two three"}],
                },
            )
            counts[choice] = response.json()["input_tokens"]
        self.assertGreater(counts["any"], counts["auto"])

    async def test_anthropic_sdk(self):
        try:
            import anthropic
        except ImportError:
            self.skipTest("anthropic SDK not installed")
        # Newer SDK releases ship on the httpx2 fork and refuse httpx clients.
        try:
            import httpx2 as sdk_httpx
        except ImportError:
            sdk_httpx = httpx
        client = anthropic.AsyncAnthropic(
            api_key="x",
            base_url="http://test",
            http_client=sdk_httpx.AsyncClient(transport=sdk_httpx.ASGITransport(app=make_app())),
        )
        self.container.chunks = [
            {"text": "<think>plan</think>Reading." + tool_text("Read", {"path": "x"})},
            finish(),
        ]
        message = await client.messages.create(
            model="test-model",
            max_tokens=64,
            tools=[READ],
            thinking={"type": "adaptive"},
            messages=[{"role": "user", "content": "read x"}],
        )
        self.assertEqual([b.type for b in message.content], ["thinking", "text", "tool_use"])
        self.assertEqual(message.content[2].input, {"path": "x"})

        self.container.chunks = [
            {"text": "<think>plan</think>Reading." + tool_text("Read", {"path": "x"})},
            finish(),
        ]
        async with client.messages.stream(
            model="test-model",
            max_tokens=64,
            tools=[READ],
            thinking={"type": "adaptive"},
            messages=[
                {"role": "user", "content": "read x"},
                {"role": "assistant", "content": [c.model_dump() for c in message.content]},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": message.content[2].id,
                            "content": "file",
                        }
                    ],
                },
            ],
        ) as stream:
            text = "".join([chunk async for chunk in stream.text_stream])
            final = await stream.get_final_message()
        self.assertEqual(text, "Reading.")
        self.assertEqual(final.stop_reason, "tool_use")
        self.assertEqual(final.content[0].thinking, "plan")
        self.assertEqual(final.content[2].input, {"path": "x"})
        self.assertEqual(final.usage.cache_read_input_tokens, 3)

        count = await client.messages.count_tokens(
            model="test-model", messages=[{"role": "user", "content": "a b"}]
        )
        self.assertGreater(count.input_tokens, 0)

        self.container.chunks = [finish()]
        with self.assertRaises(anthropic.BadRequestError):
            await client.messages.create(model="test-model", max_tokens=64, messages=[])
