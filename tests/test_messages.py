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
        self.assertEqual(chat.messages[-1].content, "hi\n\nCall the Write tool in this response.")
        self.assertFalse(tools.parallel)
        chat, _ = adapt_request(request(tools=[READ], tool_choice={"type": "none"}))
        self.assertEqual([t.function.name for t in chat.tools], ["Read"])
        self.assertIn("Do not call any tools", chat.messages[-1].content)
        self.assertEqual(chat.tool_choice, "none")
        chat, _ = adapt_request(request())
        self.assertEqual(chat.tool_choice, "none")
        chat, _ = adapt_request(request(tools=[READ]))
        self.assertEqual(chat.tool_choice, "auto")
        with self.assertRaises(MessagesRequestError):
            adapt_request(request(tools=[READ], tool_choice={"type": "tool", "name": "Nope"}))

    def test_tool_choice_keeps_the_prompt_prefix(self):
        """A forced or disabled choice changes only the end of the prompt, so the
        cached prefix of the conversation (tools, system prompt, history) is reused."""

        history = [
            {"role": "user", "content": "read x"},
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {}}],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "X"}],
            },
        ]
        base, _ = adapt_request(request(system="sys", tools=[READ, WRITE], messages=history))
        for choice in ({"type": "none"}, {"type": "any"}, {"type": "tool", "name": "Write"}):
            with self.subTest(choice=choice):
                chat, _ = adapt_request(
                    request(system="sys", tools=[READ, WRITE], messages=history, tool_choice=choice)
                )
                self.assertEqual(chat.tools, base.tools)
                self.assertEqual(chat.messages[: len(base.messages)], base.messages)
                # After tool results the instruction is a short user turn of its own
                self.assertEqual(len(chat.messages), len(base.messages) + 1)
                self.assertEqual(chat.messages[-1].role, "user")
        # A continued assistant message stays last, the instruction before it
        prefill = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "The"}]
        chat, _ = adapt_request(
            request(tools=[READ], messages=prefill, tool_choice={"type": "none"})
        )
        self.assertEqual([m.role for m in chat.messages], ["user", "assistant"])
        self.assertIn("Do not call any tools", chat.messages[0].content)
        self.assertTrue(chat.continue_final_message)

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
