"""
tool_choice and parallel_tool_calls in chat completions, applied as in the
Messages API: every tool stays in the prompt, a one-turn instruction after the
final user message asks for the choice, and the reply is checked against it.

- A named tool not in tools, or "required" with no tools, is a 400.
- With parallel_tool_calls false only the first call is returned; with a named
  tool, calls to other tools are dropped once it is called. Either way no call
  is streamed before the finish settles which go out.
- A reply that doesn't follow a forced choice fails with a retryable server
  error, as a detected loop does, rather than handing the client a call it
  didn't choose or text instead of a call.
- With "none", Harmony and Glimmer tool messages come back as text, as calls
  written in the tag formats do.

No model weights or GPU required.
"""

import asyncio
import json
import pathlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from fastapi import FastAPI, HTTPException

from common import model, sampling
from common.auth import check_api_key
from common.networking import add_request_id
from common.templating import PromptTemplate
from endpoints.OAI.router import router
from endpoints.OAI.types.chat_completion import ChatCompletionRequest, ChatCompletionResponse
from endpoints.OAI.types.completion import CompletionRequest, CompletionResponse
from endpoints.OAI.utils import chat_completion as cc
from endpoints.OAI.utils.chat_completion import (
    apply_chat_template,
    release_text_constraints,
    tool_choice_instruction,
)
from common.errors import ToolChoiceHTTPException
from test_chat_completion_finish import (
    HE,
    HERMES_BAD,
    HERMES_CALL,
    HS,
    QS,
    QE,
    LENGTH,
    QWEN_CALL,
    complete,
    deltas,
    finish_reasons,
    make_mc,
    stream_chunks,
)
from test_continue_final_message import container

TOOLS = [
    {"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}
    for name in ("f", "g")
]
TEMPLATE = (
    "{% if tools %}<tools>{% for t in tools %}{{ t.function.name }};{% endfor %}</tools>{% endif %}"
    "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}<|end|>{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}"
)
NAMED_G = {"type": "function", "function": {"name": "g"}}


def request(**fields):
    fields.setdefault("messages", [{"role": "user", "content": "Weather?"}])
    fields.setdefault("tools", TOOLS)
    return ChatCompletionRequest(**fields)


def template_container():
    return container(
        prompt_template=PromptTemplate("test", TEMPLATE),
        use_vision=False,
        template_vars_default={},
        template_vars_force={},
        get_special_tokens=lambda: {},
        hf_model=type("HF", (), {"add_bos_token": staticmethod(lambda: False)})(),
        model_dir=pathlib.Path("m"),
    )


async def render(data, instruction):
    with patch.object(model, "container", template_container()):
        prompt, _ = await apply_chat_template(data, instruction)
    return prompt


class InstructionTests(unittest.TestCase):
    def test_instruction_for_each_choice(self):
        for choice, expected in (
            (None, None),
            ("auto", None),
            ("none", "Do not call any tools in this response; reply with text only."),
            ("required", "Call one of the available tools in this response."),
            (NAMED_G, "Call the g tool in this response."),
        ):
            with self.subTest(choice=choice):
                self.assertEqual(tool_choice_instruction(request(tool_choice=choice)), expected)

    def test_none_without_tools_needs_no_instruction(self):
        self.assertIsNone(tool_choice_instruction(request(tools=None, tool_choice="none")))

    def test_choices_the_tools_cannot_satisfy_are_400s(self):
        for fields in (
            {"tool_choice": {"type": "function", "function": {"name": "missing"}}},
            {"tool_choice": "required", "tools": None},
            {"tool_choice": NAMED_G, "tools": None},
        ):
            with self.subTest(fields=fields):
                with self.assertRaises(HTTPException) as raised:
                    tool_choice_instruction(request(**fields))
                self.assertEqual(raised.exception.status_code, 400)
                self.assertIn("tool_choice", raised.exception.detail)


class PromptTests(unittest.IsolatedAsyncioTestCase):
    async def test_instruction_follows_the_final_user_message(self):
        data = request(tool_choice=NAMED_G)
        prompt = await render(data, tool_choice_instruction(data))
        # Every tool stays, so the prompt up to the final message is unchanged
        self.assertTrue(prompt.startswith("<tools>f;g;</tools>"))
        self.assertIn("<|user|>Weather?\n\nCall the g tool in this response.<|end|>", prompt)
        # The request itself is left as the client sent it
        self.assertEqual(data.messages[-1].content, "Weather?")

    async def test_parts_get_the_instruction_as_a_part(self):
        data = request(
            tool_choice="required",
            messages=[{"role": "user", "content": [{"type": "text", "text": "Weather?"}]}],
        )
        prompt = await render(data, tool_choice_instruction(data))
        self.assertIn("Weather?\n\nCall one of the available tools", prompt)
        self.assertEqual(len(data.messages[-1].content), 1)

    async def test_after_tool_results_it_is_a_user_message_of_its_own(self):
        data = request(
            tool_choice="none",
            messages=[
                {"role": "user", "content": "Weather?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "1",
                            "type": "function",
                            "function": {"name": "f", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "1", "content": "Sunny"},
            ],
        )
        prompt = await render(data, tool_choice_instruction(data))
        self.assertTrue(
            prompt.endswith(
                "<|tool|>Sunny<|end|><|user|>Do not call any tools in this response; "
                "reply with text only.<|end|><|assistant|>"
            )
        )

    async def test_a_continued_reply_stays_last(self):
        data = request(
            tool_choice="required",
            messages=[
                {"role": "user", "content": "Weather?"},
                {"role": "assistant", "content": "Let me"},
            ],
            add_generation_prompt=False,
            continue_final_message=True,
        )
        prompt = await render(data, tool_choice_instruction(data))
        self.assertIn("Weather?\n\nCall one of the available tools in this response.", prompt)
        self.assertTrue(prompt.endswith("<|assistant|>Let me"))

    async def test_request_messages_are_left_as_sent(self):
        # Rendering takes the parts as one string, in its own copy
        parts = [{"type": "text", "text": "Weather?"}, {"type": "text", "text": " Now."}]
        data = request(messages=[{"role": "user", "content": parts}])
        prompt = await render(data, None)
        self.assertIn("<|user|>Weather? Now.<|end|>", prompt)
        self.assertEqual([p.text for p in data.messages[0].content], ["Weather?", " Now."])

    async def test_no_instruction_unless_given(self):
        # As the Messages and Responses APIs call it: they add their own
        data = request(tool_choice="none")
        prompt = await render(data, None)
        self.assertNotIn("Do not call", prompt)


class OutputTests(unittest.IsolatedAsyncioTestCase):
    def warnings(self, mocked):
        return [str(call.args[0]) for call in mocked.call_args_list]

    async def test_parallel_false_keeps_the_first_call(self):
        mc = make_mc(["Calling.", HERMES_CALL, HERMES_CALL], tool_format="hermes")
        response = await complete(mc, request(parallel_tool_calls=False))
        choice = response.choices[0]
        self.assertEqual(choice.finish_reason, "tool_calls")
        self.assertEqual(len(choice.message.tool_calls), 1)
        self.assertEqual(choice.message.content, "Calling.")

        # Both calls without the setting
        response = await complete(mc, request())
        self.assertEqual(len(response.choices[0].message.tool_calls), 2)

    async def test_parallel_false_streams_no_call_before_the_finish(self):
        # Qwen calls are otherwise streamed as fragments while generated, on a
        # model loaded with stream_tool_arguments
        mc = make_mc(["Calling.", QWEN_CALL, QWEN_CALL], stream_tool_arguments=True)
        chunks = await stream_chunks(mc, request(parallel_tool_calls=False, stream=True))
        calls = [tc for d in deltas(chunks) for tc in d.get("tool_calls") or []]
        self.assertEqual([tc["index"] for tc in calls], [0])
        self.assertEqual(calls[0]["function"]["name"], "f")
        self.assertEqual(finish_reasons(chunks)[-1], "tool_calls")
        self.assertEqual("".join(d.get("content") or "" for d in deltas(chunks)), "Calling.")

        chunks = await stream_chunks(mc, request(stream=True))
        indexes = {tc["index"] for d in deltas(chunks) for tc in d.get("tool_calls") or []}
        self.assertEqual(indexes, {0, 1})

    async def fails(self, mc, data, expected):
        """The reply fails, streamed and not, as a retryable server error."""

        with self.assertRaises(ToolChoiceHTTPException) as raised:
            await complete(mc, data)
        self.assertEqual(raised.exception.status_code, 500)
        self.assertIn(expected, raised.exception.detail)

        chunks = await stream_chunks(mc, data.model_copy(update={"stream": True}))
        error = chunks[-1]["error"]
        self.assertEqual(error["code"], "tool_choice_not_followed")
        self.assertIn(expected, error["message"])
        self.assertFalse([d for d in deltas(chunks[:-1]) if d.get("tool_calls")])
        return chunks

    async def test_required_call_not_made_fails(self):
        mc = make_mc(["Sunny, probably."], tool_format="hermes")
        chunks = await self.fails(
            mc, request(tool_choice="required"), "required one of f, g, but the model called none"
        )
        # What was streamed before the finish stays streamed
        self.assertEqual(
            "".join(d.get("content") or "" for d in deltas(chunks[:-1])), "Sunny, probably."
        )

    async def test_call_to_another_tool_than_named_fails(self):
        # The client must not run a tool it didn't choose
        await self.fails(
            make_mc([HERMES_CALL], tool_format="hermes"),
            request(tool_choice=NAMED_G),
            "named g, but the model called f",
        )
        await self.fails(
            make_mc([QWEN_CALL]), request(tool_choice=NAMED_G), "named g, but the model called f"
        )

    async def test_required_accepts_only_the_request_tools(self):
        # A call to a tool the request doesn't declare satisfies nothing
        stray = HERMES_CALL.replace('"name": "f"', '"name": "not_declared"')
        await self.fails(
            make_mc([stray], tool_format="hermes"),
            request(tool_choice="required"),
            "required one of f, g, but the model called not_declared",
        )
        stray = QWEN_CALL.replace("=f>", "=not_declared>")
        await self.fails(make_mc([stray]), request(tool_choice="required"), "called not_declared")

        # Next to a declared call, it is dropped
        mc = make_mc(
            [HERMES_CALL, HERMES_CALL.replace('"name": "f"', '"name": "x"')], tool_format="hermes"
        )
        with patch.object(cc.xlogger, "warning") as warning:
            response = await complete(mc, request(tool_choice="required"))
        self.assertEqual([c.function.name for c in response.choices[0].message.tool_calls], ["f"])
        self.assertTrue(any("dropping the calls to x" in w for w in self.warnings(warning)))

    async def test_named_choice_makes_one_call(self):
        # Two calls to the named tool would run the action twice
        g_call = HERMES_CALL.replace('"name": "f"', '"name": "g"')
        mc = make_mc([g_call, g_call.replace('"a": 1', '"a": 2')], tool_format="hermes")
        response = await complete(mc, request(tool_choice=NAMED_G))
        calls = response.choices[0].message.tool_calls
        self.assertEqual(
            [(c.function.name, c.function.arguments) for c in calls], [("g", '{"a": 1}')]
        )

        g_call = QWEN_CALL.replace("=f>", "=g>")
        chunks = await stream_chunks(
            make_mc([g_call, g_call]), request(tool_choice=NAMED_G, stream=True)
        )
        calls = [tc for d in deltas(chunks) for tc in d.get("tool_calls") or []]
        self.assertEqual([(tc["index"], tc["function"]["name"]) for tc in calls], [(0, "g")])

    async def test_cut_off_reply_keeps_its_finish(self):
        # A reply ended by max_tokens never got to its call
        mc = make_mc(["Let me"], finish=LENGTH, tool_format="hermes")
        response = await complete(mc, request(tool_choice="required"))
        self.assertEqual(response.choices[0].finish_reason, "length")

    async def test_named_tool_alone_is_returned(self):
        # The named tool is called, and another too: the other call is dropped
        g_call = HERMES_CALL.replace('"name": "f"', '"name": "g"')
        mc = make_mc(["Checking.", HERMES_CALL, g_call], tool_format="hermes")
        with patch.object(cc.xlogger, "warning") as warning:
            response = await complete(mc, request(tool_choice=NAMED_G))
        choice = response.choices[0]
        self.assertEqual([c.function.name for c in choice.message.tool_calls], ["g"])
        self.assertEqual(choice.message.tool_calls[0].index, 0)
        self.assertEqual(choice.message.content, "Checking.")
        self.assertTrue(any("dropping the calls to f" in w for w in self.warnings(warning)))

        # Streamed, no fragment of the dropped call goes out
        mc = make_mc([QWEN_CALL, QWEN_CALL.replace("=f>", "=g>")])
        chunks = await stream_chunks(mc, request(tool_choice=NAMED_G, stream=True))
        calls = [tc for d in deltas(chunks) for tc in d.get("tool_calls") or []]
        self.assertEqual([(tc["index"], tc["function"]["name"]) for tc in calls], [(0, "g")])
        self.assertEqual(finish_reasons(chunks)[-1], "tool_calls")

    async def test_followed_choice_logs_nothing(self):
        mc = make_mc([HERMES_CALL], tool_format="hermes")
        with patch.object(cc.xlogger, "warning") as warning:
            await complete(mc, request(tool_choice={"type": "function", "function": {"name": "f"}}))
        self.assertFalse([w for w in self.warnings(warning) if "tool_choice" in w])


HARMONY_CALL = '<|channel|>commentary to=functions.f <|constrain|>json<|message|>{"a": 1}<|call|>'
GLIMMER_CALL = (
    '<|start|>assistant to=f<|message|><atem:function_calls>\n<atem:invoke name="f">\n'
    '<atem:parameter name="a">1</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>'
)
# What each format's call text carries of the arguments
WRITTEN = {"harmony": '{"a": 1}', "muse_glimmer": '<atem:parameter name="a">1'}


# A Hermes call whose arguments aren't an object; the lenient parser let it out
HERMES_LIST_ARGS = HS + '{"name": "g", "arguments": []}' + HE
QWEN_UNCLOSED = QS + "<function=g>\n<parameter=a>\nx"
QWEN_TWICE = (
    QS + "<function=f>\n<parameter=a>\nx\n</parameter>\n<parameter=a>\ny\n</parameter>\n"
    "</function>\n" + QE
)


class StrictParsingTests(unittest.IsolatedAsyncioTestCase):
    """
    Calls are parsed strictly, as in the Messages and Responses APIs. A call
    that would go out but doesn't parse means no call is made: the tool text
    is output as is, as for any tool text that doesn't parse.
    """

    async def both(self, mc, data):
        """The non-streamed choice, and the streamed calls, content and finishes."""

        choice = (await complete(mc, data)).choices[0]
        chunks = await stream_chunks(mc, data.model_copy(update={"stream": True}))
        calls = [tc for d in deltas(chunks) for tc in d.get("tool_calls") or []]
        content = "".join(d.get("content") or "" for d in deltas(chunks))
        return choice, calls, content, finish_reasons(chunks)

    async def test_arguments_that_arent_an_object_make_no_call(self):
        mc = make_mc(["Calling.", HERMES_LIST_ARGS], tool_format="hermes")
        choice, calls, content, finishes = await self.both(mc, request())
        self.assertIsNone(choice.message.tool_calls)
        self.assertEqual(choice.finish_reason, "stop")
        self.assertEqual(choice.message.content, "Calling." + HERMES_LIST_ARGS)
        self.assertEqual(
            (calls, content, finishes[-1]), ([], "Calling." + HERMES_LIST_ARGS, "stop")
        )

    async def test_arguments_are_checked_where_the_format_doesnt(self):
        # The old Mistral format parses a list of arguments without complaint
        text = '[TOOL_CALLS][{"name": "g", "arguments": []}]'
        mc = make_mc([text], tool_format="mistral_old")
        choice, calls, content, _ = await self.both(mc, request())
        self.assertIsNone(choice.message.tool_calls)
        self.assertEqual((calls, content), ([], text))
        # A dict of arguments still goes out
        mc = make_mc(
            ['[TOOL_CALLS][{"name": "g", "arguments": {"a": 1}}]'], tool_format="mistral_old"
        )
        choice = (await complete(mc, request())).choices[0]
        self.assertEqual([tc.function.name for tc in choice.message.tool_calls], ["g"])

    async def test_a_malformed_call_that_would_go_out_makes_no_call_at_all(self):
        # As the other APIs fail such a reply: the client doesn't run half of it
        for malformed in (HERMES_LIST_ARGS, HERMES_BAD):
            # HERMES_BAD's broken JSON was skipped by the lenient parser, which
            # let the call before it out alone
            with self.subTest(malformed=malformed):
                mc = make_mc([HERMES_CALL + malformed], tool_format="hermes")
                choice, calls, content, _ = await self.both(mc, request())
                self.assertIsNone(choice.message.tool_calls)
                self.assertEqual(choice.message.content, HERMES_CALL + malformed)
                self.assertEqual(calls, [])

    async def test_text_between_calls_doesnt_let_part_of_the_batch_through(self):
        # Separate runs: the malformed call still keeps the valid one back
        mc = make_mc([HERMES_CALL, " and then ", HERMES_LIST_ARGS], tool_format="hermes")
        choice, calls, content, finishes = await self.both(mc, request())
        self.assertIsNone(choice.message.tool_calls)
        self.assertEqual(choice.finish_reason, "stop")
        self.assertEqual(choice.message.content, HERMES_CALL + " and then " + HERMES_LIST_ARGS)
        self.assertEqual((calls, finishes[-1]), ([], "stop"))
        self.assertEqual(content, HERMES_CALL + " and then " + HERMES_LIST_ARGS)
        # With parallel_tool_calls false the first call is the malformed one
        mc = make_mc([HERMES_LIST_ARGS, " and then ", HERMES_CALL], tool_format="hermes")
        choice, calls, _, _ = await self.both(mc, request(parallel_tool_calls=False))
        self.assertIsNone(choice.message.tool_calls)
        self.assertEqual(calls, [])
        # A malformed call the choice leaves out, in its own run, doesn't count
        named_f = {"type": "function", "function": {"name": "f"}}
        mc = make_mc([HERMES_CALL, " and then ", HERMES_LIST_ARGS], tool_format="hermes")
        choice, calls, _, _ = await self.both(mc, request(tool_choice=named_f))
        self.assertEqual([tc.function.name for tc in choice.message.tool_calls], ["f"])

    async def test_an_unfinished_call_before_a_valid_one_makes_no_call(self):
        # g never closes inside its wrapper; the valid f after it must not go out alone
        unfinished = QS + "<function=g>\n<parameter=a>\nx\n" + QE
        mc = make_mc([unfinished + QWEN_CALL])
        choice, calls, content, finishes = await self.both(mc, request())
        self.assertIsNone(choice.message.tool_calls)
        self.assertEqual((calls, content, finishes[-1]), ([], unfinished + QWEN_CALL, "stop"))

    async def test_a_hermes_block_with_no_object_keeps_the_next_call_back(self):
        # The block runs on into the next call, whose braces the parser reads
        text = HS + "garbage" + HERMES_CALL
        choice, calls, content, finishes = await self.both(
            make_mc([text], tool_format="hermes"), request()
        )
        self.assertIsNone(choice.message.tool_calls)
        self.assertEqual((calls, content, finishes[-1]), ([], text, "stop"))

    async def test_a_gemma_string_left_open_keeps_the_next_call_back(self):
        for opening, valid in (
            ('"x', '<|tool_call>call:f{b:"y"}<tool_call|>'),
            ('<|"|>x', '<|tool_call>call:f{b:<|"|>y<|"|>}<tool_call|>'),
        ):
            with self.subTest(opening=opening):
                text = "<|tool_call>garbage " + opening + valid
                mc = make_mc([text], tool_format="gemma4")
                choice, calls, content, finishes = await self.both(mc, request())
                self.assertIsNone(choice.message.tool_calls)
                self.assertEqual((calls, content, finishes[-1]), ([], text, "stop"))

    async def test_gemma_arguments_that_dont_decode_make_no_call(self):
        text = "<|tool_call>call:f{content:}<tool_call|>"
        mc = make_mc([text], tool_format="gemma4")
        choice, calls, content, finishes = await self.both(mc, request())
        self.assertIsNone(choice.message.tool_calls)
        self.assertEqual((calls, content, finishes[-1]), ([], text, "stop"))
        # A call with no arguments still goes out
        mc = make_mc(["<|tool_call>call:f{}<tool_call|>"], tool_format="gemma4")
        choice = (await complete(mc, request())).choices[0]
        self.assertEqual(
            [(tc.function.name, tc.function.arguments) for tc in choice.message.tool_calls],
            [("f", "{}")],
        )

    async def test_an_incomplete_tag_in_a_qwen_value_is_markup(self):
        text = (
            QS
            + "<function=f>\n<parameter=a>\nliteral <parameter= and <tool_call>\n</parameter>\n</function>\n"
            + QE
        )
        choice, calls, _, finishes = await self.both(make_mc([text]), request())
        self.assertEqual(choice.finish_reason, "tool_calls")
        self.assertEqual(
            json.loads(choice.message.tool_calls[0].function.arguments),
            {"a": "literal <parameter= and <tool_call>"},
        )
        self.assertEqual(finishes[-1], "tool_calls")

    async def test_a_malformed_call_left_out_doesnt_count(self):
        # Named f: the malformed call to g isn't going out anyway
        mc = make_mc([HERMES_CALL + HERMES_LIST_ARGS], tool_format="hermes")
        named_f = {"type": "function", "function": {"name": "f"}}
        choice, calls, _, finishes = await self.both(mc, request(tool_choice=named_f))
        self.assertEqual([tc.function.name for tc in choice.message.tool_calls], ["f"])
        self.assertEqual([tc["function"]["name"] for tc in calls], ["f"])
        self.assertEqual(finishes[-1], "tool_calls")
        # Nor one after the first with parallel_tool_calls false
        mc = make_mc([QWEN_CALL + QWEN_UNCLOSED])
        choice, calls, _, _ = await self.both(mc, request(parallel_tool_calls=False))
        self.assertEqual([tc.function.name for tc in choice.message.tool_calls], ["f"])
        self.assertEqual([tc["function"]["name"] for tc in calls], ["f"])

    async def test_a_forced_call_that_doesnt_parse_fails(self):
        with self.assertRaises(ToolChoiceHTTPException) as raised:
            await complete(
                make_mc([HERMES_LIST_ARGS], tool_format="hermes"), request(tool_choice=NAMED_G)
            )
        self.assertIn("named g, but its call to g could not be parsed", raised.exception.detail)

    async def test_a_parameter_given_twice_makes_no_call(self):
        # The client would get one of the two values without a word. By default
        # no piece of the call has gone out, streamed or not
        choice, calls, content, finishes = await self.both(make_mc([QWEN_TWICE]), request())
        self.assertIsNone(choice.message.tool_calls)
        self.assertEqual(choice.finish_reason, "stop")
        self.assertEqual((calls, content, finishes[-1]), ([], QWEN_TWICE, "stop"))
        # With stream_tool_arguments the pieces are out already: the finish
        # stays stop, so the client doesn't take them for a complete call
        mc = make_mc([QWEN_TWICE], stream_tool_arguments=True)
        chunks = await stream_chunks(mc, request(stream=True))
        self.assertTrue([tc for d in deltas(chunks) for tc in d.get("tool_calls") or []])
        self.assertEqual(finish_reasons(chunks)[-1], "stop")


class ChannelFormatTests(unittest.IsolatedAsyncioTestCase):
    """Harmony and Glimmer write calls as messages of their own, which the parser always splits out."""

    def mc(self, chunk, flag):
        mc = make_mc([chunk])
        setattr(mc, flag, True)
        return mc

    async def test_none_returns_no_call(self):
        for chunk, flag in ((HARMONY_CALL, "harmony"), (GLIMMER_CALL, "muse_glimmer")):
            with self.subTest(format=flag):
                response = await complete(self.mc(chunk, flag), request())
                self.assertEqual(response.choices[0].finish_reason, "tool_calls")

                for stream in (False, True):
                    data = request(tool_choice="none", stream=stream)
                    if stream:
                        chunks = await stream_chunks(self.mc(chunk, flag), data)
                        self.assertEqual(finish_reasons(chunks)[-1], "stop")
                        self.assertFalse([d for d in deltas(chunks) if d.get("tool_calls")])
                        text = "".join(d.get("content") or "" for d in deltas(chunks))
                    else:
                        response = await complete(self.mc(chunk, flag), data)
                        choice = response.choices[0]
                        self.assertEqual(choice.finish_reason, "stop")
                        self.assertFalse(choice.message.tool_calls)
                        text = choice.message.content
                    # The call the model wrote anyway is text
                    self.assertIn(WRITTEN[flag], text)

    async def test_no_tool_events_reach_the_other_apis(self):
        # Messages builds its no-tool requests with tool_choice "none"
        for chunk, flag in ((HARMONY_CALL, "harmony"), (GLIMMER_CALL, "muse_glimmer")):
            with self.subTest(format=flag), patch.object(cc, "model") as mocked:
                mocked.container = self.mc(chunk, flag)
                source = cc.iter_generation_events(
                    "id", "PROMPT", request(tool_choice="none"), False
                )
                channels = {c for packet in [p async for p in source] for c, _ in packet["events"]}
                self.assertNotIn(cc.TOOL, channels)


QWEN_TEMPLATE = (
    pathlib.Path(__file__).parent.parent / "templates" / "qwen3.8-fixed.jinja"
).read_text()
TOOL_FOLLOW_UP = [
    {"role": "user", "content": "Weather in Paris?"},
    {
        "role": "assistant",
        "content": "",
        "reasoning_content": "I should call the tool.",
        "tool_calls": [
            {"id": "1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
        ],
    },
    {"role": "tool", "tool_call_id": "1", "content": "Sunny"},
]


class TemplateHistoryTests(unittest.IsolatedAsyncioTestCase):
    """
    Qwen's template, with preserve_thinking false, renders an assistant turn's
    reasoning only after the latest user message, so an instruction added as a
    user message after tool results would drop it.
    """

    async def render(self, preserve, choice, messages=TOOL_FOLLOW_UP):
        mc = template_container()
        mc.prompt_template = PromptTemplate("qwen", QWEN_TEMPLATE)
        kwargs = {} if preserve is None else {"preserve_thinking": preserve}
        data = request(messages=messages, tool_choice=choice, chat_template_kwargs=kwargs)
        with patch.object(model, "container", mc):
            prompt, _ = await apply_chat_template(data, tool_choice_instruction(data))
        return prompt, data

    async def test_reasoning_stays_when_the_template_would_drop_it(self):
        # A system message after the tool results isn't a new query, so the
        # reasoning stays, and the instruction still comes after the turns
        prompt, data = await self.render(False, "required")
        self.assertIn("I should call the tool.", prompt)
        self.assertIn(
            "</tool_response><|im_end|>\n<|im_start|>system\nCall one of the available tools in "
            "this response.<|im_end|>",
            prompt,
        )
        self.assertEqual(prompt.count("<|im_start|>user"), 2)  # the query, and the tool results
        self.assertEqual(data.messages[0].content, "Weather in Paris?")

    async def test_another_choice_keeps_the_cached_history(self):
        # Switching the named tool changes the prompt only after the tool result
        for result in ("Sunny", "Sunny\n"):
            messages = TOOL_FOLLOW_UP[:2] + [{**TOOL_FOLLOW_UP[2], "content": result}]
            prompts = []
            for name in ("f", "g"):
                choice = {"type": "function", "function": {"name": name}}
                prompt, _ = await self.render(False, choice, messages)
                prompts.append(prompt)
            with self.subTest(result=result):
                self.assertIn("<|im_start|>system\nCall the f tool in this response.", prompts[0])
                history = prompts[0][: prompts[0].index("</tool_response>")]
                self.assertTrue(prompts[1].startswith(history))

    async def test_a_continued_reply_alone_still_gets_it(self):
        # No history before the instruction: nothing to keep, nothing to probe
        mc = template_container()
        mc.prompt_template = PromptTemplate("qwen", QWEN_TEMPLATE)
        data = request(
            messages=[{"role": "assistant", "content": "Let me"}],
            tool_choice="required",
            add_generation_prompt=False,
            continue_final_message=True,
        )
        with patch.object(model, "container", mc):
            prompt, _ = await apply_chat_template(data, tool_choice_instruction(data))
        self.assertIn(
            "<|im_start|>user\nCall one of the available tools in this response.<|im_end|>", prompt
        )
        self.assertTrue(prompt.endswith("Let me"))

    async def test_otherwise_it_follows_the_tool_results(self):
        for preserve in (None, True):
            with self.subTest(preserve_thinking=preserve):
                auto, _ = await self.render(preserve, "auto")
                required, _ = await self.render(preserve, "required")
                history = auto[: auto.rindex("<|im_start|>assistant")]
                self.assertTrue(required.startswith(history))
                self.assertIn(
                    "<|im_start|>user\nCall one of the available tools in this response.<|im_end|>",
                    required[len(history) :],
                )


# Takes tool results followed by the reply, but no user turn after tool results
STRICT_TEMPLATE = (
    "{% for m in messages %}"
    "{% if m.role == 'user' and loop.previtem is defined and loop.previtem.role == 'tool' %}"
    "{{ raise_exception('A user turn may not follow tool results') }}{% endif %}"
    "<|{{ m.role }}|>{{ m.content }}<|end|>{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}"
)


# Takes no user or system message after tool results
STRICTER_TEMPLATE = STRICT_TEMPLATE.replace(
    "m.role == 'user' and loop.previtem", "m.role in ('user', 'system') and loop.previtem"
)


async def render_with(template, messages, choice):
    mc = template_container()
    mc.prompt_template = PromptTemplate("strict", template)
    data = request(messages=messages, tool_choice=choice)
    with patch.object(model, "container", mc):
        prompt, _ = await apply_chat_template(data, tool_choice_instruction(data))
    return prompt


class TemplateRefusalTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_system_message_takes_it(self):
        # No user message after tool results, so a system message carries it
        prompt = await render_with(STRICT_TEMPLATE, TOOL_FOLLOW_UP, "required")
        self.assertIn("<|user|>Weather in Paris?<|end|>", prompt)
        self.assertTrue(
            prompt.endswith(
                "<|tool|>Sunny<|end|><|system|>Call one of the available tools in this "
                "response.<|end|><|assistant|>"
            )
        )

    async def test_otherwise_the_latest_user_message_does(self):
        # Never the tool result, where models take it for tool output
        prompt = await render_with(STRICTER_TEMPLATE, TOOL_FOLLOW_UP, "required")
        self.assertIn(
            "<|user|>Weather in Paris?\n\nCall one of the available tools in this response.<|end|>",
            prompt,
        )
        self.assertTrue(prompt.endswith("<|tool|>Sunny<|end|><|assistant|>"))


# Refuses a user turn after tool results, and like many stock templates (Llama
# 3.x, DeepSeek V3/R1, Gemma, Mistral) renders only a leading system message,
# skipping any other without an error
LEADING_SYSTEM_TEMPLATE = STRICT_TEMPLATE.replace(
    "<|{{ m.role }}|>{{ m.content }}<|end|>",
    "{% if m.role != 'system' or loop.first %}<|{{ m.role }}|>{{ m.content }}<|end|>{% endif %}",
)


class SkippedSystemMessageTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_system_message_the_template_skips_doesnt_take_it(self):
        prompt = await render_with(LEADING_SYSTEM_TEMPLATE, TOOL_FOLLOW_UP, "required")
        self.assertIn(
            "<|user|>Weather in Paris?\n\nCall one of the available tools in this response.<|end|>",
            prompt,
        )
        self.assertTrue(prompt.endswith("<|tool|>Sunny<|end|><|assistant|>"))

    async def test_with_no_user_message_the_prompt_goes_without(self):
        prompts = {}
        with patch.object(cc.xlogger, "warning") as warning:
            for choice in ("auto", "required"):
                prompts[choice] = await render_with(
                    LEADING_SYSTEM_TEMPLATE, TOOL_FOLLOW_UP[1:], choice
                )
        self.assertEqual(prompts["required"], prompts["auto"])
        self.assertTrue(any("goes without it" in str(c.args[0]) for c in warning.call_args_list))


class TrimmedHistoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_system_message_takes_it(self):
        # Only a tool call and its result: no user message to take the instruction
        prompt = await render_with(STRICT_TEMPLATE, TOOL_FOLLOW_UP[1:], "required")
        self.assertTrue(
            prompt.endswith(
                "<|system|>Call one of the available tools in this response.<|end|><|assistant|>"
            )
        )

    async def test_refused_everywhere_the_prompt_goes_without(self):
        prompts = {}
        with patch.object(cc.xlogger, "warning") as warning:
            for choice in ("auto", "required"):
                prompts[choice] = await render_with(STRICTER_TEMPLATE, TOOL_FOLLOW_UP[1:], choice)
        self.assertEqual(prompts["required"], prompts["auto"])
        self.assertTrue(any("goes without it" in str(c.args[0]) for c in warning.call_args_list))


class TextConstraintTests(unittest.TestCase):
    def test_forced_choice_drops_text_constraints(self):
        for choice in ("required", NAMED_G):
            with self.subTest(choice=choice):
                data = request(
                    tool_choice=choice, json_schema={"type": "object"}, regex_pattern="a+"
                )
                release_text_constraints(data)
                self.assertIsNone(data.json_schema)
                self.assertIsNone(data.regex_pattern)

    def test_other_choices_keep_them(self):
        for choice in (None, "auto", "none"):
            with self.subTest(choice=choice):
                data = request(tool_choice=choice, json_schema={"type": "object"})
                release_text_constraints(data)
                self.assertEqual(data.json_schema, {"type": "object"})


FORCED_REGEX = {"regex_pattern": {"override": "a+", "force": True}}
SERVER_SCHEMA = {"type": "object", "properties": {"server": {"type": "string"}}}
FORCED_SCHEMA = {"json_schema": {"override": SERVER_SCHEMA, "force": True}}


def server_overrides(overrides):
    return patch.object(type(sampling.overrides_container), "effective", return_value=overrides)


class ServerForcedConstraintTests(unittest.TestCase):
    """A grammar the server forces stays, whatever tool_choice the client sends."""

    def test_it_stays_under_a_forced_choice(self):
        # Whether it leaves room for the call depends on the grammar: the reply decides
        for choice in ("required", NAMED_G):
            with self.subTest(choice=choice), server_overrides(FORCED_REGEX):
                data = request(tool_choice=choice, json_schema={"type": "object"})
                release_text_constraints(data)
                self.assertEqual(data.regex_pattern, "a+")
                # What the request asked for still gives way
                self.assertIsNone(data.json_schema)

    def test_unforced_choices_leave_it_alone(self):
        with server_overrides(FORCED_REGEX):
            data = request(tool_choice="auto")
            release_text_constraints(data)
        self.assertEqual(data.regex_pattern, "a+")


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

        self.patch = patch.object(model, "container", template_container())
        self.patch.start()
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )

    async def asyncTearDown(self):
        await self.client.aclose()
        self.patch.stop()

    def body(self, **fields):
        return {"messages": [{"role": "user", "content": "Weather?"}], "tools": TOOLS} | fields

    async def test_template_endpoint_shows_the_instruction(self):
        response = await self.client.post("/v1/apply-template", json=self.body(tool_choice=NAMED_G))
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("Call the g tool in this response.", response.json()["prompt"])

    async def test_invalid_choice_is_rejected_before_loading_a_model(self):
        with patch("endpoints.OAI.router.load_inline_model") as load:
            response = await self.client.post(
                "/v1/chat/completions",
                json=self.body(model="another-model", tools=[], tool_choice="required"),
            )
        self.assertEqual(response.status_code, 400, response.text)
        load.assert_not_called()

    async def test_json_mode_gives_way_to_a_forced_call(self):
        # A JSON grammar would refuse the tool tag, and a retry meet it again
        seen = []

        async def generate(prompt, embeddings, data, *args):
            seen.append(data.json_schema)
            return ChatCompletionResponse(choices=[], model="m")

        with patch("endpoints.OAI.router.generate_chat_completion", generate):
            for choice in ("required", "auto"):
                response = await self.client.post(
                    "/v1/chat/completions",
                    json=self.body(tool_choice=choice, response_format={"type": "json_object"}),
                )
                self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(seen, [None, {"type": "object"}])

    async def test_server_forced_schema_wins_over_response_format(self):
        seen = []

        async def generate(prompt, embeddings, data, *args):
            seen.append(data.json_schema)
            return ChatCompletionResponse(choices=[], model="m")

        formats = (
            {"type": "text"},
            {"type": "json_object"},
            {"type": "json_schema", "json_schema": {"type": "object", "properties": {}}},
        )
        with (
            server_overrides(FORCED_SCHEMA),
            patch("endpoints.OAI.router.generate_chat_completion", generate),
        ):
            for choice in ("auto", "required"):
                for response_format in formats:
                    response = await self.client.post(
                        "/v1/chat/completions",
                        json=self.body(tool_choice=choice, response_format=response_format),
                    )
                    self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(seen, [SERVER_SCHEMA] * 6)

    async def run_behind_a_switch(self, path, generator, response, bodies):
        """
        Send the bodies at once: the first loads a model whose layer forces
        SERVER_SCHEMA, after all were validated under the previous overrides.
        Returns the json_schema each reached generation with, in arrival order.
        """

        loaded = asyncio.Event()

        async def load(model_name, request):
            if not loaded.is_set():
                await asyncio.sleep(0.05)
                sampling.overrides_container.model_overrides = FORCED_SCHEMA
                loaded.set()

        seen = []

        async def generate(*args):
            data = next(a for a in args if hasattr(a, "json_schema"))
            seen.append(data.json_schema)
            return response

        with (
            patch.object(sampling.overrides_container, "model_overrides", {}),
            patch("endpoints.OAI.router.load_lock", asyncio.Lock()),
            patch("endpoints.OAI.router.load_inline_model", load),
            patch(f"endpoints.OAI.router.{generator}", generate),
            patch.object(model, "check_context_length"),
        ):
            replies = await asyncio.gather(*(self.client.post(path, json=b) for b in bodies))
            # Sent after the switch: validated under it, so not again
            with (
                patch.object(ChatCompletionRequest, "model_validate", side_effect=AssertionError),
                patch.object(CompletionRequest, "model_validate", side_effect=AssertionError),
            ):
                replies.append(await self.client.post(path, json=bodies[0]))
        for reply in replies:
            self.assertEqual(reply.status_code, 200, reply.text)
        return seen

    async def test_requests_behind_a_model_switch_get_its_overrides(self):
        # The one that loads, one queued for the same model, and one naming no model
        for path, generator, response, body in (
            (
                "/v1/chat/completions",
                "generate_chat_completion",
                ChatCompletionResponse(choices=[], model="m"),
                self.body(),
            ),
            (
                "/v1/completions",
                "generate_completion",
                CompletionResponse(choices=[], model="m"),
                {"prompt": "Hi"},
            ),
        ):
            with self.subTest(path=path):
                named = body | {"model": "another-model"}
                seen = await self.run_behind_a_switch(
                    path, generator, response, [named, named, body]
                )
                self.assertEqual(seen, [SERVER_SCHEMA] * 4)

    async def test_completions_keep_a_server_forced_schema(self):
        seen = []

        async def generate(prompt, data, *args):
            seen.append(data.json_schema)
            return CompletionResponse(choices=[], model="m")

        with (
            server_overrides(FORCED_SCHEMA),
            patch("endpoints.OAI.router.generate_completion", generate),
            patch.object(model, "check_context_length"),
        ):
            for response_format in ({"type": "json_object"}, {"type": "text"}):
                reply = await self.client.post(
                    "/v1/completions", json={"prompt": "Hi", "response_format": response_format}
                )
                self.assertEqual(reply.status_code, 200, reply.text)
        self.assertEqual(seen, [SERVER_SCHEMA, SERVER_SCHEMA])

    async def test_unknown_named_tool_is_a_400(self):
        named = {"type": "function", "function": {"name": "missing"}}
        for path in ("/v1/chat/completions", "/v1/apply-template"):
            with self.subTest(path=path):
                response = await self.client.post(path, json=self.body(tool_choice=named))
                self.assertEqual(response.status_code, 400, response.text)


if __name__ == "__main__":
    unittest.main()
