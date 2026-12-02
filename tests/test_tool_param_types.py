"""Parameter values typed from the request's tool schema, for parsing and for delta streaming."""

import asyncio
import json
import unittest
from unittest.mock import patch

from endpoints.OAI.types.tools import ToolSpec
from endpoints.OAI.utils import tools as tools_module
from endpoints.OAI.utils.toolcall_formats import glm4_5, hy3, minimax_m2, qwen3_coder
from endpoints.OAI.utils.toolcall_formats.common import coerce_param_value, param_types_from_tools
from endpoints.OAI.utils import toolcall_stream
from endpoints.OAI.utils.toolcall_stream import QwenToolCallDeltaStreamer, make_delta_streamer

LT, GT = chr(60), chr(62)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "mode": {"type": "integer"},
                    "flags": {"anyOf": [{"type": "string"}, {"type": "array"}]},
                    "meta": {"type": "object"},
                },
            },
        },
    },
    {"type": "function", "function": {"name": "no_params"}},
]


def qwen_call(name, params, wrapped=True):
    body = "".join(f"{LT}parameter={k}{GT}\n{v}\n{LT}/parameter{GT}\n" for k, v in params)
    block = f"{LT}function={name}{GT}\n{body}{LT}/function{GT}"
    return f"{LT}tool_call{GT}\n{block}\n{LT}/tool_call{GT}" if wrapped else block


class ParamTypesTests(unittest.TestCase):
    def test_from_dicts_and_models(self):
        expected = {
            "write_file": {
                "path": "string",
                "content": "string",
                "mode": "integer",
                "flags": None,
                "meta": "object",
            },
            "no_params": {},
        }
        self.assertEqual(param_types_from_tools(TOOLS), expected)
        self.assertEqual(param_types_from_tools([ToolSpec(**t) for t in TOOLS]), expected)
        self.assertEqual(param_types_from_tools(None), {})

    def test_coercion_follows_the_declared_type(self):
        # The format's parser has already removed the template's whitespace, so
        # whatever whitespace is left belongs to the value
        self.assertEqual(coerce_param_value("\n123\n", "string"), "\n123\n")
        self.assertEqual(coerce_param_value(" 123\n", "integer"), 123)
        self.assertEqual(coerce_param_value("  indented\n"), "  indented\n")
        self.assertEqual(coerce_param_value('{"a": 1}', "string"), '{"a": 1}')
        self.assertEqual(coerce_param_value("true", "string"), "true")
        self.assertEqual(coerce_param_value("123", "integer"), 123)
        self.assertEqual(coerce_param_value("not a number", "integer"), "not a number")
        # Untyped: the old guess
        self.assertEqual(coerce_param_value("123"), 123)
        self.assertEqual(coerce_param_value("123 apples"), "123 apples")


class TypedParsingTests(unittest.TestCase):
    def test_qwen_string_parameter_stays_a_string(self):
        text = qwen_call("write_file", [("path", "123"), ("mode", "644"), ("flags", "[1]")])
        types = param_types_from_tools(TOOLS)
        (call,) = qwen3_coder.parse_toolcalls(text, param_types=types)
        self.assertEqual(
            json.loads(call.function.arguments), {"path": "123", "mode": 644, "flags": [1]}
        )
        # Without the schema the path is guessed as a number, as before
        (call,) = qwen3_coder.parse_toolcalls(text)
        self.assertEqual(json.loads(call.function.arguments)["path"], 123)

    def test_string_parameter_holding_json_is_kept_verbatim(self):
        """A package.json written through a `write` tool must stay text (PR #513's case)."""

        package_json = '{"name": "demo", "private": true}'
        text = qwen_call("write_file", [("path", "package.json"), ("content", package_json)])
        types = param_types_from_tools(TOOLS)
        (call,) = tools_module.parse_toolcalls(text, "qwen3_coder", types)
        args = json.loads(call.function.arguments)
        self.assertEqual(args["content"], package_json)
        self.assertIsInstance(args["content"], str)
        # Without the schema the old coercion turns it into an object
        (call,) = tools_module.parse_toolcalls(text, "qwen3_coder")
        self.assertEqual(
            json.loads(call.function.arguments)["content"], {"name": "demo", "private": True}
        )

    def test_dispatcher_passes_types_only_where_accepted(self):
        types = param_types_from_tools(TOOLS)
        text = qwen_call("write_file", [("path", "123")])
        (call,) = tools_module.parse_toolcalls(text, "qwen3_coder", types)
        self.assertEqual(json.loads(call.function.arguments), {"path": "123"})
        # A JSON format ignores the types and still parses
        hermes = (
            LT + "tool_call" + GT + '{"name": "f", "arguments": {"a": 1}}' + LT + "/tool_call" + GT
        )
        (call,) = tools_module.parse_toolcalls(hermes, "hermes", types)
        self.assertEqual(call.function.name, "f")

    def test_other_untyped_text_formats_accept_the_schema(self):
        types = {"f": {"a": "string"}}
        mm = (
            f'{LT}minimax:tool_call{GT}{LT}invoke name="f"{GT}'
            f'{LT}parameter name="a"{GT}12{LT}/parameter{GT}{LT}/invoke{GT}{LT}/minimax:tool_call{GT}'
        )
        glm = f"{LT}tool_call{GT}f{LT}arg_key{GT}a{LT}/arg_key{GT}{LT}arg_value{GT}12{LT}/arg_value{GT}{LT}/tool_call{GT}"
        for module, text in ((minimax_m2, mm), (glm4_5, glm), (hy3, None)):
            if text is None:
                continue
            (call,) = module.parse_toolcalls(text, param_types=types)
            self.assertEqual(json.loads(call.function.arguments), {"a": "12"}, module.__name__)
            (call,) = module.parse_toolcalls(text)
            self.assertEqual(json.loads(call.function.arguments), {"a": 12}, module.__name__)


def stream(text, param_types, n=3):
    streamer = QwenToolCallDeltaStreamer(param_types)
    frames = [streamer.feed(text[i : i + n]) for i in range(0, len(text), n)]
    frames = [f for f in frames if f]
    assembled = {}
    for frame in frames:
        for delta in frame:
            entry = assembled.setdefault(delta["index"], {"name": None, "args": ""})
            if "name" in delta.get("function", {}):
                entry["name"] = delta["function"]["name"]
            entry["args"] += delta["function"].get("arguments", "")
    return streamer, frames, assembled


class TypedStreamingTests(unittest.TestCase):
    types = param_types_from_tools(TOOLS)

    def argument_frames(self, frames, index=0):
        return [
            d["function"]["arguments"]
            for f in frames
            for d in f
            if d["index"] == index and "arguments" in d.get("function", {})
        ]

    def test_declared_string_streams_from_the_first_character(self):
        content = "2024 report\n- first\n- second\n" + "x" * 200
        text = qwen_call("write_file", [("path", "123"), ("content", content)])
        streamer, frames, assembled = stream(text, self.types)

        expected = qwen3_coder.parse_toolcalls(text, param_types=self.types)[0].function.arguments
        self.assertEqual(assembled[0]["args"], expected)
        self.assertEqual(json.loads(expected)["path"], "123")
        # The content arrived in many fragments, not one piece at the close tag
        self.assertGreater(len(self.argument_frames(frames)), 20)

    def test_untyped_value_is_held_until_it_cannot_be_json(self):
        content = "2024 report " + "y" * 200
        text = qwen_call("write_file", [("content", content)])
        streamer, frames, assembled = stream(text, None)
        expected = qwen3_coder.parse_toolcalls(text)[0].function.arguments
        self.assertEqual(assembled[0]["args"], expected)
        # Starts with a digit: without a schema the whole value waits for the close tag
        self.assertLessEqual(len(self.argument_frames(frames)), 4)

    def test_typed_non_string_is_emitted_whole(self):
        text = qwen_call("write_file", [("mode", "644"), ("meta", '{"a": [1, 2]}')])
        streamer, frames, assembled = stream(text, self.types)
        expected = qwen3_coder.parse_toolcalls(text, param_types=self.types)[0].function.arguments
        self.assertEqual(assembled[0]["args"], expected)
        self.assertEqual(json.loads(expected), {"mode": 644, "meta": {"a": [1, 2]}})

    def test_verify_agrees_with_the_typed_parse(self):
        text = qwen_call("write_file", [("path", "123"), ("mode", "7")])
        streamer, frames, assembled = stream(text, self.types)
        errors = []
        import endpoints.OAI.utils.toolcall_stream as tcs

        original = tcs.xlogger.error
        tcs.xlogger.error = lambda *a, **k: errors.append(a)
        try:
            streamer.verify(text, "test")
        finally:
            tcs.xlogger.error = original
        self.assertEqual(errors, [])

    def test_factory(self):
        self.assertIsInstance(make_delta_streamer("qwen3_5", self.types), QwenToolCallDeltaStreamer)
        self.assertIsNone(make_delta_streamer("hermes", self.types))
        self.assertIsNone(make_delta_streamer(None, self.types))


class WiringTests(unittest.IsolatedAsyncioTestCase):
    async def test_request_schema_reaches_the_streamer(self):
        import test_tool_delta_streaming as wiring

        content = "2024 report " + "z" * 120
        text = (
            wiring.TC_S
            + f"{LT}function=get_weather{GT}"
            + f"{LT}parameter=city{GT}\n{content}{LT}/parameter{GT}"
            + f"{LT}/function{GT}"
            + wiring.TC_E
        )
        chunks = wiring.pieces(wiring.RS + "thinking" + wiring.RE) + wiring.pieces(text)
        frames, _ = await wiring.run_collector(wiring.make_mc(chunks), wiring.make_request())
        tool_frames = [f for f in frames if isinstance(f, dict) and f.get("delta_tool_calls")]
        # The city parameter is declared string in the request, so the digit-led
        # value streams in fragments instead of arriving whole at the close tag
        self.assertGreater(len(tool_frames), 10)
        args = "".join(
            d["function"].get("arguments", "") for f in tool_frames for d in f["delta_tool_calls"]
        )
        self.assertEqual(json.loads(args), {"city": content})


if __name__ == "__main__":
    unittest.main()


def glm_call(name, params):
    """A call as GLM's template writes it: nothing around a value."""

    pairs = "".join(
        f"{LT}arg_key{GT}{k}{LT}/arg_key{GT}{LT}arg_value{GT}{v}{LT}/arg_value{GT}"
        for k, v in params
    )
    return f"{LT}tool_call{GT}{name}{pairs}{LT}/tool_call{GT}"


# Values whose own whitespace is content: indentation for an edit, a file's final
# newline, blank lines, and degenerate values
WHITESPACE_VALUES = [
    "        return 1",
    "import os\nprint(os.getcwd())\n",
    "    if a:\n        b\n",
    "\n\nafter two blank lines",
    "trailing spaces   ",
    "\n",
    "\n\n",
    "  ",
    "",
    "x",
]


class ValueWhitespaceTests(unittest.TestCase):
    """A value rendered the way the model's template writes it parses back unchanged."""

    types = param_types_from_tools(TOOLS)

    def test_glm_value_keeps_its_whitespace(self):
        for value in WHITESPACE_VALUES:
            with self.subTest(value=value):
                text = glm_call("write_file", [("path", "a.py"), ("content", value)])
                (call,) = glm4_5.parse_toolcalls(text, param_types=self.types)
                self.assertEqual(json.loads(call.function.arguments)["content"], value)

    def test_qwen_value_loses_only_the_template_newlines(self):
        for value in WHITESPACE_VALUES:
            with self.subTest(value=value):
                text = qwen_call("write_file", [("path", "a.py"), ("content", value)])
                (call,) = qwen3_coder.parse_toolcalls(text, param_types=self.types)
                self.assertEqual(json.loads(call.function.arguments)["content"], value)
        # A value written without the template's newlines is taken as it is
        text = f"{LT}function=write_file{GT}{LT}parameter=content{GT}  x{LT}/parameter{GT}{LT}/function{GT}"
        (call,) = qwen3_coder.parse_toolcalls(text, param_types=self.types)
        self.assertEqual(json.loads(call.function.arguments)["content"], "  x")

    def test_qwen_stream_matches_the_parse_at_any_chunking(self):
        for types in (self.types, None):
            for value in WHITESPACE_VALUES:
                text = qwen_call("write_file", [("content", value), ("path", "a.py")])
                expected = qwen3_coder.parse_toolcalls(text, param_types=types)[0]
                for n in (1, 2, 3, 7, len(text)):
                    with self.subTest(typed=types is not None, value=value, chunk=n):
                        with patch.object(toolcall_stream.xlogger, "error") as error:
                            streamer, _, assembled = stream(text, types, n)
                            streamer.verify(text, "test")
                        self.assertEqual(assembled[0]["args"], expected.function.arguments)
                        error.assert_not_called()
                if types is not None:
                    self.assertEqual(json.loads(expected.function.arguments)["content"], value)

    def test_reindented_edit_stays_a_change(self):
        """Indentation is all that differs, so stripping it made the edit a no-op."""

        params = [("path", "a.py"), ("content", "    x = 1"), ("mode", "1")]
        for parse, text in (
            (glm4_5.parse_toolcalls, glm_call("write_file", params)),
            (qwen3_coder.parse_toolcalls, qwen_call("write_file", params)),
        ):
            (call,) = parse(text, param_types=self.types)
            self.assertEqual(json.loads(call.function.arguments)["content"], "    x = 1")
