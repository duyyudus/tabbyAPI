"""Strict tool-call validation for the Hermes, Kimi, OLMo 3 and LFM2 parsers, and
splitting a run of calls into calls parsed alone."""

import json
import unittest

from endpoints.OAI.utils.tools import parse_tool_run, parse_toolcalls, split_toolcalls


def hermes_call(body):
    return f"<tool_call>\n{body}\n</tool_call>"


def kimi_section(*calls):
    inner = "".join(
        f"<|tool_call_begin|>functions.{name}:{i}<|tool_call_argument_begin|>{args}"
        "<|tool_call_end|>"
        for i, (name, args) in enumerate(calls)
    )
    return f"<|tool_calls_section_begin|>{inner}<|tool_calls_section_end|>"


def olmo3_block(*lines):
    return "<function_calls>\n" + "\n".join(lines) + "\n</function_calls>"


def lfm2_block(body):
    return f"<|tool_call_start|>{body}<|tool_call_end|>"


class StrictParseMixin:
    tool_format = None

    def parse(self, text):
        return parse_toolcalls(text, self.tool_format, strict=True)

    def assert_rejected(self, text):
        with self.assertRaises(ValueError):
            self.parse(text)
        # Non-strict parsing stays lenient and never raises
        parse_toolcalls(text, self.tool_format)

    def args(self, call):
        return json.loads(call.function.arguments)


class HermesStrictTests(StrictParseMixin, unittest.TestCase):
    tool_format = "hermes"

    def test_parallel_calls_accepted(self):
        text = hermes_call('{"name": "a", "arguments": {"x": 1}}') + hermes_call(
            '{"name": "b", "arguments": "{\\"y\\": 2}"}'
        )
        calls = self.parse(text)
        self.assertEqual([c.function.name for c in calls], ["a", "b"])
        self.assertEqual(self.args(calls[1]), {"y": 2})

    def test_null_arguments_accepted(self):
        calls = self.parse(hermes_call('{"name": "a", "arguments": null}'))
        self.assertEqual(self.args(calls[0]), {})

    def test_dropped_block_rejected(self):
        good = hermes_call('{"name": "a", "arguments": {}}')
        self.assert_rejected(good + hermes_call('{"name": "b", "arguments": {'))
        self.assert_rejected(good + hermes_call('{"arguments": {}}'))

    def test_non_json_string_arguments_rejected(self):
        self.assert_rejected(hermes_call('{"name": "a", "arguments": "not json"}'))

    def test_non_object_arguments_rejected(self):
        self.assert_rejected(hermes_call('{"name": "a", "arguments": [1, 2]}'))


class KimiStrictTests(StrictParseMixin, unittest.TestCase):
    tool_format = "kimi"

    def test_parallel_calls_accepted(self):
        calls = self.parse(kimi_section(("a", '{"x": 1}'), ("b", "")))
        self.assertEqual([c.function.name for c in calls], ["a", "b"])
        self.assertEqual(self.args(calls[1]), {})

    def test_dropped_call_rejected(self):
        broken = "<|tool_call_begin|>functions.b:1 {}<|tool_call_end|>"
        text = kimi_section(("a", "{}")).replace(
            "<|tool_calls_section_end|>", broken + "<|tool_calls_section_end|>"
        )
        self.assert_rejected(text)

    def test_invalid_json_arguments_rejected(self):
        self.assert_rejected(kimi_section(("a", '{"x": ')))

    def test_non_object_arguments_rejected(self):
        self.assert_rejected(kimi_section(("a", "null")))
        self.assert_rejected(kimi_section(("a", "[1]")))


class Olmo3StrictTests(StrictParseMixin, unittest.TestCase):
    tool_format = "olmo3"

    def test_parallel_and_multiline_calls_accepted(self):
        text = olmo3_block('a(x=1, y="s")', "b(z={", '  "k": [1, 2]', "})", "c()")
        calls = self.parse(text)
        self.assertEqual([c.function.name for c in calls], ["a", "b", "c"])
        self.assertEqual(self.args(calls[1]), {"z": {"k": [1, 2]}})

    def test_unparseable_line_rejected(self):
        self.assert_rejected(olmo3_block("a(x=1)", "not a call"))

    def test_positional_argument_rejected(self):
        self.assert_rejected(olmo3_block("a(1, x=2)"))

    def test_duplicate_argument_rejected(self):
        self.assert_rejected(olmo3_block("a(x=1, x=2)"))

    def test_unterminated_block_rejected(self):
        self.assert_rejected("<function_calls>\na(x=1)")


class Lfm2StrictTests(StrictParseMixin, unittest.TestCase):
    tool_format = "lfm2"

    def test_parallel_calls_accepted(self):
        calls = self.parse(lfm2_block("[a(x=1), b(from='y')]"))
        self.assertEqual([c.function.name for c in calls], ["a", "b"])
        self.assertEqual(self.args(calls[1]), {"from": "y"})

    def test_unparseable_block_rejected(self):
        self.assert_rejected(lfm2_block("[a(x=1)]") + lfm2_block("[b(x=]"))

    def test_positional_argument_rejected(self):
        self.assert_rejected(lfm2_block("[a(1, x=2)]"))
        self.assert_rejected(lfm2_block("[a(**kw)]"))

    def test_duplicate_argument_rejected(self):
        self.assert_rejected(lfm2_block("[a(x=1, x=2)]"))

    def test_non_literal_argument_rejected(self):
        self.assert_rejected(lfm2_block("[a(x=some_name)]"))

    def test_non_call_list_rejected(self):
        self.assert_rejected(lfm2_block("[a(x=1), 5]"))


if __name__ == "__main__":
    unittest.main()


def dsml_invoke(space, name, value):
    return (
        f'<｜DSML｜{space}invoke name="{name}">\n'
        f'<｜DSML｜{space}parameter name="path" string="true">{value}</｜DSML｜{space}parameter>\n'
        f"</｜DSML｜{space}invoke>"
    )


# Two calls in each format split_toolcalls tells apart
TWO_CALLS = {
    "hermes": hermes_call('{"name": "Read", "arguments": {"path": "a"}}')
    + "\n"
    + hermes_call('{"name": "Write", "arguments": {"path": "b"}}'),
    "glm4_5": "<tool_call>Read<arg_key>path</arg_key><arg_value>a</arg_value></tool_call>"
    "<tool_call>Write<arg_key>path</arg_key><arg_value>b</arg_value></tool_call>",
    "qwen3_coder": "<tool_call>\n<function=Read>\n<parameter=path>\na\n</parameter>\n"
    "</function>\n</tool_call>\n<tool_call>\n<function=Write>\n<parameter=path>\nb\n"
    "</parameter>\n</function>\n</tool_call>",
    "deepseek_v4": "<｜DSML｜tool_calls>\n"
    + dsml_invoke("", "Read", "a")
    + "\n"
    + dsml_invoke("", "Write", "b")
    + "\n</｜DSML｜tool_calls>",
    "deepseek_v41": "<｜DSML｜ calls>\n"
    + dsml_invoke(" ", "Read", "a")
    + "\n"
    + dsml_invoke(" ", "Write", "b")
    + "\n</｜DSML｜ calls>",
    "kimi": kimi_section(("Read", '{"path": "a"}'), ("Write", '{"path": "b"}')),
    "minimax_m2": '<minimax:tool_call>\n<invoke name="Read">\n<parameter name="path">a'
    '</parameter>\n</invoke>\n<invoke name="Write">\n<parameter name="path">b</parameter>\n'
    "</invoke>\n</minimax:tool_call>",
    "hy3": "<tool_calls:opensource>\n<tool_call:opensource>Read<tool_sep:opensource>\n"
    "<arg_key:opensource>path</arg_key:opensource>\n<arg_value:opensource>a"
    "</arg_value:opensource>\n</tool_call:opensource>\n<tool_call:opensource>Write"
    "<tool_sep:opensource>\n<arg_key:opensource>path</arg_key:opensource>\n"
    "<arg_value:opensource>b</arg_value:opensource>\n</tool_call:opensource>\n"
    "</tool_calls:opensource>",
    "gemma4": '<|tool_call>call:Read{path:<|"|>a<|"|>}<tool_call|>'
    '<|tool_call>call:Write{path:<|"|>b<|"|>}<tool_call|>',
}


class SplitTests(unittest.TestCase):
    """A run of calls splits into texts that each parse, strictly, to one of its calls."""

    def calls(self, text, tool_format):
        return [
            (call.function.name, json.loads(call.function.arguments))
            for call in parse_toolcalls(text, tool_format, strict=True)
        ]

    def test_each_call_parses_alone(self):
        for tool_format, text in TWO_CALLS.items():
            with self.subTest(tool_format=tool_format):
                parts = split_toolcalls(text, tool_format)
                self.assertEqual(len(parts), 2)
                self.assertEqual(
                    [call for part in parts for call in self.calls(part, tool_format)],
                    [("Read", {"path": "a"}), ("Write", {"path": "b"})],
                )

    def test_text_outside_the_calls_is_a_piece_of_its_own(self):
        # An unclosed call after complete ones, say: it fails to parse alone,
        # and the calls before it still parse
        for tool_format, text in TWO_CALLS.items():
            with self.subTest(tool_format=tool_format):
                parts = split_toolcalls(text + " and more", tool_format)
                self.assertEqual(len(parts), 3)
                self.assertEqual(parts[2].strip(), "and more")
                self.assertEqual(len(self.calls(parts[0], tool_format)), 1)
                with self.assertRaises(ValueError):
                    parse_toolcalls(parts[2], tool_format, strict=True)
        # Nor are formats it doesn't tell calls apart in
        self.assertIsNone(split_toolcalls(olmo3_block('Read(path="a")'), "olmo3"))


# The tag that closes each format's second call
CALL_ENDS = {
    "hermes": "</tool_call>",
    "glm4_5": "</tool_call>",
    "qwen3_coder": "</tool_call>",
    "gemma4": "<tool_call|>",
    "deepseek_v4": "</｜DSML｜invoke>",
    "deepseek_v41": "</｜DSML｜ invoke>",
    "kimi": "<|tool_call_end|>",
    "minimax_m2": "</invoke>",
    "hy3": "</tool_call:opensource>",
}


class OpenRunTests(unittest.TestCase):
    """A run stopped inside its second call: the first still parses alone."""

    def test_complete_call_before_an_unfinished_one(self):
        for tool_format, text in TWO_CALLS.items():
            with self.subTest(tool_format=tool_format):
                # Unfinished second call, and in group formats the group left open
                cut = text[: text.rindex(CALL_ENDS[tool_format])]
                with self.assertRaises(ValueError):
                    parse_toolcalls(cut, tool_format, strict=True)
                calls = parse_tool_run(cut, tool_format)
                self.assertEqual(calls[0].function.name, "Read")
                self.assertEqual(json.loads(calls[0].function.arguments), {"path": "a"})
                self.assertEqual([type(c).__name__ for c in calls], ["ToolCall", "UnparsedCall"])


class DeepSeekStrictTests(unittest.TestCase):
    """Both DSML dialects get the same checks, in either spelling of the tags."""

    def test_duplicate_parameter_rejected(self):
        for space, tool_format, wrapper in (
            ("", "deepseek_v4", "tool_calls"),
            (" ", "deepseek_v41", " calls"),
            (" ", "deepseek_v4", "tool_calls"),
        ):
            with self.subTest(tool_format=tool_format, space=space):
                parameter = (
                    f'<｜DSML｜{space}parameter name="file_path" string="true">{{}}'
                    f"</｜DSML｜{space}parameter>"
                )
                call = (
                    f'<｜DSML｜{wrapper}>\n<｜DSML｜{space}invoke name="Write">\n'
                    + parameter.format("a")
                    + "\n"
                    + parameter.format("b")
                    + f"\n</｜DSML｜{space}invoke>\n</｜DSML｜{wrapper}>"
                )
                with self.assertRaisesRegex(ValueError, "duplicate"):
                    parse_toolcalls(call, tool_format, strict=True)
                # Without the duplicate, the call parses in this spelling
                single = call.replace("\n" + parameter.format("b"), "")
                self.assertEqual(
                    json.loads(
                        parse_toolcalls(single, tool_format, strict=True)[0].function.arguments
                    ),
                    {"file_path": "a"},
                )

    def test_unconsumed_call_rejected(self):
        # A call the parser skips (its name unquoted) must not vanish silently
        for tool_format in ("deepseek_v4", "deepseek_v41"):
            with self.subTest(tool_format=tool_format):
                text = TWO_CALLS["deepseek_v41"].replace(
                    "\n</｜DSML｜ calls>",
                    "\n<｜DSML｜ invoke name=Grep>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
                )
                if tool_format == "deepseek_v4":
                    text = text.replace("｜ calls>", "｜tool_calls>")
                self.assertEqual(len(parse_toolcalls(text, tool_format)), 2)
                with self.assertRaises(ValueError):
                    parse_toolcalls(text, tool_format, strict=True)
