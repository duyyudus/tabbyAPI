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


# One call per format whose string argument holds the format's own opening tags
LITERAL = {
    "hermes": (
        hermes_call('{"name": "Write", "arguments": {"content": "a <tool_call> b"}}'),
        "a <tool_call> b",
    ),
    "qwen3_coder": (
        "<tool_call>\n<function=Write>\n<parameter=content>\nsee <tool_call> <function=x> here\n"
        "</parameter>\n</function>\n</tool_call>",
        "see <tool_call> <function=x> here",
    ),
    "glm4_5": (
        "<tool_call>Write<arg_key>content</arg_key><arg_value>a <tool_call> b</arg_value></tool_call>",
        "a <tool_call> b",
    ),
    "deepseek_v41": (
        '<｜DSML｜ calls>\n<｜DSML｜ invoke name="Write">\n<｜DSML｜ parameter name="content" '
        'string="true">a <｜DSML｜ calls> <｜DSML｜ invoke name="x"> b</｜DSML｜ parameter>\n'
        "</｜DSML｜ invoke>\n</｜DSML｜ calls>",
        'a <｜DSML｜ calls> <｜DSML｜ invoke name="x"> b',
    ),
    "kimi": (
        kimi_section(("Write", json.dumps({"content": "a <|tool_call_begin|> b"}))),
        "a <|tool_call_begin|> b",
    ),
    "minimax_m2": (
        '<minimax:tool_call>\n<invoke name="Write">\n<parameter name="content">a '
        '<minimax:tool_call> <invoke name="x"> b</parameter>\n</invoke>\n</minimax:tool_call>',
        'a <minimax:tool_call> <invoke name="x"> b',
    ),
    "hy3": (
        "<tool_calls:opensource>\n<tool_call:opensource>Write<tool_sep:opensource>\n"
        "<arg_key:opensource>content</arg_key:opensource>\n<arg_value:opensource>a "
        "<tool_call:opensource> <arg_key:opensource> b</arg_value:opensource>\n"
        "</tool_call:opensource>\n</tool_calls:opensource>",
        "a <tool_call:opensource> <arg_key:opensource> b",
    ),
    "gemma4": (
        '<|tool_call>call:Write{content:<|"|>a <|tool_call> b<|"|>}<tool_call|>',
        "a <|tool_call> b",
    ),
}


# The tag that closes each format's first value: taken out, the value runs on
VALUE_ENDS = {
    "hermes": "</tool_call>",
    "glm4_5": "</arg_value>",
    "qwen3_coder": "</parameter>",
    "gemma4": "<tool_call|>",
    "deepseek_v4": "</｜DSML｜parameter>",
    "deepseek_v41": "</｜DSML｜ parameter>",
    "kimi": "<|tool_call_end|>",
    "minimax_m2": "</parameter>",
    "hy3": "</arg_value:opensource>",
}


class LiteralMarkupTests(unittest.TestCase):
    """A tool may be given markup as input: tags inside a value aren't structure."""

    def test_opening_tags_inside_a_value(self):
        for tool_format, (text, value) in LITERAL.items():
            with self.subTest(tool_format=tool_format):
                calls = parse_toolcalls(text, tool_format, strict=True)
                self.assertEqual(len(calls), 1)
                self.assertEqual(json.loads(calls[0].function.arguments), {"content": value})

    def test_both_gemma_string_forms(self):
        for value in (
            '"literal <|tool_call> in documentation"',
            '<|"|>literal <|tool_call> here<|"|>',
        ):
            with self.subTest(value=value):
                text = f"<|tool_call>call:Write{{content:{value}}}<tool_call|>"
                calls = parse_toolcalls(text, "gemma4", strict=True)
                self.assertEqual(len(calls), 1)
                self.assertIn("<|tool_call>", json.loads(calls[0].function.arguments)["content"])

    def test_a_value_that_runs_on_is_counted(self):
        # A value that never closes: what follows it, the next call included,
        # must stay visible to the counts
        for tool_format, text in TWO_CALLS.items():
            with self.subTest(tool_format=tool_format):
                end = VALUE_ENDS[tool_format]
                broken = text.replace(end, "", 1)
                # Some parsers fail on it themselves (GLM and Hy3 pair keys with
                # missing values); strict callers take any error as a rejection
                with self.assertRaises(Exception):
                    parse_toolcalls(broken, tool_format, strict=True)

    def test_an_unfinished_call_in_a_closed_wrapper(self):
        # g never closes its parameter or function, but its wrapper is closed
        # and a valid call to f follows: f alone must not pass for the run
        text = (
            "<tool_call>\n<function=g>\n<parameter=a>\nx\n</tool_call>"
            "<tool_call>\n<function=f>\n<parameter=b>\ny\n</parameter>\n</function>\n</tool_call>"
        )
        with self.assertRaises(ValueError):
            parse_toolcalls(text, "qwen3_coder", strict=True)

    def test_a_malformed_call_cant_hide_the_next_calls_tags(self):
        # Hermes reads a block's outermost braces, and Kimi skips a call with
        # no id: either way the malformed call's tags must still count
        valid_hermes = hermes_call('{"name": "f", "arguments": {"b": 2}}')
        valid_kimi = (
            '<|tool_call_begin|>functions.f:1<|tool_call_argument_begin|>{"b": 2}<|tool_call_end|>'
        )
        for tool_format, text in (
            ("hermes", "<tool_call>garbage" + valid_hermes),
            ("kimi", "<|tool_call_begin|><|tool_call_argument_begin|>garbage" + valid_kimi),
        ):
            with self.subTest(tool_format=tool_format):
                self.assertEqual(len(parse_toolcalls(text, tool_format)), 1)
                with self.assertRaises(ValueError):
                    parse_toolcalls(text, tool_format, strict=True)

    def test_a_fenced_hermes_object_keeps_its_markup(self):
        # The parser takes the outermost braces of a block; markup in the
        # object they hold is still the tool's input
        text = hermes_call(
            '```json\n{"name": "Write", "arguments": {"content": "a <tool_call> b"}}\n```'
        )
        calls = parse_toolcalls(text, "hermes", strict=True)
        self.assertEqual(json.loads(calls[0].function.arguments), {"content": "a <tool_call> b"})

    def test_an_incomplete_tag_in_a_value_is_markup(self):
        # The parser can't read "<parameter=" with no name as a tag, so it
        # doesn't make the value look like one that ran on
        text = (
            "<tool_call>\n<function=Write>\n<parameter=content>\nliteral <parameter= and "
            "<tool_call>\n</parameter>\n</function>\n</tool_call>"
        )
        calls = parse_toolcalls(text, "qwen3_coder", strict=True)
        self.assertEqual(
            json.loads(calls[0].function.arguments),
            {"content": "literal <parameter= and <tool_call>"},
        )

    def test_a_value_holding_its_own_opening_tag_is_structure(self):
        # Such a value can't be told from one that ran on past an unfinished
        # one, so its tags count, and the call fails as malformed
        for tool_format, text in (
            (
                "qwen3_coder",
                "<tool_call>\n<function=Write>\n<parameter=content>\nx <parameter=y>\n"
                "</parameter>\n</function>\n</tool_call>",
            ),
            (
                "deepseek_v41",
                '<｜DSML｜ calls>\n<｜DSML｜ invoke name="Write">\n<｜DSML｜ parameter name="content" '
                'string="true">x <｜DSML｜ parameter name="y" string="true"> y</｜DSML｜ parameter>\n'
                "</｜DSML｜ invoke>\n</｜DSML｜ calls>",
            ),
        ):
            with self.subTest(tool_format=tool_format):
                with self.assertRaises(ValueError):
                    parse_toolcalls(text, tool_format, strict=True)


GEMMA_F = {
    "json": '<|tool_call>call:f{b:"y"}<tool_call|>',
    "custom": '<|tool_call>call:f{b:<|"|>y<|"|>}<tool_call|>',
}
GEMMA_OPEN = {"json": '"x', "custom": '<|"|>x'}


class GemmaArgumentTests(unittest.TestCase):
    """
    A string left open can't take a later call's tags out with it, in either
    form, and arguments that don't decode don't pass for a call with none.
    """

    def test_an_open_string_before_a_valid_call(self):
        for form, valid in GEMMA_F.items():
            for name, malformed in (
                ("no call", "<|tool_call>garbage " + GEMMA_OPEN[form]),
                ("unclosed call", "<|tool_call>call:g{a:" + GEMMA_OPEN[form]),
                ("closed call", "<|tool_call>call:g{a:" + GEMMA_OPEN[form] + "}<tool_call|>"),
            ):
                with self.subTest(form=form, malformed=name):
                    with self.assertRaises(ValueError):
                        parse_toolcalls(malformed + valid, "gemma4", strict=True)

    def test_arguments_that_dont_decode_are_rejected(self):
        # The lenient parser makes them {}, which a client would take for a
        # valid call with no arguments
        for args in ("content:", "a:1,", "a:tru"):
            with self.subTest(args=args):
                text = f"<|tool_call>call:Write{{{args}}}<tool_call|>"
                self.assertEqual(parse_toolcalls(text, "gemma4")[0].function.arguments, "{}")
                with self.assertRaisesRegex(ValueError, "do not decode"):
                    parse_toolcalls(text, "gemma4", strict=True)
        # A call with no arguments is still one
        calls = parse_toolcalls("<|tool_call>call:Write{}<tool_call|>", "gemma4", strict=True)
        self.assertEqual(calls[0].function.arguments, "{}")

    def test_closed_strings_still_parse(self):
        for text, args in (
            (GEMMA_F["json"] + GEMMA_F["custom"], [{"b": "y"}, {"b": "y"}]),
            (
                '<|tool_call>call:Write{content:<|"|>say "hi" now<|"|>,n:2}<tool_call|>',
                [{"content": 'say "hi" now', "n": 2}],
            ),
        ):
            with self.subTest(text=text):
                calls = parse_toolcalls(text, "gemma4", strict=True)
                self.assertEqual([json.loads(c.function.arguments) for c in calls], args)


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


# The wrapper around a group of calls (GLM writes each call on its own)
WRAPPERS = {"glm4_5": ("", ""), "hy3": ("<tool_calls:opensource>", "</tool_calls:opensource>")}


class UnmatchedArgumentTests(unittest.TestCase):
    """
    A GLM or Hunyuan call with a key and no value (or the reverse) is rejected
    strictly, but parses leniently with its name, so a malformed call to a tool
    a forced choice leaves out can be told apart and dropped.
    """

    CASES = {
        "glm4_5": (
            "<tool_call>{name}<arg_key>path</arg_key><arg_value>a</arg_value>{extra}</tool_call>",
            "<arg_key>content</arg_key>",
            "<arg_value>orphan</arg_value>",
        ),
        "hy3": (
            "<tool_call:opensource>{name}<tool_sep:opensource><arg_key:opensource>path"
            "</arg_key:opensource><arg_value:opensource>a</arg_value:opensource>{extra}"
            "</tool_call:opensource>",
            "<arg_key:opensource>content</arg_key:opensource>",
            "<arg_value:opensource>orphan</arg_value:opensource>",
        ),
    }

    def test_unmatched_keys_and_values(self):
        for tool_format, (template, key, value) in self.CASES.items():
            for extra in (key, value):
                with self.subTest(tool_format=tool_format, extra=extra):
                    bad = template.format(name="write", extra=extra)
                    with self.assertRaises(ValueError):
                        parse_toolcalls(bad, tool_format, strict=True)
                    lenient = parse_toolcalls(bad, tool_format)
                    self.assertEqual([c.function.name for c in lenient], ["write"])
                    self.assertEqual(json.loads(lenient[0].function.arguments), {"path": "a"})

                    good = template.format(name="read", extra="")
                    start, end = WRAPPERS[tool_format]
                    calls = parse_tool_run(start + good + bad + end, tool_format)
                    self.assertEqual(calls[0].function.name, "read")
                    self.assertEqual(calls[1].names, ["write"])


class MinimaxWhitespaceTests(unittest.TestCase):
    """The strict check counts MiniMax tags with the whitespace the parser allows."""

    def test_any_whitespace_after_the_tag_name(self):
        for space in (" ", "\t", "\n", "  "):
            with self.subTest(space=repr(space)):
                text = (
                    f'<minimax:tool_call>\n<invoke{space}name="read">\n'
                    f'<parameter{space}name="path">a</parameter>\n</invoke>\n</minimax:tool_call>'
                )
                calls = parse_toolcalls(text, "minimax_m2", strict=True)
                self.assertEqual([c.function.name for c in calls], ["read"])
                self.assertEqual(json.loads(calls[0].function.arguments), {"path": "a"})
