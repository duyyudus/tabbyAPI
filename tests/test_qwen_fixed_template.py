"""
templates/qwen3.8-fixed.jinja edge cases:

- FIX-7 takes reasoning written inline in an assistant message's content out
  of it, but only where the content opens with it (or closes it on a line of
  its own with no reasoning_content and no <think> before): content that quotes
  the tags keeps its text.
- With no user query, preserve_thinking false keeps every think block,
  including the first message's.
- Null tool call arguments and a null default_reasoning_effort are absent ones.
"""

import pathlib
import unittest

from common.templating import PromptTemplate

TEMPLATE = PromptTemplate(
    "qwen3.8-fixed",
    (pathlib.Path(__file__).parent.parent / "templates" / "qwen3.8-fixed.jinja").read_text(),
)

QUOTED = "Use it like this:\n```\n<think>\nplan\n</think>\n```\nDone."


async def render(messages, **template_vars):
    return await TEMPLATE.render(
        {"messages": messages, "add_generation_prompt": False, **template_vars}
    )


def assistant_turn(prompt):
    return prompt[prompt.index("<|im_start|>assistant") :]


class InlineThinkingTests(unittest.IsolatedAsyncioTestCase):
    async def test_quoted_tags_with_reasoning_content_keep_the_content(self):
        prompt = await render(
            [
                {"role": "user", "content": "How do I mark reasoning?"},
                {"role": "assistant", "content": QUOTED, "reasoning_content": "Explain it."},
            ]
        )
        turn = assistant_turn(prompt)
        self.assertIn("<think>\nExplain it.\n</think>\n\n", turn)
        self.assertIn(QUOTED, turn)

    async def test_quoted_tags_without_reasoning_content_stay_in_the_content(self):
        prompt = await render(
            [
                {"role": "user", "content": "How do I mark reasoning?"},
                {"role": "assistant", "content": QUOTED},
            ]
        )
        turn = assistant_turn(prompt)
        self.assertIn("<think>\n\n</think>\n\n" + QUOTED, turn)

    async def test_inline_reasoning_is_still_taken_out(self):
        for content in (
            "<think>\nLet me see.\n</think>\n\nThe answer.",
            # The opening tag came from the prompt prefix
            "Let me see.\n</think>\n\nThe answer.",
        ):
            with self.subTest(content=content):
                prompt = await render(
                    [
                        {"role": "user", "content": "Q?"},
                        {"role": "assistant", "content": content},
                    ]
                )
                turn = assistant_turn(prompt)
                self.assertIn("<think>\nLet me see.\n</think>\n\nThe answer.", turn)
                self.assertEqual(turn.count("<think>"), 1)

    async def test_an_echoed_think_block_gives_way_to_reasoning_content(self):
        prompt = await render(
            [
                {"role": "user", "content": "Q?"},
                {
                    "role": "assistant",
                    "content": "<think>\nold\n</think>\n\nThe answer.",
                    "reasoning_content": "new",
                },
            ]
        )
        turn = assistant_turn(prompt)
        self.assertIn("<think>\nnew\n</think>\n\nThe answer.", turn)
        self.assertNotIn("old", turn)


class NoUserQueryTests(unittest.IsolatedAsyncioTestCase):
    async def test_every_think_block_is_kept(self):
        messages = [
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "First thought.",
                "tool_calls": [{"function": {"name": "f", "arguments": {}}}],
            },
            {"role": "tool", "content": "ok"},
            {"role": "assistant", "content": "Done.", "reasoning_content": "Second thought."},
        ]
        prompt = await render(messages, preserve_thinking=False)
        self.assertIn("First thought.", prompt)
        self.assertIn("Second thought.", prompt)


class NullValueTests(unittest.IsolatedAsyncioTestCase):
    async def test_null_arguments_are_no_arguments(self):
        prompt = await render(
            [
                {"role": "user", "content": "Go."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"function": {"name": "f", "arguments": None}}],
                },
            ]
        )
        self.assertIn("<tool_call>\n<function=f>\n</function>\n</tool_call>", prompt)

    async def test_null_default_effort_is_the_default(self):
        messages = [{"role": "user", "content": "Hi"}]
        default = await render(messages, add_generation_prompt=True)
        nulled = await render(messages, add_generation_prompt=True, default_reasoning_effort=None)
        self.assertEqual(nulled, default)
        self.assertIn("Reasoning effort is set to xhigh", nulled)


if __name__ == "__main__":
    unittest.main()
