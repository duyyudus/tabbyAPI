"""
A top-level null in a request is an omitted field, as in the OpenAI API: it
takes the field's default. Clients send null for options they leave unset;
before, a null response_format, chat_template_kwargs, n, logprobs or
temperature failed the request, and a null add_generation_prompt silently
dropped the generation prompt.
"""

import unittest
from types import SimpleNamespace

from common.sampling import BaseSamplerRequest
from endpoints.OAI.types.chat_completion import ChatCompletionRequest
from endpoints.OAI.types.completion import CompletionRequest
from endpoints.OAI.utils.chat_completion import resolve_template_vars

MESSAGES = [{"role": "user", "content": "hi"}]

NULLABLE = [
    "response_format",
    "n",
    "logprobs",
    "top_logprobs",
    "add_generation_prompt",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "max_tokens",
    "stop",
    "presence_penalty",
    "frequency_penalty",
    "logit_bias",
    "banned_strings",
    "stream",
    "stream_options",
    "continue_final_message",
]


class NullRequestFieldTests(unittest.TestCase):
    def test_null_fields_take_their_defaults(self):
        default = ChatCompletionRequest(messages=MESSAGES)

        for field in NULLABLE:
            with self.subTest(field=field):
                request = ChatCompletionRequest(messages=MESSAGES, **{field: None})
                self.assertEqual(getattr(request, field), getattr(default, field))

    def test_values_the_request_flow_relies_on(self):
        request = ChatCompletionRequest(
            messages=MESSAGES,
            response_format=None,
            n=None,
            logprobs=None,
            add_generation_prompt=None,
        )

        self.assertEqual(request.response_format.type, "text")
        self.assertEqual(request.n, 1)
        self.assertEqual(request.logprobs, 0)
        self.assertIs(request.add_generation_prompt, True)

    def test_null_template_vars_under_either_name(self):
        container = SimpleNamespace(template_vars_default={}, template_vars_force={})

        for name in ("template_vars", "chat_template_kwargs"):
            with self.subTest(name=name):
                request = ChatCompletionRequest(messages=MESSAGES, **{name: None})
                self.assertEqual(request.template_vars, {})
                self.assertEqual(resolve_template_vars(request, container), {})

    def test_null_is_not_counted_as_sent(self):
        request = ChatCompletionRequest(messages=MESSAGES, stop=None)

        self.assertNotIn("stop", request.model_fields_set)
        self.assertNotEqual(request.param_source("stop"), "req")

    def test_nested_nulls_are_values(self):
        request = ChatCompletionRequest(
            messages=[
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": None, "tool_calls": None},
            ],
            stream_options={"include_usage": None},
        )

        self.assertIsNone(request.messages[1].content)
        self.assertIsNone(request.stream_options.include_usage)

    def test_completion_request_too(self):
        request = CompletionRequest(prompt="hi", n=None, response_format=None)

        self.assertEqual(request.n, 1)
        self.assertEqual(request.response_format.type, "text")

    def test_reasoning_phase_copy_keeps_none(self):
        # Built internally from a request's values, where None is a value
        copy = BaseSamplerRequest.model_validate(
            {"temperature": None}, context={"reasoning_phase": True}
        )

        self.assertIsNone(copy.temperature)


if __name__ == "__main__":
    unittest.main()
