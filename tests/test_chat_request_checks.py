"""
Small request and response contract fixes from the chat completions review:

- Response ids follow the OpenAI prefixes: chatcmpl- for chat completions,
  cmpl- for text completions, streamed or not.
- A message part without the field its type names is a request error, not a
  500 from the prompt builder, and the OpenAPI schema says so.
- An image sent to a model without vision is replaced by a note, as in the
  Messages API, instead of being dropped so the model answers as if it saw
  none.

The backend container is mocked, as in the other chat completion tests.
"""

import asyncio
import json
import pathlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from pydantic import ValidationError

from endpoints.OAI.router import router
from endpoints.OAI.types.chat_completion import ChatCompletionRequest
from endpoints.OAI.types.completion import CompletionRequest
from endpoints.OAI.utils import chat_completion as cc
from endpoints.OAI.utils import completion as oai_completion
from test_chat_completion_finish import (
    FakeDisconnectHandler,
    complete,
    http_request,
    make_mc,
    make_request,
    stream_chunks,
)

IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}


def chat(content):
    return ChatCompletionRequest(messages=[{"role": "user", "content": content}])


async def completion_chunks(mc, data):
    async def collect():
        out = []
        async for item in oai_completion.stream_generate_completion(
            "PROMPT", data, http_request(), pathlib.Path("m"), FakeDisconnectHandler()
        ):
            out.append(item if item == "[DONE]" else json.loads(item))
        return out

    with patch.object(oai_completion, "model") as mocked:
        mocked.container = mc
        return await asyncio.wait_for(collect(), 3.0)


class ResponseIdTests(unittest.IsolatedAsyncioTestCase):
    async def test_chat_completions_are_chatcmpl(self):
        response = await complete(make_mc(["Hello"]), make_request())
        self.assertTrue(response.id.startswith("chatcmpl-"), response.id)

        options = {"stream": True, "stream_options": {"include_usage": True}}
        chunks = await stream_chunks(make_mc(["Hello"]), make_request(**options))
        ids = {c["id"] for c in chunks if c != "[DONE]"}
        self.assertEqual(len(ids), 1)
        self.assertTrue(ids.pop().startswith("chatcmpl-"))

    async def test_text_completions_are_cmpl(self):
        with patch.object(oai_completion, "model") as mocked:
            mocked.container = make_mc(["Hello"])
            response = await oai_completion.generate_completion(
                "PROMPT",
                CompletionRequest(prompt="PROMPT"),
                http_request(),
                pathlib.Path("m"),
                FakeDisconnectHandler(),
            )
        self.assertTrue(response.id.startswith("cmpl-"), response.id)

        data = CompletionRequest(
            prompt="PROMPT", stream=True, stream_options={"include_usage": True}
        )
        chunks = await completion_chunks(make_mc(["Hello"]), data)
        payloads = [c for c in chunks if c != "[DONE]"]
        # Text chunks and the usage chunk
        self.assertTrue(any(c.get("usage") for c in payloads))
        for chunk in payloads:
            self.assertTrue(chunk["id"].startswith("cmpl-"), chunk["id"])


class MessagePartTests(unittest.TestCase):
    def test_part_without_its_field_is_rejected(self):
        for part in (
            {"type": "text"},
            {"type": "text", "text": None},
            {"type": "image_url"},
            {"type": "image_url", "image_url": None},
            # The type defaults to text
            {"image_url": {"url": "https://example.com/a.png"}},
        ):
            with self.subTest(part=part):
                with self.assertRaises(ValidationError):
                    chat([part])

    def test_complete_parts_are_accepted(self):
        request = chat([{"type": "text", "text": ""}, {"text": "hi"}, IMAGE])
        self.assertEqual(
            [p.type for p in request.messages[0].content], ["text", "text", "image_url"]
        )

    def test_schema_says_which_field_each_part_requires(self):
        # Clients built from the OpenAPI schema can't make a part the server rejects
        app = FastAPI()
        app.include_router(router)
        schemas = app.openapi()["components"]["schemas"]
        content = schemas["ChatCompletionMessage"]["properties"]["content"]
        parts = next(option["items"] for option in content["anyOf"] if "items" in option)
        refs = sorted(option["$ref"].rsplit("/", 1)[-1] for option in parts["anyOf"])
        self.assertEqual(refs, ["ChatCompletionImagePart", "ChatCompletionTextPart"])

        text = schemas["ChatCompletionTextPart"]
        self.assertEqual(text["required"], ["text"])
        self.assertEqual(text["properties"]["text"], {"type": "string", "title": "Text"})
        self.assertEqual(text["properties"]["type"]["default"], "text")

        image = schemas["ChatCompletionImagePart"]
        self.assertEqual(sorted(image["required"]), ["image_url", "type"])
        self.assertNotIn("anyOf", image["properties"]["image_url"])


class ImageWithoutVisionTests(unittest.IsolatedAsyncioTestCase):
    async def rendered(self, request):
        """The messages the template gets, and the warning and debug logs."""

        rendered = {}

        async def render(template_vars):
            rendered["messages"] = template_vars["messages"]
            return "PROMPT"

        container = SimpleNamespace(
            use_vision=False,
            get_special_tokens=lambda: {},
            prompt_template=SimpleNamespace(render=render),
        )
        with (
            patch.object(cc, "model") as mocked,
            patch.object(cc.xlogger, "warning") as warning,
            patch.object(cc.xlogger, "debug") as debug,
        ):
            mocked.container = container
            await cc.format_messages_with_template(request.messages)
        return [m["content"] for m in rendered["messages"]], warning, debug

    async def test_image_is_replaced_by_a_note(self):
        request = chat([{"type": "text", "text": "what is this? "}, IMAGE])
        contents, warning, _ = await self.rendered(request)
        self.assertEqual(contents, ["what is this? " + cc.IMAGE_OMITTED])
        self.assertIn("placeholders", warning.call_args.args[0])

    async def test_images_in_replayed_history_log_quietly(self):
        request = ChatCompletionRequest(
            messages=[
                {"role": "user", "content": [IMAGE]},
                {"role": "assistant", "content": "I can't see it."},
                {"role": "user", "content": "ok"},
            ]
        )
        contents, warning, debug = await self.rendered(request)
        self.assertEqual(contents, [cc.IMAGE_OMITTED, "I can't see it.", "ok"])
        self.assertFalse(warning.called)
        self.assertTrue(any("placeholders" in call.args[0] for call in debug.call_args_list))


if __name__ == "__main__":
    unittest.main()
