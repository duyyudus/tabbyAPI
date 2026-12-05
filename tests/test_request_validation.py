"""
Sampler settings that contradict each other (min_tokens over max_tokens,
min_temp over max_temp) are a request error, a 422, not a 500: the validator
raised pydantic's ValidationError with a message, which is a TypeError.
"""

import asyncio
import unittest

import httpx
import pytest
from pydantic import ValidationError

from fastapi import FastAPI

from common.auth import check_api_key
from endpoints.OAI.router import router
from endpoints.OAI.types.chat_completion import ChatCompletionRequest


def make_app():
    app = FastAPI()
    app.include_router(router)

    async def no_auth():
        pass

    app.dependency_overrides[check_api_key] = no_auth
    return app


MESSAGES = [{"role": "user", "content": "hi"}]


class ContradictorySettingsTests(unittest.TestCase):
    def test_model_validation_names_the_settings(self):
        for fields, name in (
            ({"min_tokens": 10, "max_tokens": 5}, "min_tokens"),
            ({"min_temp": 2.0, "max_temp": 1.0}, "min_temp"),
        ):
            with self.subTest(fields=fields):
                with pytest.raises(ValidationError, match=name):
                    ChatCompletionRequest(messages=MESSAGES, **fields)

    def test_consistent_settings_pass(self):
        ChatCompletionRequest(
            messages=MESSAGES, min_tokens=5, max_tokens=10, min_temp=0.5, max_temp=1.0
        )

    def test_the_api_answers_422(self):
        async def post(fields):
            transport = httpx.ASGITransport(app=make_app(), raise_app_exceptions=False)
            async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
                return await client.post(
                    "/v1/chat/completions", json={"messages": MESSAGES, **fields}
                )

        for fields in ({"min_tokens": 10, "max_tokens": 5}, {"min_temp": 2, "max_temp": 1}):
            with self.subTest(fields=fields):
                response = asyncio.run(post(fields))
                self.assertEqual(response.status_code, 422, response.text)


if __name__ == "__main__":
    unittest.main()
