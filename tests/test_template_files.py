"""
Templates are loaded by name from the templates folder, with or without the
.jinja extension. A dot in the name is part of it: "qwen3.8-fixed" used to be
read as "qwen3" with the suffix ".8-fixed" swapped for ".jinja", so the fixed
template failed to load and the model's own was used instead.
"""

import pathlib
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from fastapi import FastAPI

from common import model
from common.auth import check_admin_key
from endpoints.core.router import router as core_router

from common.templating import PromptTemplate, TemplateLoadError

REPO = pathlib.Path(__file__).parent.parent


class TemplateFileTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_dot_in_the_name_is_part_of_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = pathlib.Path(tmp)
            (folder / "model3.8-fixed.jinja").write_text("fixed", encoding="utf8")
            (folder / "model3.jinja").write_text("other", encoding="utf8")
            for name in ("model3.8-fixed", "model3.8-fixed.jinja"):
                with self.subTest(name=name):
                    template = await PromptTemplate.from_file(folder / name)
                    self.assertEqual(template.name, "model3.8-fixed")
                    self.assertEqual(template.raw_template, "fixed")

    async def test_a_missing_template_names_itself(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(TemplateLoadError, '"missing.v2"'):
                await PromptTemplate.from_file(pathlib.Path(tmp) / "missing.v2")

    async def test_the_shipped_qwen_template_loads_by_name(self):
        template = await PromptTemplate.from_file(REPO / "templates" / "qwen3.8-fixed")
        self.assertEqual(template.name, "qwen3.8-fixed")


class TemplateSwitchTests(unittest.IsolatedAsyncioTestCase):
    """POST /v1/template/switch: a template that isn't there is a 400, not a 500."""

    async def switch(self, name):
        app = FastAPI()
        app.include_router(core_router)

        async def no_auth():
            pass

        app.dependency_overrides[check_admin_key] = no_auth
        container = SimpleNamespace(loaded=True, prompt_template=None)
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        with patch.object(model, "container", container):
            async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
                response = await client.post(
                    "/v1/template/switch", json={"prompt_template_name": name}
                )
        return response, container

    async def test_a_missing_template_is_a_400(self):
        response, container = await self.switch("no-such-template")
        self.assertEqual(response.status_code, 400, response.text)
        self.assertIsNone(container.prompt_template)

    async def test_a_shipped_template_switches(self):
        response, container = await self.switch("qwen3.8-fixed")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(container.prompt_template.name, "qwen3.8-fixed")


if __name__ == "__main__":
    unittest.main()
