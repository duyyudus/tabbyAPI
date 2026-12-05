"""
Templates are loaded by name from the templates folder, with or without the
.jinja extension. A dot in the name is part of it: "qwen3.8-fixed" used to be
read as "qwen3" with the suffix ".8-fixed" swapped for ".jinja", so the fixed
template failed to load and the model's own was used instead.
"""

import pathlib
import tempfile
import unittest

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


if __name__ == "__main__":
    unittest.main()
