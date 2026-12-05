"""Images a vision preprocessor would refuse by shape are brought into range; image
errors are client errors. No model weights or GPU required."""

import base64
import io
import math
import unittest
from types import SimpleNamespace

from fastapi import HTTPException
from PIL import Image

from backends.exllamav3 import vision
from backends.exllamav3.vision import (
    MAX_FITTED_PIXELS,
    MAX_IMAGE_ASPECT,
    MAX_PADDED_LONG_SIDE,
    MIN_IMAGE_SIDE,
    fit_image,
)
from common.image_util import get_image


def data_url(image, fmt="PNG"):
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buffer.getvalue()).decode()


class FitImageTests(unittest.TestCase):
    def test_images_in_range_are_untouched(self):
        for size in ((64, 64), (640, 480), (64, 6400), (1920, 1080)):
            with self.subTest(size=size):
                image = Image.new("RGB", size, "red")
                self.assertIs(fit_image(image), image)

    def test_small_images_are_enlarged_keeping_their_shape(self):
        for size, expected in (((1, 1), (64, 64)), ((16, 16), (64, 64)), ((16, 32), (64, 128))):
            with self.subTest(size=size):
                fitted = fit_image(Image.new("RGB", size, (220, 30, 30)))
                self.assertEqual(fitted.size, expected)
                self.assertEqual(
                    fitted.getpixel((fitted.width // 2, fitted.height // 2)), (220, 30, 30)
                )

    def test_thin_images_are_widened_then_enlarged(self):
        for size in ((800, 1), (1, 800), (6000, 50)):
            with self.subTest(size=size):
                fitted = fit_image(Image.new("RGB", size, "black"))
                short, long = min(fitted.size), max(fitted.size)
                self.assertGreaterEqual(short, MIN_IMAGE_SIDE)
                self.assertLessEqual(long, short * MAX_IMAGE_ASPECT)
                # The image sits on white margins, its pixels kept exact
                colours = {colour for _, colour in fitted.getcolors()}
                self.assertEqual(colours, {(0, 0, 0), (255, 255, 255)})
                self.assertEqual(fitted.getpixel((0, 0)), (255, 255, 255))

    def test_extreme_thin_images_are_shrunk_before_padding(self):
        # Unchecked, a 1 x 1,000,000 strip would be padded to a 30 GB canvas
        for size in ((1_000_000, 1), (3, 400_000)):
            with self.subTest(size=size):
                fitted = fit_image(Image.new("RGB", size, "black"))
                short, long = min(fitted.size), max(fitted.size)
                self.assertLessEqual(fitted.width * fitted.height, MAX_FITTED_PIXELS)
                self.assertEqual(long, MAX_PADDED_LONG_SIDE)
                self.assertGreaterEqual(short, MIN_IMAGE_SIDE)
                self.assertLessEqual(long, short * MAX_IMAGE_ASPECT)
                # Orientation kept
                self.assertEqual(fitted.width > fitted.height, size[0] > size[1])
                self.assertIn((0, 0, 0), {colour for _, colour in fitted.getcolors()})

    def test_padded_long_side_is_the_largest_that_fits(self):
        def padded(long):
            return long * math.ceil(long / MAX_IMAGE_ASPECT)

        self.assertLessEqual(padded(MAX_PADDED_LONG_SIDE), MAX_FITTED_PIXELS)
        self.assertGreater(padded(MAX_PADDED_LONG_SIDE + 1), MAX_FITTED_PIXELS)
        # Below the limit, thin images are padded at full size as before
        fitted = fit_image(Image.new("RGB", (MAX_PADDED_LONG_SIDE, 1), "black"))
        self.assertEqual(fitted.width, MAX_PADDED_LONG_SIDE)

    def test_transparency_becomes_white(self):
        icon = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
        icon.putpixel((8, 8), (0, 0, 255, 255))
        fitted = fit_image(icon)
        self.assertEqual(fitted.mode, "RGB")
        self.assertEqual(fitted.getpixel((0, 0)), (255, 255, 255))
        palette = Image.new("P", (8, 8))
        self.assertEqual(fit_image(palette).mode, "RGB")


class ImageErrorTests(unittest.IsolatedAsyncioTestCase):
    def container(self, error=None):
        seen = []

        def get_image_embeddings(tokenizer, image, text_alias):
            seen.append(image.size)
            if error:
                raise error
            return SimpleNamespace(embeddings=None, mm_length=1, text_alias="<img>", metadata={})

        return SimpleNamespace(
            tokenizer=None, vision_model=SimpleNamespace(get_image_embeddings=get_image_embeddings)
        ), seen

    async def asyncSetUp(self):
        vision.image_embedding_cache.clear()

    async def test_tiny_image_reaches_the_model_enlarged(self):
        container, seen = self.container()
        await vision.get_image_embedding_exl3(container, data_url(Image.new("RGB", (16, 16))))
        self.assertEqual(seen, [(64, 64)])

    async def test_refused_image_is_a_400(self):
        container, _ = self.container(ValueError("absolute aspect ratio must be smaller than 200"))
        with self.assertRaises(HTTPException) as raised:
            await vision.get_image_embedding_exl3(container, data_url(Image.new("RGB", (99, 98))))
        self.assertEqual(raised.exception.status_code, 400)
        self.assertIn("aspect ratio", raised.exception.detail)

    async def test_unreadable_input_is_a_400(self):
        for url in (
            "data:image/png;base64,AAA",  # bad padding
            "data:image/png;base64," + base64.b64encode(b"not an image").decode(),
        ):
            with self.subTest(url=url), self.assertRaises(HTTPException) as raised:
                await get_image(url)
            self.assertEqual(raised.exception.status_code, 400)
            self.assertNotIn("object at 0x", raised.exception.detail)
