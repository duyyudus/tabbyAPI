"""
Fetching an image from a URL: only from public addresses (redirects included),
within a time and size limit, with every failure a 400 rather than a 500.

A local aiohttp server stands in for image hosts, with the address check
patched to allow it (127.0.0.1) alone.
"""

import asyncio
import base64
import gzip
import io
import ipaddress
import struct
import unittest
import zlib
from unittest.mock import PropertyMock, patch

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer
from fastapi import HTTPException
from PIL import Image

from common import image_util
from common.image_util import MAX_FETCH_BYTES, MAX_REDIRECTS, address_allowed, get_image
from common.tabby_config import config


def png_bytes(size=(64, 64), color="red"):
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, "PNG")
    return buffer.getvalue()


def png_claiming(width, height):
    """A PNG whose header claims the given size, with almost no pixel data."""

    def chunk(kind, data):
        crc = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(b""))
        + chunk(b"IEND", b"")
    )


class AddressPolicyTests(unittest.TestCase):
    BLOCKED = [
        "127.0.0.1",
        "127.8.9.10",
        "10.1.2.3",
        "172.16.0.1",
        "192.168.1.20",
        "169.254.169.254",  # cloud metadata
        "100.64.0.1",  # shared (CGNAT)
        "0.0.0.0",
        "224.0.0.1",
        "::1",
        "fe80::1%eth0",
        "fd00::1",
        "fec0::1",  # site-local, which Python also calls global
        # Private only since Python 3.10.15
        "192.0.0.170",
        "64:ff9b:1::a00:1",  # NAT64 for local use
        "2002:5db8:d822::1",  # 6to4, here of a public address
        "::ffff:127.0.0.1",
        "::ffff:169.254.169.254",
        # Transition addresses that carry a local IPv4 address
        "::127.0.0.1",
        "64:ff9b::7f00:1",
        "64:ff9b::a9fe:a9fe",
        "2002:7f00:1::1",
        "2002:a9fe:a9fe::1",
        # SIIT IPv4-translated (RFC 2765), which Python counts as global
        "::ffff:0:127.0.0.1",
        "::ffff:0:a9fe:a9fe",
        "::ffff:0:a00:1",
        "not an address",
    ]
    ALLOWED = [
        "93.184.216.34",
        "1.1.1.1",
        "2606:4700:4700::1111",
        "64:ff9b::5db8:d822",
        "::ffff:0:5db8:d822",
    ]

    def test_only_public_addresses(self):
        for address in self.BLOCKED:
            with self.subTest(address=address):
                self.assertFalse(address_allowed(address))
        for address in self.ALLOWED:
            with self.subTest(address=address):
                self.assertTrue(address_allowed(address))

    def test_policy_holds_where_python_calls_them_global(self):
        # As Python before 3.10.15 did for these ranges
        with (
            patch.object(ipaddress.IPv4Address, "is_global", PropertyMock(return_value=True)),
            patch.object(ipaddress.IPv6Address, "is_global", PropertyMock(return_value=True)),
        ):
            for address in ("192.0.0.170", "64:ff9b:1::a00:1", "2002:5db8:d822::1", "fec0::1"):
                with self.subTest(address=address):
                    self.assertFalse(address_allowed(address))
            self.assertTrue(address_allowed("93.184.216.34"))

    def test_setting_allows_private_addresses(self):
        with patch.object(config.network, "allow_private_fetch_requests", True):
            for address in self.BLOCKED[:-1]:
                with self.subTest(address=address):
                    self.assertTrue(address_allowed(address))


class FetchErrorMixin:
    async def fetch_error(self, url):
        with self.assertRaises(HTTPException) as raised:
            await get_image(url)
        self.assertEqual(raised.exception.status_code, 400)
        return raised.exception.detail


class BlockedTargetTests(FetchErrorMixin, unittest.IsolatedAsyncioTestCase):
    """Refused before any connection is made."""

    async def test_local_and_private_addresses_are_refused(self):
        for url in (
            "http://127.0.0.1:9/x.png",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.1.2.3/x.png",
            "http://[::1]:9/x.png",
            "http://[::ffff:127.0.0.1]:9/x.png",
            "http://[::127.0.0.1]:9/x.png",
            "http://[::]:9/x.png",
            # Names are checked by what they resolve to
            "http://localhost:9/x.png",
            "http://LOCALHOST.:9/x.png",
        ):
            with self.subTest(url=url):
                self.assertIn("local or private", await self.fetch_error(url))

    async def test_numeric_spellings_never_reach_a_connection(self):
        # Refused by the URL parser or by the numeric host check, whichever sees
        # them first, so a connector that skips the resolver never gets them
        spellings = (
            "2130706433",
            "017700000001",
            "0177.0.0.1",
            "127.1",
            "0",
            "0x7f000001",
            "0x7f.1",
            "0x7f.0.0.1",
            "127.000.000.001",
            "127.0.0.1.",
        )
        with patch.object(aiohttp.ClientSession, "get", side_effect=AssertionError("connected")):
            for host in spellings:
                with self.subTest(host=host):
                    detail = await self.fetch_error(f"http://{host}:9/x.png")
                    self.assertTrue("standard form" in detail or "not valid" in detail, detail)

    def test_numeric_host_pattern(self):
        for host in ("2130706433", "0x7f.1", "0X7F.0.0.1", "127.1", "127.0.0.1.", "0"):
            with self.subTest(host=host):
                self.assertTrue(image_util._NUMERIC_HOST.match(host))
        for host in ("0xdeadbeef.com", "1password.com", "123.example", "a1.b2", "localhost"):
            with self.subTest(host=host):
                self.assertFalse(image_util._NUMERIC_HOST.match(host))

    async def test_other_schemes_are_refused(self):
        for url in ("file:///etc/passwd", "ftp://example.com/x.png", "gopher://x/", "http://"):
            with self.subTest(url=url):
                self.assertIn("HTTP(S)", await self.fetch_error(url))

    async def test_disabled_fetching_still_wins(self):
        with patch.object(config.network, "disable_fetch_requests", True):
            self.assertIn("disabled", await self.fetch_error("https://example.com/x.png"))


class ServerTests(FetchErrorMixin, unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.agents = []

        async def image(request):
            self.agents.append(request.headers.get("User-Agent"))
            return web.Response(body=png_bytes(), content_type="image/png")

        async def big(request):
            return web.Response(body=b"\0" * (MAX_FETCH_BYTES + 1), content_type="image/png")

        async def endless(request):
            response = web.StreamResponse()
            await response.prepare(request)
            for _ in range(MAX_FETCH_BYTES // 65536 + 10):
                await response.write(b"\0" * 65536)
            return response

        async def bomb(request):
            body = gzip.compress(b"\0" * (MAX_FETCH_BYTES * 2))
            return web.Response(body=body, headers={"Content-Encoding": "gzip"})

        async def slow(request):
            await asyncio.sleep(2)
            return web.Response(body=png_bytes())

        def redirect_to(location):
            async def handler(request):
                raise web.HTTPFound(location)

            return handler

        async def protected(request):
            expected = "Basic " + base64.b64encode(b"user:pw").decode()
            if request.headers.get("Authorization") != expected:
                raise web.HTTPUnauthorized()
            return web.Response(body=png_bytes(), content_type="image/png")

        async def to_protected_elsewhere(request):
            # The same server under another name: another origin
            raise web.HTTPFound(f"http://localhost:{request.url.port}/protected")

        async def elsewhere_and_back(request):
            raise web.HTTPFound(f"http://localhost:{request.url.port}/back-to-protected")

        async def back_to_protected(request):
            raise web.HTTPFound(f"http://127.0.0.1:{request.url.port}/protected")

        async def hop(request):
            # A slow chain of redirects, each well within the deadline alone
            await asyncio.sleep(0.15)
            n = int(request.match_info["n"])
            raise web.HTTPFound(f"/hop/{n - 1}" if n else "/img.png")

        app = web.Application()
        app.router.add_get("/img.png", image)
        app.router.add_get("/big", big)
        app.router.add_get("/endless", endless)
        app.router.add_get("/bomb", bomb)
        app.router.add_get("/slow", slow)
        app.router.add_get("/redirect", redirect_to("/img.png"))
        app.router.add_get("/loop", redirect_to("/loop"))
        app.router.add_get("/to-metadata", redirect_to("http://169.254.169.254/latest/"))
        app.router.add_get("/to-ftp", redirect_to("ftp://example.com/x.png"))
        app.router.add_get("/protected", protected)
        app.router.add_get("/to-protected", redirect_to("/protected"))
        app.router.add_get("/to-protected-elsewhere", to_protected_elsewhere)
        app.router.add_get("/elsewhere-and-back", elsewhere_and_back)
        app.router.add_get("/back-to-protected", back_to_protected)
        app.router.add_get("/hop/{n}", hop)
        self.server = TestServer(app, host="127.0.0.1")
        await self.server.start_server()

        # The local server stands in for a public host
        self.policy = patch.object(
            image_util, "address_allowed", lambda address: address == "127.0.0.1"
        )
        self.policy.start()

    async def asyncTearDown(self):
        self.policy.stop()
        await self.server.close()

    def url(self, path):
        return str(self.server.make_url(path))

    async def test_image_is_fetched(self):
        image = await get_image(self.url("/img.png"))
        self.assertEqual(image.size, (64, 64))
        # A named agent: some hosts refuse the HTTP library's default
        self.assertEqual(self.agents, [image_util.USER_AGENT])

    async def test_redirect_is_followed(self):
        image = await get_image(self.url("/redirect"))
        self.assertEqual(image.size, (64, 64))

    async def test_redirect_to_a_private_address_is_refused(self):
        self.assertIn("local or private", await self.fetch_error(self.url("/to-metadata")))

    async def test_redirect_to_another_scheme_is_refused(self):
        self.assertIn("HTTP(S)", await self.fetch_error(self.url("/to-ftp")))

    async def test_redirects_are_limited(self):
        self.assertIn(
            f"more than {MAX_REDIRECTS} redirects", await self.fetch_error(self.url("/loop"))
        )

    async def test_size_is_limited(self):
        # Declared, streamed without a length, and expanding from gzip
        for path in ("/big", "/endless", "/bomb"):
            with self.subTest(path=path):
                self.assertIn("20 MB limit", await self.fetch_error(self.url(path)))

    async def test_time_is_limited(self):
        with patch.object(image_util, "FETCH_SECONDS", 0.3):
            self.assertIn("did not finish within", await self.fetch_error(self.url("/slow")))

    async def test_one_deadline_covers_every_redirect(self):
        with patch.object(image_util, "FETCH_SECONDS", 0.5):
            # Two hops fit, five don't, though each takes a third of the time
            self.assertEqual((await get_image(self.url("/hop/1"))).size, (64, 64))
            self.assertIn("did not finish within", await self.fetch_error(self.url("/hop/4")))

    def credentialed(self, path, query="?sig=topsecret#frag"):
        url = self.url(path)
        return url.replace("http://", "http://user:pw@") + query

    async def test_credentials_go_to_the_same_origin_only(self):
        image = await get_image(self.credentialed("/protected", ""))
        self.assertEqual(image.size, (64, 64))
        image = await get_image(self.credentialed("/to-protected", ""))
        self.assertEqual(image.size, (64, 64))
        self.assertIn(
            "HTTP 401", await self.fetch_error(self.credentialed("/to-protected-elsewhere", ""))
        )

    async def test_credentials_stay_dropped_after_leaving_the_origin(self):
        # Away to another origin and back: they were dropped at the first hop away
        detail = await self.fetch_error(self.credentialed("/elsewhere-and-back", ""))
        self.assertIn("HTTP 401", detail)

    async def test_resolver_is_closed(self):
        closed = []
        original = image_util._AllowedAddressResolver.close

        async def close(resolver):
            closed.append(resolver)
            await original(resolver)

        with patch.object(image_util._AllowedAddressResolver, "close", close):
            await get_image(self.url("/img.png"))
            await self.fetch_error(self.url("/missing"))
            await self.fetch_error(self.url("/to-metadata"))
        self.assertEqual(len(closed), 3)

    async def test_messages_and_logs_leave_out_secrets(self):
        logged = []
        original = image_util.handle_request_error

        def capture(message, **kwargs):
            logged.append(message)
            return original(message, **kwargs)

        port = self.server.port
        with patch.object(image_util, "handle_request_error", capture):
            details = [await self.fetch_error(self.credentialed("/missing"))]
            details.append(await self.fetch_error("http://user:pw@[::1/x.png?sig=topsecret"))
            await self.server.close()
            details.append(
                await self.fetch_error(f"http://user:pw@127.0.0.1:{port}/img.png?sig=topsecret")
            )
        self.assertIn(f"127.0.0.1:{port}/missing", details[0])
        self.assertIn("the given URL", details[1])
        self.assertIn("the connection failed", details[2])
        for text in details + logged:
            for secret in ("pw@", "user:", "topsecret", "frag"):
                self.assertNotIn(secret, text)

    async def test_http_errors_are_400s(self):
        self.assertIn("HTTP 404", await self.fetch_error(self.url("/missing")))

    async def test_unreachable_host_is_a_400(self):
        port = self.server.port
        await self.server.close()
        detail = await self.fetch_error(f"http://127.0.0.1:{port}/img.png")
        self.assertIn("Failed to fetch image", detail)


class OversizedImageTests(FetchErrorMixin, unittest.IsolatedAsyncioTestCase):
    async def test_image_over_the_pixel_limit_is_a_400(self):
        url = "data:image/png;base64," + base64.b64encode(png_claiming(20000, 20000)).decode()
        detail = await self.fetch_error(url)
        self.assertIn("exceeds limit", detail)
        self.assertNotIn("DOS", detail)


class DataUrlTests(FetchErrorMixin, unittest.IsolatedAsyncioTestCase):
    async def test_data_url_forms(self):
        encoded = base64.b64encode(png_bytes((8, 8))).decode()
        wrapped = "\n".join(encoded[i : i + 76] for i in range(0, len(encoded), 76))
        for url in (
            "data:image/png;base64," + encoded,
            # Wrapped as MIME encoders write it (base64.encodebytes)
            "data:image/png;base64," + wrapped + "\n",
            "data:image/png;base64," + encoded.replace("A", "A\r\n", 3),
            # Subtypes with dashes, dots and pluses, and parameters
            "data:image/x-png;base64," + encoded,
            "data:image/vnd.microsoft.icon;base64," + encoded,
            "data:image/svg+xml;base64," + encoded,
            "data:image/png;name=a.png;base64," + encoded,
            # Media types and the scheme are case-insensitive
            "DATA:IMAGE/PNG;BASE64," + encoded,
        ):
            with self.subTest(url=url[:40]):
                self.assertEqual((await get_image(url)).size, (8, 8))

    async def test_bad_data_urls(self):
        for url in (
            "data:image/png," + base64.b64encode(png_bytes()).decode(),  # not base64
            "data:image/;base64,eA==",
        ):
            with self.subTest(url=url[:40]):
                detail = await self.fetch_error(url)
                self.assertIn("base64 image", detail)
        # Characters outside the alphabet are dropped, leaving nothing to read
        detail = await self.fetch_error("data:image/png;base64,***")
        self.assertIn("not a supported image format", detail)


if __name__ == "__main__":
    unittest.main()
