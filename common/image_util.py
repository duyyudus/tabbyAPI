import asyncio
import base64
import io
import ipaddress
import re
import socket

import aiohttp
from aiohttp.abc import AbstractResolver
from fastapi import HTTPException
from PIL import Image, UnidentifiedImageError
from yarl import URL

from common.networking import (
    handle_request_error,
)
from common.tabby_config import config

# Limits on fetching an image from a URL. The size is the web UI's upload limit
MAX_FETCH_BYTES = 20 * 1024 * 1024
# One deadline for the whole fetch, redirects and body included; each
# connection attempt has its own shorter limit
FETCH_SECONDS = 30
CONNECT_TIMEOUT = aiohttp.ClientTimeout(total=None, connect=10)
MAX_REDIRECTS = 5
REDIRECT_STATUSES = (301, 302, 303, 307, 308)
# Some hosts (Wikimedia among them) refuse the HTTP library's default agent
USER_AGENT = "TabbyAPI (+https://github.com/theroyallab/tabbyAPI)"


def _request_error(message: str) -> HTTPException:
    return HTTPException(400, handle_request_error(message, exc_info=False).error.message)


def address_allowed(address: str) -> bool:
    """
    Whether an image may be fetched from this IP address: a public one, unless
    network.allow_private_fetch_requests is on. Loopback, private, link-local
    (cloud metadata services), shared, reserved and multicast addresses reach
    services only the server can see, which a client must not get it to call.
    """

    if config.network.allow_private_fetch_requests:
        return True

    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0])  # without an IPv6 zone
    except ValueError:
        return False
    candidates = [ip]
    if isinstance(ip, ipaddress.IPv6Address):
        embedded = _embedded_ipv4(ip)
        if embedded is not None:
            candidates.append(embedded)
    # Python counts deprecated IPv6 site-local addresses (fec0::/10) as global
    return all(
        c.is_global
        and not c.is_multicast
        and not getattr(c, "is_site_local", False)
        and not any(c in network for network in _NOT_PUBLIC if network.version == c.version)
        for c in candidates
    )


# Ranges Python counted as global before 3.10.15, which made them private:
# IETF protocol assignments, NAT64 for local use (RFC 8215) and 6to4. Refused
# here so the policy is the same on every supported Python
_NOT_PUBLIC = tuple(
    ipaddress.ip_network(network) for network in ("192.0.0.0/24", "64:ff9b:1::/48", "2002::/16")
)


# Prefixes a gateway translates to IPv4 from the low 32 bits: NAT64's
# well-known prefix and SIIT's IPv4-translated addresses (RFC 2765), which
# Python counts as global
_TRANSLATED = tuple(
    ipaddress.ip_network(network) for network in ("64:ff9b::/96", "::ffff:0:0:0/96")
)


def _embedded_ipv4(ip: ipaddress.IPv6Address):
    """The IPv4 address an IPv6 transition address carries, which may be where it leads."""

    if ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    if ip.sixtofour is not None:
        return ip.sixtofour
    if ip.teredo is not None:
        return ip.teredo[1]
    # IPv4-compatible (::a.b.c.d, deprecated), NAT64 and SIIT
    if int(ip) >> 32 == 0 or any(ip in network for network in _TRANSLATED):
        return ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
    return None


class _AllowedAddressResolver(AbstractResolver):
    """
    Resolves a host name to the addresses an image may be fetched from. The
    check is on the addresses the connection is then made to, so a name that
    resolves differently the second time (DNS rebinding) can't get around it.
    """

    def __init__(self):
        self._resolver = aiohttp.DefaultResolver()
        self.blocked = None

    async def resolve(self, host: str, port: int = 0, family: int = socket.AF_INET):
        addresses = await self._resolver.resolve(host, port, family)
        allowed = [address for address in addresses if address_allowed(address["host"])]
        if not allowed:
            self.blocked = host
            raise OSError(f"{host} has no address images may be fetched from")
        return allowed

    async def close(self):
        await self._resolver.close()


def _shown(url) -> str:
    """
    The URL for messages and logs, without credentials, query or fragment,
    which can carry secrets (signed URLs put theirs in the query).
    """

    try:
        parsed = url if isinstance(url, URL) else URL(url)
        text = str(parsed.with_user(None).with_query(None).with_fragment(None))
    except (ValueError, TypeError):
        return "the given URL"
    return text if len(text) <= 200 else text[:200] + "..."


# A host written only in numbers, as dotted decimal, octal or hex parts or a
# single number (2130706433, 0x7f.1, 127.1). No host name is all numbers, and
# some connectors pass such hosts to the socket layer as addresses
_NUMERIC_HOST = re.compile(r"^(0x[0-9a-f]*|[0-9]+)(\.(0x[0-9a-f]*|[0-9]+))*\.?$", re.IGNORECASE)


def _failure_reason(exc: BaseException) -> str:
    """
    A reason for a failed fetch that can't carry the URL back: library
    messages may quote it, credentials included.
    """

    if isinstance(exc, asyncio.TimeoutError):
        reason = f"it did not finish within {FETCH_SECONDS:g} s"
    elif isinstance(exc, aiohttp.ClientConnectorDNSError):
        reason = "the host name could not be resolved"
    elif isinstance(exc, aiohttp.ClientSSLError):
        reason = "the TLS connection failed"
    elif isinstance(exc, aiohttp.ClientConnectorError):
        reason = "the connection failed"
    elif isinstance(exc, aiohttp.ServerDisconnectedError):
        reason = "the server closed the connection"
    elif isinstance(exc, aiohttp.ClientPayloadError):
        reason = "the response was malformed"
    elif isinstance(exc, ValueError):
        reason = "the URL is not valid"
    else:
        reason = "the request failed"
    return f"{reason} ({type(exc).__name__})"


def _check_target(url: URL):
    """Refuse a URL that isn't HTTP(S), or names an address images may not come from."""

    if url.scheme not in ("http", "https") or not url.host:
        raise _request_error(f"Images can only be fetched over HTTP(S), not from {_shown(url)}.")

    # A literal address is connected to without resolving, so it's checked here
    try:
        ipaddress.ip_address(url.host.split("%", 1)[0])
    except ValueError:
        if _NUMERIC_HOST.match(url.host):
            raise _request_error(
                f"Failed to fetch image from {_shown(url)}: write a numeric address in its "
                "standard form (a.b.c.d)."
            ) from None
        return
    if not address_allowed(url.host):
        raise _blocked(url)


def _blocked(url) -> HTTPException:
    return _request_error(
        f"Failed to fetch image from {_shown(url)}: the address is local or private, which "
        "network.allow_private_fetch_requests allows."
    )


async def _read_capped(response: aiohttp.ClientResponse, url) -> bytes:
    def too_large():
        return _request_error(
            f"Failed to fetch image from {_shown(url)}: it is over the "
            f"{MAX_FETCH_BYTES // (1024 * 1024)} MB limit."
        )

    if response.content_length is not None and response.content_length > MAX_FETCH_BYTES:
        raise too_large()

    # Read as it arrives, so a server sending without end (or a compressed
    # body that expands) is stopped at the limit
    data = bytearray()
    async for chunk in response.content.iter_chunked(64 * 1024):
        data += chunk
        if len(data) > MAX_FETCH_BYTES:
            raise too_large()
    return bytes(data)


async def _follow(session: aiohttp.ClientSession, url: str) -> bytes:
    target = URL(url)
    _check_target(target)

    # Credentials in the URL go as Basic auth to its origin. As in aiohttp's
    # own redirects, the first redirect elsewhere drops them for good, even if
    # a later one comes back
    auth = aiohttp.BasicAuth.from_url(target)
    target = target.with_user(None)
    origin = target.origin()

    for hop in range(MAX_REDIRECTS + 1):
        if hop:
            _check_target(target)
        headers = {"Authorization": auth.encode()} if auth is not None else None
        async with session.get(target, headers=headers, allow_redirects=False) as response:
            location = response.headers.get("Location")
            if response.status in REDIRECT_STATUSES and location:
                target = response.url.join(URL(location)).with_user(None)
                if target.origin() != origin:
                    auth = None
                continue
            if response.status != 200:
                raise _request_error(
                    f"Failed to fetch image from {_shown(url)}: HTTP {response.status}."
                )
            return await _read_capped(response, url)

    raise _request_error(
        f"Failed to fetch image from {_shown(url)}: more than {MAX_REDIRECTS} redirects."
    )


async def fetch_image_bytes(url: str) -> bytes:
    """
    Download an image from an HTTP(S) URL: from a public address only (see
    address_allowed), following up to MAX_REDIRECTS redirects, each checked
    the same way, within FETCH_SECONDS in all and MAX_FETCH_BYTES.
    """

    resolver = _AllowedAddressResolver()
    try:
        async with aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(resolver=resolver),
            timeout=CONNECT_TIMEOUT,
            headers={"User-Agent": USER_AGENT},
        ) as session:
            return await asyncio.wait_for(_follow(session, url), FETCH_SECONDS)
    except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
        if resolver.blocked is not None:
            raise _blocked(url) from exc
        raise _request_error(
            f"Failed to fetch image from {_shown(url)}: {_failure_reason(exc)}."
        ) from exc
    finally:
        # The connector closes only a resolver it made itself (aiodns holds one open)
        await resolver.close()


# A base64 image data URL: any image subtype (x-icon, vnd.microsoft.icon,
# svg+xml), parameters before ;base64, any case, and the data wrapped over
# lines as MIME encoders write it (b64decode drops the line breaks)
_DATA_URL = re.compile(
    r"^data:image/[\w.+-]+(?:;[\w.+-]+=[^;,]*)*;base64,(.*)$", re.IGNORECASE | re.DOTALL
)


async def get_image(url: str) -> Image:
    if url[:11].lower() == "data:image/":
        # Handle base64 image
        match = _DATA_URL.match(url)
        try:
            bytes_image = base64.b64decode(match.group(1)) if match else None
        except ValueError:
            bytes_image = None
        if bytes_image is None:
            raise _request_error("Failed to read base64 image input.")

    else:
        # Handle image URL
        if config.network.disable_fetch_requests:
            raise _request_error(
                f"Failed to fetch image from {_shown(url)} as fetch requests are disabled."
            )

        bytes_image = await fetch_image_bytes(url)

    try:
        return Image.open(io.BytesIO(bytes_image))
    except Image.DecompressionBombError as exc:
        # PIL refuses an image over twice its MAX_IMAGE_PIXELS outright
        raise _request_error(f"Failed to read image input: {str(exc).split(',')[0]}.") from exc
    except OSError as exc:
        # PIL names the buffer object in the message, which says nothing to a client
        reason = "not a supported image format" if isinstance(exc, UnidentifiedImageError) else exc
        raise _request_error(f"Failed to read image input: {reason}") from exc
