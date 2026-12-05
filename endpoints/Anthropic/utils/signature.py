"""Thinking block signatures that carry omitted reasoning back to the server.

When a request asks for thinking with display "omitted", the first-party API returns
thinking blocks with empty text, and their signature lets it restore the reasoning when
the client sends the blocks back. Claude Code asks for "omitted" on every request and
replays blocks unchanged, so here the signature carries the reasoning itself. Without
it the model would lose its reasoning between tool calls, and the replayed turn would no
longer match what was generated, which defeats the prompt cache from that turn on.
"""

import base64
import zlib

PREFIX = "tabby-reasoning-1:"

# A replayed signature is client input: never inflate it past this
MAX_REASONING_BYTES = 8 * 1024 * 1024


def reasoning_signature(text: str) -> str:
    """A signature that carries the reasoning of an omitted thinking block."""

    packed = zlib.compress(text.encode("utf-8"))
    return PREFIX + base64.urlsafe_b64encode(packed).decode("ascii")


def signature_reasoning(signature: str) -> str:
    """The reasoning a signature carries, or "" for any other signature."""

    if not signature.startswith(PREFIX):
        return ""
    try:
        packed = base64.urlsafe_b64decode(signature[len(PREFIX) :])
        inflater = zlib.decompressobj()
        raw = inflater.decompress(packed, MAX_REASONING_BYTES)
        # Over the limit, cut short before the stream's end (and checksum), or
        # with bytes after it: not a signature this server made
        if inflater.unconsumed_tail or not inflater.eof or inflater.unused_data:
            return ""
        return raw.decode("utf-8")
    except (ValueError, zlib.error):
        return ""
