"""
Token bytes for logprobs: a token that holds part of a character decodes to U+FFFD
on its own, so its bytes come from its vocabulary entry, read in whichever form
decodes back to its text: byte-level BPE, a byte fallback token, or a
SentencePiece piece.
"""

import unittest

from backends.exllamav3.utils import _BYTE_LEVEL, token_bytes

# Each byte as byte-level BPE writes it in a vocabulary
BYTE_LEVEL_CHARS = {byte: char for char, byte in _BYTE_LEVEL.items()}


def byte_level_piece(data: bytes) -> str:
    return "".join(BYTE_LEVEL_CHARS[byte] for byte in data)


class TokenBytesTests(unittest.TestCase):
    def test_alphabet_covers_every_byte(self):
        self.assertEqual(sorted(_BYTE_LEVEL.values()), list(range(256)))
        self.assertEqual(byte_level_piece(b" hello"), "Ġhello")

    def test_byte_level(self):
        self.assertEqual(token_bytes("Ġworld", " world"), b" world")
        self.assertEqual(token_bytes(byte_level_piece(" ö".encode()), " ö"), " ö".encode())

    def test_part_of_a_character(self):
        globe = "🌍".encode()
        pieces = [globe[:2], globe[2:3], globe[3:]]
        self.assertEqual(b"".join(token_bytes(byte_level_piece(p), "�") for p in pieces), globe)

    def test_byte_fallback_and_sentencepiece(self):
        self.assertEqual(token_bytes("<0xF0>", "�"), b"\xf0")
        self.assertEqual(token_bytes("▁hello", " hello"), b" hello")

    def test_special_tokens_are_their_text(self):
        self.assertEqual(token_bytes("<|im_end|>", "<|im_end|>"), b"<|im_end|>")
        self.assertEqual(
            token_bytes("<｜fim▁begin｜>", "<｜fim▁begin｜>"), "<｜fim▁begin｜>".encode()
        )
        # Characters of the byte-level alphabet in an added token's text
        self.assertEqual(token_bytes("<café>", "<café>"), "<café>".encode())

    def test_falls_back_to_the_text(self):
        self.assertEqual(token_bytes(None, "abc"), b"abc")
        self.assertEqual(token_bytes("unrelated", "abc"), b"abc")


if __name__ == "__main__":
    unittest.main()
