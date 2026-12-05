"""
Fill-in-the-middle prompts, for /v1/completions requests with a suffix.

A model trained for fill-in-the-middle (FIM) is given the text before and after a gap,
marked off by special tokens, and writes what goes in between. The tokens and their
order differ between model families, so the format is told by the tokens the model's
vocabulary has. Having them doesn't mean the model was trained to use them well.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

from fastapi import HTTPException

# Placeholders in a layout for the text before and after the gap
PREFIX = object()
SUFFIX = object()


@dataclass(frozen=True)
class FimFormat:
    name: str
    # The prompt in order: literal text, and PREFIX and SUFFIX where the texts go
    layout: tuple
    # Tokens the vocabulary must have, each a single token, for the format to apply.
    # The middle ends if the model writes one of them
    tokens: tuple
    # Tokens that also end the middle, where the vocabulary has them
    stops: tuple = ()

    def prompt(self, prefix: str, suffix: str) -> str:
        return "".join(
            prefix if piece is PREFIX else suffix if piece is SUFFIX else piece
            for piece in self.layout
        )


FORMATS = (
    # Qwen2.5 and Qwen3 Coder, CodeGemma
    FimFormat(
        "fim_pipe",
        ("<|fim_prefix|>", PREFIX, "<|fim_suffix|>", SUFFIX, "<|fim_middle|>"),
        ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"),
        ("<|endoftext|>", "<|fim_pad|>", "<|file_sep|>", "<|repo_name|>", "<|file_separator|>"),
    ),
    # StarCoder, Granite Code
    FimFormat(
        "starcoder",
        ("<fim_prefix>", PREFIX, "<fim_suffix>", SUFFIX, "<fim_middle>"),
        ("<fim_prefix>", "<fim_suffix>", "<fim_middle>"),
        ("<|endoftext|>", "<fim_pad>", "<file_sep>", "<reponame>", "<filename>"),
    ),
    # DeepSeek Coder, DeepSeek V3 and later
    FimFormat(
        "deepseek",
        ("<｜fim▁begin｜>", PREFIX, "<｜fim▁hole｜>", SUFFIX, "<｜fim▁end｜>"),
        ("<｜fim▁begin｜>", "<｜fim▁hole｜>", "<｜fim▁end｜>"),
        ("<｜end▁of▁sentence｜>",),
    ),
    # GLM, in the order CodeGeeX4 documents: the suffix first
    FimFormat(
        "glm",
        ("<|code_suffix|>", SUFFIX, "<|code_prefix|>", PREFIX, "<|code_middle|>"),
        ("<|code_suffix|>", "<|code_prefix|>", "<|code_middle|>"),
        ("<|endoftext|>", "<|user|>", "<|observation|>"),
    ),
    # Codestral: the suffix first, and the middle follows straight on from the prefix
    FimFormat(
        "codestral",
        ("[SUFFIX]", SUFFIX, "[PREFIX]", PREFIX),
        ("[SUFFIX]", "[PREFIX]"),
    ),
)


def detect_format(container) -> Optional[Tuple[FimFormat, List[int]]]:
    """The loaded model's FIM format and the token ids that end the middle, or None."""

    def single_id(text: str) -> Optional[int]:
        ids = container.encode_tokens(text, add_bos_token=False, encode_special_tokens=True)
        return ids[0] if len(ids) == 1 else None

    for fmt in FORMATS:
        ids = [single_id(token) for token in fmt.tokens]
        if None in ids:
            continue
        stops = ids + [i for i in map(single_id, fmt.stops) if i is not None]
        return fmt, list(dict.fromkeys(stops))

    return None


def fill_in_middle_prompts(container, prompts, suffix: str, data) -> List[str]:
    """
    The prompts as FIM prompts, each with suffix after the gap. The tokens that end
    the middle are added to data's stop conditions. A model without FIM tokens is a
    request error.
    """

    detected = detect_format(container)
    if detected is None:
        raise HTTPException(
            400,
            "suffix needs a model with fill-in-the-middle tokens, and the loaded "
            "model has none that this server knows",
        )

    fmt, stop_ids = detected
    data.stop = [*(data.stop or []), *stop_ids]
    if isinstance(prompts, str):
        prompts = [prompts]
    return [fmt.prompt(prompt, suffix) for prompt in prompts]
