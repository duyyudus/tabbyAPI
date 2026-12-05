"""Tool call processing utilities for OAI server."""

import ast
import inspect
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable, List, Optional

from common.logger import xlogger

from endpoints.OAI.types.tools import ToolCall
from endpoints.OAI.utils.toolcall_formats import (
    qwen3_coder,
    minimax_m2,
    glm4_5,
    harmony,
    hy3,
    muse_glimmer,
    deepseek_v4,
    deepseek_v41,
    mistral_old,
    mistral,
    gemma4,
    lfm2,
    hermes,
    kimi,
    olmo3,
)

ALL_TOOLCALL_FORMATS = {
    "deepseek_v4": deepseek_v4,
    "dsv4": deepseek_v4,
    "deepseek_v41": deepseek_v41,
    "dsv41": deepseek_v41,
    "gemma4": gemma4,
    "glm4_5": glm4_5,
    "glm4_6": glm4_5,
    "glm4_7": glm4_5,
    "harmony": harmony,
    "hermes": hermes,
    "qwen3": hermes,
    "qwen2_5": hermes,
    "smollm3": hermes,
    "kimi": kimi,
    "kimi_k2": kimi,
    "kimi_linear": kimi,
    "olmo3": olmo3,
    "olmo": olmo3,
    "hy3": hy3,
    "hy_v3": hy3,
    "laguna": glm4_5,
    "poolside_v1": glm4_5,
    "ling": glm4_5,
    "ling3": glm4_5,
    "lfm": lfm2,
    "lfm2": lfm2,
    "lfm2_5": lfm2,
    "minimax_m2": minimax_m2,
    "minimax_m2_1": minimax_m2,
    "minimax_m2_5": minimax_m2,
    "mistral_old": mistral_old,
    "mistral": mistral,
    "muse_glimmer": muse_glimmer,
    "glimmer": muse_glimmer,
    "qwen3_coder": qwen3_coder,
    "qwen3_5": qwen3_coder,
    "spark2_5": glm4_5,
    "step3_5": qwen3_coder,
    "step3_7": qwen3_coder,
}


def _get_parser(tool_format: str):
    if not tool_format:
        return None
    parser = ALL_TOOLCALL_FORMATS.get(tool_format)
    if not parser:
        xlogger.error(f"Unknown tool format given: {tool_format}")
    return parser


def get_toolcall_tags(tool_format: str):
    parser = _get_parser(tool_format)
    if not parser:
        return None, None
    return parser.TOOLCALL_START, parser.TOOLCALL_END


def is_supported_format(tool_format: str) -> bool:
    return tool_format in ALL_TOOLCALL_FORMATS


def canonical_format_name(tool_format: str) -> str:
    """The registry's primary name for a format or alias."""

    parser = ALL_TOOLCALL_FORMATS.get(tool_format)
    if parser is None:
        return tool_format
    return parser.__name__.rsplit(".", 1)[-1]


def format_reasoning_tags(tool_format: Optional[str]) -> Optional[tuple]:
    """Reasoning tags the models using this format are trained with, if known."""

    parser = _get_parser(tool_format) if tool_format else None
    signature = getattr(parser, "DETECT", None)
    return signature.reasoning_tags if signature else None


# Reasoning tag pairs known to TabbyAPI, scanned when no tool format supplies
# them. Order matters only for the unlikely case of a template containing two
KNOWN_REASONING_TAGS = (
    ("<think>", "</think>"),
    ("[THINK]", "[/THINK]"),
    ("<|channel>thought", "<channel|>"),
    ("<think:opensource>", "</think:opensource>"),
    ("<reasoning>", "</reasoning>"),
    ("<|thinking|>", "</thinking>"),
)


@dataclass
class FormatDetection:
    """Outcome of tool format auto-detection."""

    tool_format: Optional[str] = None
    score: int = 0
    evidence: List[str] = field(default_factory=list)
    # Other formats that scored the same, when the result was ambiguous
    ambiguous: List[str] = field(default_factory=list)


# Evidence weights. A template match is decisive on its own; tokens alone can
# select a format (special-token formats without a template); the architecture
# only breaks ties between the two
_TEMPLATE_WEIGHT = 4
_TOKEN_WEIGHT = 2
_ARCH_WEIGHT = 1


def _score_format(
    signature, template: str, has_token: Callable[[str], bool], architecture: str
) -> tuple[int, List[str]]:
    score, evidence = 0, []

    def present(marker) -> bool:
        alternatives = marker if isinstance(marker, tuple) else (marker,)
        return any(alt in template for alt in alternatives)

    if signature.template_markers and template:
        if all(present(m) for m in signature.template_markers) and not any(
            m in template for m in signature.template_exclude
        ):
            score += _TEMPLATE_WEIGHT
            evidence.append("template")

    if signature.special_tokens and all(has_token(t) for t in signature.special_tokens):
        score += _TOKEN_WEIGHT
        evidence.append("tokenizer")

    if architecture and any(a.lower() in architecture.lower() for a in signature.architectures):
        score += _ARCH_WEIGHT
        evidence.append("architecture")

    return score, evidence


def detect_tool_format(
    template: Optional[str],
    has_token: Callable[[str], bool],
    architecture: Optional[str] = None,
) -> FormatDetection:
    """
    Pick the tool call format for a model from its chat template, tokenizer and
    architecture. Every registered format is scored on which of its signature's
    evidence is present; the best score wins if it is unique and rests on more
    than the architecture name alone.
    """

    # A template that defines tools is the authority on how calls are written:
    # tokens and architecture alone must not pick a format it doesn't render
    template_defines_tools = bool(template) and "tools" in template

    scored = []
    seen = set()
    for name, module in ALL_TOOLCALL_FORMATS.items():
        if id(module) in seen:
            continue
        seen.add(id(module))
        signature = getattr(module, "DETECT", None)
        if signature is None:
            continue
        score, evidence = _score_format(signature, template or "", has_token, architecture or "")
        if score <= _ARCH_WEIGHT:
            continue
        if template_defines_tools and "template" not in evidence:
            continue
        scored.append((score, canonical_format_name(name), evidence))

    if not scored:
        return FormatDetection()

    scored.sort(key=lambda item: item[0], reverse=True)
    best_score, best_name, best_evidence = scored[0]
    ties = [name for score, name, _ in scored[1:] if score == best_score]
    if ties:
        return FormatDetection(score=best_score, ambiguous=[best_name, *ties])

    return FormatDetection(tool_format=best_name, score=best_score, evidence=best_evidence)


def detect_reasoning_tags(
    template: Optional[str],
    has_token: Callable[[str], bool],
    tool_format: Optional[str] = None,
) -> tuple[Optional[tuple], Optional[str]]:
    """
    Find the reasoning tags a model uses. The tool format's known tags win when
    the template or tokenizer confirms them; otherwise every known pair is
    tried the same way. Returns (tags, evidence) or (None, None).
    """

    template = template or ""

    def confirmed(tags):
        start, end = tags
        if start in template and end in template:
            return "template"
        if has_token(start) and has_token(end):
            return "tokenizer"
        return None

    format_tags = format_reasoning_tags(tool_format)
    candidates = ([format_tags] if format_tags else []) + list(KNOWN_REASONING_TAGS)
    for tags in candidates:
        evidence = confirmed(tags)
        if evidence:
            return tags, evidence

    return None, None


def supports_delta_streaming(tool_format: str) -> bool:
    """
    True for formats with an incremental delta streamer (see toolcall_stream).
    These formats can stream partial tool_calls argument deltas instead of
    one complete delta at end of stream.
    """

    # Imported here: toolcall_stream imports this module
    from endpoints.OAI.utils.toolcall_stream import DELTA_STREAMERS

    return canonical_format_name(tool_format) in DELTA_STREAMERS


@lru_cache(maxsize=None)
def _accepts_param_types(parser) -> bool:
    return "param_types" in inspect.signature(parser.parse_toolcalls).parameters


def parse_toolcalls(
    tool_calls_str: str,
    tool_format: str,
    param_types: Optional[dict] = None,
    strict: bool = False,
) -> List[ToolCall]:
    """
    Dispatch tool call parsing to the appropriate format handler.

    Args:
        tool_calls_str: Raw tool call text from model generation.
        tool_format: See below
        param_types: Declared parameter types from the request's tools
            (common.param_types_from_tools), for formats whose values are
            untyped text. Ignored by formats that don't take them.
        strict: Raise on a missing parser, parse error or incomplete call
            instead of returning an empty list.

    Returns:
        List of parsed ToolCall objects. Empty list on parse failure (raises only
        when strict).
    """

    try:
        parser = _get_parser(tool_format)
        if not parser:
            if strict:
                raise ValueError("No tool parser configured")
            return []

        if param_types is not None and _accepts_param_types(parser):
            calls = parser.parse_toolcalls(tool_calls_str, param_types=param_types)
        else:
            calls = parser.parse_toolcalls(tool_calls_str)
        if strict:
            _validate_complete_calls(tool_calls_str, parser, calls)
        return calls

    except Exception as e:
        if strict:
            raise
        xlogger.error(
            "ToolCallProcessor.parse: Failed to parse tool calls",
            {"tool_format": tool_format, "e": str(e)},
            details=f"(format={tool_format}): {e}",
        )
        return []


# DeepSeek's call and parameter tags. V4's parser reads V4.1's spelling (a
# space after the token) too, so both dialects accept both
_DSML_INVOKE = (re.compile(r"<｜DSML｜ ?invoke "), re.compile(r"</｜DSML｜ ?invoke>"))
_DSML_PARAMETER = (
    re.compile(r"<｜DSML｜ ?parameter [^>]+>"),
    re.compile(r"</｜DSML｜ ?parameter>"),
)

# Formats whose wrapper holds one call each (Qwen's tool_call holds one function)
_ONE_CALL_WRAPPERS = (hermes, glm4_5, qwen3_coder, gemma4)
# Formats that write several calls in one wrapper: the tags around each call
_CALL_TAGS = {
    deepseek_v4: _DSML_INVOKE,
    deepseek_v41: _DSML_INVOKE,
    kimi: (
        re.compile(re.escape("<|tool_call_begin|>")),
        re.compile(re.escape("<|tool_call_end|>")),
    ),
    minimax_m2: (re.compile(r"<invoke\s"), re.compile(r"</invoke>")),
    hy3: (
        re.compile(re.escape("<tool_call:opensource>")),
        re.compile(re.escape("</tool_call:opensource>")),
    ),
}


def _count(marker, text: str) -> int:
    """Occurrences of a tag: a literal string, or a pattern for tags spelled more than one way."""

    return len(marker.findall(text)) if isinstance(marker, re.Pattern) else text.count(marker)


def _pieces(pattern: re.Pattern, text: str) -> list:
    """
    text as (is_match, piece) in order: the matches of pattern, and the text
    between and around them that isn't blank.
    """

    pieces, at = [], 0
    for match in pattern.finditer(text):
        if text[at : match.start()].strip():
            pieces.append((False, text[at : match.start()]))
        pieces.append((True, match.group(0)))
        at = match.end()
    if text[at:].strip():
        pieces.append((False, text[at:]))
    return pieces


def split_toolcalls(tool_calls_str: str, tool_format: str) -> Optional[List[str]]:
    """
    The pieces of a run of tool call text, in order, so that a malformed call
    can be told from the others: each call as a text the format's parser
    reads alone, and any other text between or after the calls (an unclosed
    call, say) as a piece of its own, which fails to parse. None for a format
    whose calls aren't told apart here.
    """

    parser = _get_parser(tool_format)
    if parser not in _ONE_CALL_WRAPPERS and parser not in _CALL_TAGS:
        return None
    start, end = parser.TOOLCALL_START, parser.TOOLCALL_END
    wrapper = re.compile(re.escape(start) + ".*?" + re.escape(end), re.DOTALL)

    pieces = []
    for is_wrapper, text in _pieces(wrapper, tool_calls_str):
        if parser in _ONE_CALL_WRAPPERS:
            pieces.append(text)
            continue
        if is_wrapper:
            inner_text = text[len(start) : -len(end)]
        elif text.lstrip().startswith(start):
            # A group left open (stopped inside it): its complete calls are
            # calls all the same, and what follows them a piece of its own
            inner_text = text.lstrip()[len(start) :]
        else:
            pieces.append(text)
            continue
        opening, closing = _CALL_TAGS[parser]
        call = re.compile(f"{opening.pattern}.*?{closing.pattern}", re.DOTALL)
        inner = _pieces(call, inner_text)
        if is_wrapper and len(inner) == 1 and inner[0][0]:
            pieces.append(text)  # one call, as written
        else:
            # Wrapping a piece that isn't a complete call can't complete it
            pieces += [f"{start}\n{piece}\n{end}" for _, piece in inner] or [text]
    return pieces or None


@dataclass(eq=False)
class UnparsedCall:
    """
    A call in a reply that failed strict parsing (parse_tool_run), standing in
    for it while the calls that go out are chosen: the reply fails only if it
    would go out. names are the tools a lenient parse finds it calling, if any.
    """

    names: List[str]
    error: Exception


def has_tool_parser(container) -> bool:
    """Whether the calls the loaded model writes can be parsed."""

    return bool(
        container.harmony or container.muse_glimmer or is_supported_format(container.tool_format)
    )


def call_names(call) -> List[str]:
    """The tools a parsed call, or an UnparsedCall, calls."""

    return call.names if isinstance(call, UnparsedCall) else [call.function.name]


def parse_tool_run(
    tool_calls_str: str, tool_format: str, param_types: Optional[dict] = None
) -> list:
    """
    The calls in a run of tool call text, parsed strictly. If the run fails as
    a whole, its calls are parsed one by one where the format tells them apart
    (split_toolcalls), and those that fail stand in as UnparsedCall, so a
    malformed call that won't go out can't fail the valid ones. Raises the
    run's error when no single call can take the blame.
    """

    try:
        return parse_toolcalls(tool_calls_str, tool_format, param_types, strict=True)
    except Exception as exc:
        error = exc
    calls = []
    for call_text in split_toolcalls(tool_calls_str, tool_format) or []:
        try:
            calls += parse_toolcalls(call_text, tool_format, param_types, strict=True)
        except Exception as exc:
            names = [call.function.name for call in parse_toolcalls(call_text, tool_format)]
            calls.append(UnparsedCall(names, exc))
    if not any(isinstance(call, UnparsedCall) for call in calls):
        raise error
    return calls


@dataclass(frozen=True)
class _Values:
    """
    Where a format writes argument values, so tags are counted outside them:
    literal markup in a value (a file that documents tool calls, say) is the
    tool's input, not structure. pattern matches a value as the parser does:
    by default (opening tag)(value)(closing tag). A value that never closes
    runs on to the next closing tag of its kind, which comes after the next
    value's opening tag, so it holds that tag: a value with a complete one
    (confusable, the parser's own syntax for it) stays in, to be counted, as a
    value holding one as markup can't be told from it. Other markup, call and
    wrapper tags included, is taken out. JSON arguments are taken out only
    where they parse (blank): a value that runs on into the next call doesn't.
    """

    pattern: re.Pattern
    confusable: Optional[re.Pattern] = None
    blank: Optional[Callable] = None  # the value's replacement, if not its two tags


def _tagged(opening: str, closing: str) -> _Values:
    """Values between two tags, as the format's parser matches them."""

    return _Values(re.compile(f"({opening})(.*?)({closing})", re.DOTALL), re.compile(opening))


def _hermes_value(match) -> str:
    """
    A block's JSON object as the parser reads it (its outermost braces), taken
    out if it parses: text around it, such as a call that never closed before
    it, stays to be counted.
    """

    content = match.group(2)
    start, end = content.find("{"), content.rfind("}")
    if start != -1 and end > start:
        try:
            json.loads(content[start : end + 1])
        except ValueError:
            pass
        else:
            return match.group(1) + content[:start] + "{}" + content[end + 1 :] + match.group(3)
    return match.group(0)


def _gemma_strings(args: str) -> str:
    """Gemma arguments with their strings taken out, in both forms (JSON and <|"|> quoting)."""

    return gemma4._STRING_PATTERN.sub(
        lambda string: '""' if string.group(1) is not None else '<|"|><|"|>', args
    )


def _gemma_value(match) -> str:
    """
    A call the parser recognizes, with the strings in its arguments taken out.
    Strings are matched only there: one left open in a malformed call would
    pair with a quote in the next and take the tags between out with it, so
    text outside recognized calls stays to be counted. A recognized call's
    arguments must decode (_validate_complete_calls), a string left open
    included.
    """

    call, offset = match.group(0), match.start()
    args = _gemma_strings(match.group(2))
    return call[: match.start(2) - offset] + args + call[match.end(2) - offset :]


def _json_value(match) -> str:
    """Arguments taken out if they parse as JSON; otherwise they stay to be counted."""

    try:
        json.loads(match.group(2))
    except ValueError:
        return match.group(0)
    return match.group(1) + match.group(3)


_DSML = _tagged(
    r'<｜DSML｜ ?parameter name="[^"]*" string="(?:true|false)">', r"</｜DSML｜ ?parameter>"
)
_VALUES = {
    hermes: _Values(
        re.compile(r"(<tool_call>)(.*?)(</tool_call>)", re.DOTALL), blank=_hermes_value
    ),
    kimi: _Values(
        re.compile(r"(<\|tool_call_argument_begin\|>)(.*?)(<\|tool_call_end\|>)", re.DOTALL),
        blank=_json_value,
    ),
    # Both of Gemma's string forms, standard JSON strings and <|"|> quoting
    gemma4: _Values(gemma4._CALL_PATTERN, blank=_gemma_value),
    qwen3_coder: _tagged(r"<parameter=[^>\s]+[^>]*>", r"</parameter>"),
    glm4_5: _tagged(r"<arg_value>", r"</arg_value>"),
    hy3: _tagged(r"<arg_value:opensource>", r"</arg_value:opensource>"),
    minimax_m2: _tagged(r'<parameter\s+name="[^"]+"[^>]*>', r"</parameter>"),
    muse_glimmer: _tagged(r'<atem:parameter name="[^"]+">', r"</atem:parameter>"),
    deepseek_v4: _DSML,
    deepseek_v41: _DSML,
}


def _structure(text: str, parser) -> str:
    """The call text with its argument values taken out, leaving their tags (see _Values)."""

    values = _VALUES.get(parser)
    if values is None:
        return text

    def blank(match):
        if values.blank is not None:
            return values.blank(match)
        if values.confusable is not None and values.confusable.search(match.group(2)):
            return match.group(0)
        return match.group(1) + match.group(3)

    return values.pattern.sub(blank, text)


def _validate_complete_calls(text, parser, calls):
    """Reject partial parses; legacy chat parsers intentionally tolerate malformed calls."""
    if not calls:
        raise ValueError("No complete tool calls could be parsed")
    # Tags are counted outside argument values, which may hold literal markup
    full_text, text = text, _structure(text, parser)
    start, end = parser.TOOLCALL_START, parser.TOOLCALL_END
    if start and end and text.count(start) != text.count(end):
        raise ValueError("Unclosed tool call wrapper")
    markers = {
        qwen3_coder: ("<function=", "</function>"),
        minimax_m2: (re.compile(r"<invoke\s"), "</invoke>"),
        deepseek_v4: _DSML_INVOKE,
        deepseek_v41: _DSML_INVOKE,
        muse_glimmer: ("<atem:invoke ", "</atem:invoke>"),
        hy3: ("<tool_call:opensource>", "</tool_call:opensource>"),
        glm4_5: ("<tool_call>", "</tool_call>"),
        gemma4: ("<|tool_call>", "<tool_call|>"),
        harmony: ("<|message|>", "<|call|>"),
        hermes: ("<tool_call>", "</tool_call>"),
        kimi: ("<|tool_call_begin|>", "<|tool_call_end|>"),
    }
    if parser in markers:
        opening, closing = markers[parser]
        if _count(opening, text) != len(calls) or _count(closing, text) != len(calls):
            raise ValueError("Tool parser could not consume every call")
    if parser is qwen3_coder and text.count(start) != len(calls):
        raise ValueError("Malformed Qwen tool call wrapper")
    if parser is mistral and text.count(start) != len(calls):
        raise ValueError("Tool parser could not consume every Mistral call")
    if parser is mistral_old:
        expected = json.loads(full_text.removeprefix(start).strip())
        if not isinstance(expected, list) or len(expected) != len(calls):
            raise ValueError("Tool parser could not consume every Mistral call")
    # JSON argument parsers wrap undecodable arguments as {"input": raw}; reject those.
    if parser is hermes:
        for block in hermes._OUTER.findall(full_text):
            call = hermes._parse_block(block)
            _require_json_object(call.get("arguments", call.get("parameters", {})), allow_null=True)
    # The Gemma parser makes arguments that don't decode empty, which a client
    # would take for a call with no arguments
    if parser is gemma4:
        for match in gemma4._CALL_PATTERN.finditer(full_text):
            gemma4._gemma_to_json(match.group(2), strict=True)
    if parser is kimi:
        for match in kimi._CALL.finditer(full_text):
            _require_json_object(match.group("args") or "{}")
    if parser is olmo3:
        _validate_olmo3_calls(full_text, calls)
    if parser is lfm2:
        _validate_lfm2_calls(full_text, calls)
    # Missing/duplicate parameter tags must not silently turn into fewer arguments.
    parameter_tags = {
        qwen3_coder: (r"<parameter=[^>]+>", "</parameter>"),
        minimax_m2: (r"<parameter\s[^>]+>", "</parameter>"),
        deepseek_v4: _DSML_PARAMETER,
        deepseek_v41: _DSML_PARAMETER,
        muse_glimmer: (r"<atem:parameter [^>]+>", "</atem:parameter>"),
        glm4_5: (r"<arg_key>", "</arg_key>"),
        hy3: (r"<arg_key:opensource>", "</arg_key:opensource>"),
    }
    if parser in parameter_tags:
        opening, closing = parameter_tags[parser]
        count = len(re.findall(opening, text))
        if count != _count(closing, text) or count != sum(
            len(json.loads(call.function.arguments)) for call in calls
        ):
            raise ValueError("Malformed or duplicate tool parameters")
        if parser in (glm4_5, hy3):
            suffix = ":opensource" if parser is hy3 else ""
            if count != text.count(f"<arg_value{suffix}>") or count != text.count(
                f"</arg_value{suffix}>"
            ):
                raise ValueError("Unmatched tool argument values")


def _require_json_object(args, allow_null=False):
    """Reject tool arguments that are not a JSON object (or JSON text of one)."""
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            raise ValueError("Tool call arguments are not valid JSON") from None
    if args is None and allow_null:
        return
    if not isinstance(args, dict):
        raise ValueError("Tool call arguments are not a JSON object")


def _olmo3_call_lines(text):
    """Split each <function_calls> block into calls, joining lines as the olmo3 parser does."""
    for block in olmo3._OUTER.findall(text):
        pending = ""
        for line in block.splitlines():
            pending = f"{pending}\n{line}" if pending else line
            if pending.count("(") <= pending.count(")"):
                if pending.strip():
                    yield pending
                pending = ""
        if pending.strip():
            yield pending


def _validate_olmo3_calls(text, calls):
    """The olmo3 parser drops unparseable lines and arguments without a key."""
    lines = list(_olmo3_call_lines(text))
    if len(lines) != len(calls):
        raise ValueError("Tool parser could not consume every call")
    for line in lines:
        match = olmo3._CALL.match(line.strip())
        keys = []
        for part in olmo3._split_args(match.group(2)):
            key = olmo3._KEY.match(part)
            if not key:
                raise ValueError("Malformed tool parameters")
            keys.append(key.group(1))
        if len(keys) != len(set(keys)):
            raise ValueError("Malformed or duplicate tool parameters")


def _validate_lfm2_calls(text, calls):
    """The lfm2 parser skips unparseable lists and ignores positional or non-literal values."""
    total = 0
    for block in lfm2._extract_tool_texts(text):
        module, _ = lfm2._safe_parse_list(block)
        body = module.body if module else []
        node = getattr(body[0], "value", None) if len(body) == 1 else None
        if not (isinstance(node, ast.List) and all(isinstance(e, ast.Call) for e in node.elts)):
            raise ValueError("Malformed tool call list")
        for call in node.elts:
            keys = [kw.arg for kw in call.keywords]
            if call.args or None in keys:
                raise ValueError("Tool call arguments must be keyword arguments")
            if len(keys) != len(set(keys)):
                raise ValueError("Malformed or duplicate tool parameters")
            for kw in call.keywords:
                try:
                    ast.literal_eval(kw.value)
                except (ValueError, SyntaxError):
                    raise ValueError("Tool call argument is not a literal value") from None
        total += len(node.elts)
    if total != len(calls):
        raise ValueError("Tool parser could not consume every call")
