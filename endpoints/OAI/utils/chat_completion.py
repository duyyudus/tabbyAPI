"""Chat completion utilities for OAI server."""

import asyncio
import codecs
import json
import pathlib
from asyncio import CancelledError
from time import time
from typing import List, Optional
from fastapi import HTTPException, Request
from jinja2 import TemplateError
from common.errors import (
    ContextLengthExceededError,
    ContextLengthHTTPException,
    GrammarParseError,
    LoopDetectedError,
    LoopDetectedHTTPException,
    ToolChoiceError,
    ToolChoiceHTTPException,
)
from common.logger import xlogger
import re

from common import model
from common.multimodal import MultimodalEmbeddingWrapper
from common.networking import (
    get_context_length_generator_error,
    get_generator_error,
    get_tool_choice_generator_error,
    get_loop_detected_generator_error,
    handle_request_error,
    request_tag,
    DisconnectHandler,
    finish_request_tasks,
)
from common.utils import unwrap
from endpoints.OAI.types.chat_completion import (
    REASONING_FIELDS,
    ChatCompletionLogprobs,
    ChatCompletionMessage,
    ChatCompletionTextPart,
    ChatCompletionRequest,
    ChatCompletionRespChoice,
    ChatCompletionResponse,
)
from endpoints.OAI.types.common import Timings, UsageStats
from endpoints.OAI.types.tools import NamedToolChoice
from endpoints.OAI.utils.completion import _gen_label, _parse_gen_request_id
from endpoints.OAI.utils.stream_parser import (
    CONTENT,
    REASONING,
    TOOL,
    ChannelStreamParser,
    GlimmerStreamParser,
    HarmonyStreamParser,
    TagStreamParser,
)
from endpoints.OAI.utils.tools import (
    UnparsedCall,
    get_toolcall_tags,
    parse_tool_run,
    parse_toolcalls,
)
from endpoints.OAI.utils.toolcall_formats.common import param_types_from_tools
from endpoints.OAI.utils.toolcall_stream import make_delta_streamer
from endpoints.OAI.utils.common_ import (
    aborted_finish,
    aggregate_usage_stats,
    get_timings,
    get_usage_stats,
    no_usage,
)


def _start_in_reasoning_mode(prompt: str, user_suffix_len: int = 0) -> bool:
    """
    Utility function to determine if the formatted prompt indicates that inference should
    start in reasoning mode.
    - the system prompt may contain instructions mentioning both tags
    - templates that force-disable thinking may force <think> </think> in the response
    - templates that force-enable thinking may force just <think>
    Best guess: check if the last occurrence of either is <think>, and not much text
    and no other <> tags follow it.

    user_suffix_len is the length of user-supplied text at the end of the prompt
    (response prefix and/or continued final message). The near-the-end window is
    meant to bound template-generated text, so it is extended by this amount,
    and the scan for other tags skips the user text: it has no template
    structure, so only which reasoning tag occurs last matters there.
    """
    _think_prefix_max_chars = 256  # Arbitrary hard-cutoff threshold
    _tags_max_length = 32

    st = model.container.reasoning_start_token
    et = model.container.reasoning_end_token
    last_st = prompt.rfind(st)  # or -1
    last_et = prompt.rfind(et)  # or -1
    if last_st <= last_et:
        return False
    i = last_st + len(st)
    if len(prompt) - i > _think_prefix_max_chars + user_suffix_len:
        return False
    char_op = st[:1]
    char_cl = st[-1:]
    tags_pattern = char_op + r"\S{1," + str(_tags_max_length - 2) + r"}" + char_cl
    scan_end = max(i, len(prompt) - user_suffix_len)
    if re.search(tags_pattern, prompt[i:scan_end]):
        return False
    return True


def _user_suffix_len(data: ChatCompletionRequest) -> int:
    """
    Length of the user-supplied text trailing the templated prompt: the
    response prefix and/or the content of a continued final message.
    """

    suffix_len = 0

    if data.continue_final_message and data.messages:
        # As rendered, when apply_chat_template built the prompt: an image
        # stands there as its placeholder or alias
        rendered = data._continued_text
        content = data.messages[-1].content
        if rendered is not None:
            suffix_len += len(rendered)
        elif isinstance(content, str):
            suffix_len += len(content)
        elif isinstance(content, list):
            suffix_len += sum(len(part.text) for part in content if part.type == "text")

    if data.response_prefix and (data.add_generation_prompt or data.continue_final_message):
        suffix_len += len(data.response_prefix)

    return suffix_len


def _continued_field(data: ChatCompletionRequest) -> Optional[str]:
    """
    The field of the final message that a request continues, "content" or
    "reasoning_content", or None if it continues nothing.
    """

    mode = data.continue_final_message
    if not mode or not data.messages:
        return None

    if mode is True:
        final_message = data.messages[-1]
        if final_message.reasoning_content and not final_message.content:
            if final_message.role == "assistant":
                return "reasoning_content"
        return "content"

    return "reasoning_content" if mode in REASONING_FIELDS else mode


def _resolve_start_in_reasoning(prompt: str, data: ChatCompletionRequest) -> bool:
    """Determine whether generation starts inside a reasoning block."""

    mc = model.container
    if mc.harmony or mc.muse_glimmer:
        # Harmony and Glimmer message headers determine the channel; there
        # is no ambiguity for the parser to resolve, except for a continued
        # message, whose header is in the prompt
        return _continued_field(data) == "reasoning_content"
    if not mc.reasoning:
        return False

    if _continued_field(data) == "reasoning_content":
        # The prompt was cut inside the block; only a response prefix can leave it
        prefix = data.response_prefix or ""
        return prefix.rfind(mc.reasoning_start_token) >= prefix.rfind(mc.reasoning_end_token)

    mode = mc.start_in_reasoning
    if mode == "always":
        return True
    if mode == "never":
        return False

    guess = _start_in_reasoning_mode(prompt, _user_suffix_len(data))
    xlogger.debug(f"start_in_reasoning auto guess: {guess}")
    return guess


def _compose_response(
    request_id: str,
    generations: List[dict],
    model_name: Optional[str],
    return_usage,
) -> ChatCompletionResponse:
    """
    Compose a chat completion response from generations collected in non-streaming mode.
    """

    choices = []
    for generation in generations:
        message = ChatCompletionMessage(
            role="assistant",
            content=generation.get("content") or None,
            reasoning_content=generation.get("reasoning_content") or None,
            tool_calls=generation.get("tool_calls") or None,
        )

        choices.append(
            ChatCompletionRespChoice(
                index=generation.get("index"),
                finish_reason=generation.get("finish_reason", "stop"),
                eos_reason=generation.get("eos_reason"),
                stop_str=generation.get("stop_str"),
                message=message,
                logprobs=generation.get("logprob_response"),
            )
        )

    usl = [get_usage_stats(g) for g in generations]
    usl = [u for u in usl if u is not None]
    response = ChatCompletionResponse(
        id=f"chatcmpl-{request_id}",
        choices=choices,
        model=model_name,
        usage=(aggregate_usage_stats(usl) if return_usage and usl else None),
        # Timings describe one generation, so several choices report none
        timings=(get_timings(generations[0]) if len(generations) == 1 else None),
    )
    return response


def _compose_serialize_stream_chunk(
    request_id: str,
    generation: Optional[dict] = None,
    model_name: Optional[str] = None,
    suppress_finish: bool = False,
    timings: Optional[Timings] = None,
    include_role: bool = False,
) -> tuple[str, dict, Optional[str], bool]:
    """
    Compose a chat completion stream chunk from generation produced by _chat_stream_collector

    TODO: Should maybe Pydantic, but need way to selectively avoid None fields in models to comply
          with the spec and de facto standards
    """

    finish_reason = generation.get("finish_reason") or None
    delta_content = generation.get("delta_content")
    delta_reasoning_content = generation.get("delta_reasoning_content")
    delta_tool = generation.get("delta_tool_calls")
    logprobs = generation.get("logprob_response")

    delta = {}
    if delta_content:
        delta["content"] = delta_content
    if delta_reasoning_content:
        delta["reasoning_content"] = delta_reasoning_content
    if delta_tool:
        delta["tool_calls"] = delta_tool

    # The first delta of a choice names the role, as OpenAI does. Clients that
    # infer the message type from it (LangChain's ChatOpenAI) otherwise build a
    # generic chunk and drop the tool_calls.
    if include_role and delta:
        delta = {"role": "assistant", **delta}

    choice = {
        "index": generation.get("index"),
        "delta": delta,
        "finish_reason": finish_reason if not suppress_finish else None,
    }
    if not suppress_finish and finish_reason and generation.get("eos_reason"):
        choice["eos_reason"] = generation["eos_reason"]

    if logprobs:
        choice["logprobs"] = logprobs.model_dump()

    # Only one choice in a streaming chunk
    choices = [choice]
    data = {
        "id": f"chatcmpl-{request_id}",
        "object": "chat.completion.chunk",
        "created": int(time()),
        "choices": choices,
    }

    if model_name:
        data["model"] = model_name

    # Prefill progress (llama.cpp's return_progress extension) rides on an
    # otherwise empty chunk, as a top-level field beside the choices
    progress = generation.get("_prefill_progress")
    if progress:
        data["prompt_progress"] = progress

    if timings is not None:
        data["timings"] = timings.model_dump(mode="json")

    # Serialize
    s = json.dumps(data, ensure_ascii=False)  # TODO: Investigate ensure_ascii

    # Check if no data
    is_empty = not delta and not progress and not (finish_reason and not suppress_finish)
    return s, data, finish_reason, is_empty


def _compose_serialize_stream_usage_chunk(
    request_id: str,
    usage_stats: UsageStats,
    usage_index: int,
    last_finish_reason: str,
    model_name: Optional[str] = None,
    timings: Optional[Timings] = None,
) -> tuple[str, dict]:
    """
    Compose a usage chunk to send at the end of a strema
    """

    # Make sure we don't break some client with empty choices list
    delta = {}
    choice = {
        "index": usage_index,
        "delta": delta,
        "finish_reason": last_finish_reason,
    }
    choices = [choice]
    data = {
        "id": f"chatcmpl-{request_id}",
        "object": "chat.completion.chunk",
        "created": int(time()),
        "choices": choices,
        "usage": usage_stats.model_dump(mode="json"),
    }

    if model_name:
        data["model"] = model_name

    if timings is not None:
        data["timings"] = timings.model_dump(mode="json")

    # Serialize
    s = json.dumps(data, ensure_ascii=False)  # TODO: Investigate ensure_ascii
    return s, data


def _sort_tool_messages(message_dicts: List[dict]):
    """Reorder tool-result messages to match the tool call order.

    Clients may return parallel tool results in any order; some templates
    (e.g. DeepSeek-V4) render results positionally and require them in the
    order of the corresponding assistant tool_calls. Sorts each consecutive
    run of tool messages after an assistant message in place, matching by
    tool_call_id. Results with unknown IDs keep their relative order at the
    end of the run.
    """

    i = 0
    while i < len(message_dicts):
        msg = message_dicts[i]
        i += 1
        if msg.get("role") != "assistant" or not msg.get("tool_calls"):
            continue

        order = {tc["id"]: idx for idx, tc in enumerate(msg["tool_calls"]) if tc.get("id")}
        run_start = i
        while i < len(message_dicts) and message_dicts[i].get("role") == "tool":
            i += 1
        if i - run_start > 1 and order:
            run = message_dicts[run_start:i]
            run.sort(key=lambda m: order.get(m.get("tool_call_id"), len(order)))
            message_dicts[run_start:i] = run


def _expose_reasoning(message: dict):
    """
    Give an assistant message's reasoning every name a chat template may read
    it under: Qwen's read reasoning_content, Laguna's reasoning, gpt-oss's thinking.
    """

    reasoning = message.get("reasoning_content")
    if message["role"] != "assistant" or not reasoning:
        return

    message.update(dict.fromkeys(REASONING_FIELDS, reasoning))

    # Harmony renders either as a tool call's analysis message, and gpt-oss's
    # template raises if given both. llama.cpp keeps the reasoning too.
    if model.container.harmony and message.get("tool_calls"):
        message.pop("content", None)


IMAGE_OMITTED = "[Image omitted: this model cannot view images]"
IMAGE_PLACEHOLDER = "<image>"


async def format_messages_with_template(
    messages: List[ChatCompletionMessage],
    existing_template_vars: Optional[dict] = None,
    embed_images: bool = True,
):
    """
    Barebones function to format chat completion messages into a prompt. The
    messages are left as they are. With embed_images False, an image part is
    rendered as a fixed placeholder and nothing is fetched: for comparing
    renders of the same messages.
    """

    template_vars = unwrap(existing_template_vars, {})
    vision = model.container.use_vision and embed_images
    mm_embeddings = MultimodalEmbeddingWrapper() if vision else None

    # Convert all messages to a dictionary representation
    message_dicts: List[dict] = []
    omitted: List[int] = []
    for index, message in enumerate(messages):
        message_dict = message.model_dump(exclude_none=True)
        if isinstance(message.content, list):
            concatenated_content = ""
            for content in message.content:
                if content.type == "text":
                    concatenated_content += content.text
                elif not embed_images:
                    concatenated_content += IMAGE_PLACEHOLDER
                elif mm_embeddings is None:
                    # Without vision the model is told an image was there, as
                    # in the Messages API, so it doesn't answer as if it saw
                    # none. Rejecting it would fail every later turn, as the
                    # client keeps it in its history
                    concatenated_content += IMAGE_OMITTED
                    omitted.append(index)
                else:
                    await mm_embeddings.add(model.container, content.image_url.url)
                    concatenated_content += mm_embeddings.text_alias[-1]

            # The template gets the parts as one string
            message_dict["content"] = concatenated_content

        _expose_reasoning(message_dict)
        message_dicts.append(message_dict)

    if omitted:
        # Replayed history repeats the same images every turn; only new ones
        # warrant a warning
        new = omitted[-1] == len(messages) - 1
        (xlogger.warning if new else xlogger.debug)(
            "Replaced images the loaded model cannot view with placeholders",
            {"messages": ", ".join(str(index) for index in sorted(set(omitted)))},
        )

    # Pre-template: convert tool_call arguments from JSON strings to dicts.
    # OpenAI-compatible clients (Kilo, Roo, etc.) send arguments as JSON
    # strings per the OAI spec, but Qwen3-Coder's template calls
    # .items() on arguments which requires a dict/mapping.
    for msg in message_dicts:
        if msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                func = tc.get("function", {})
                args = func.get("arguments")
                if isinstance(args, str):
                    try:
                        func["arguments"] = json.loads(args)
                        # xlogger.debug("Parsed tool call", {"func": func})
                    except (json.JSONDecodeError, ValueError):
                        xlogger.warning(
                            "Failed to parse tool_call arguments JSON "
                            "string to dict, keeping as string",
                            {"args": args},
                        )

    # Sort parallel tool results into tool call order for templates that
    # render them positionally
    _sort_tool_messages(message_dicts)

    # Get all special tokens
    special_tokens_dict = model.container.get_special_tokens()

    template_vars.update({"messages": message_dicts, **special_tokens_dict})

    prompt = await model.container.prompt_template.render(template_vars)
    return prompt, mm_embeddings, template_vars


# The tag mechanism and cut logic are ported from render_jinja_template in
# huggingface/transformers (src/transformers/utils/chat_template_utils.py,
# Apache License 2.0). The trailing space is part of the tag.
# _cut_prompt_at_continue_tag uses its survival through rendering to detect
# templates that trim trailing whitespace from message content.
CONTINUE_FINAL_MESSAGE_TAG = "CONTINUE_FINAL_MESSAGE_TAG "


def _mark_continued_final_message(data: ChatCompletionRequest) -> str:
    """Validate a continue_final_message request and append the sentinel tag.

    Replaces the final message with a copy whose text ends in the sentinel
    tag, so the rendered prompt can be cut back to an unterminated assistant
    turn. Returns the final message text as it was before the tag.
    """

    def request_error(message: str) -> HTTPException:
        error_message = handle_request_error(message).error.message
        return HTTPException(422, error_message)

    if data.add_generation_prompt:
        raise request_error("continue_final_message requires add_generation_prompt to be false")

    if not data.messages:
        raise request_error("continue_final_message is set but there are no messages to continue")

    final_message = data.messages[-1].model_copy(deep=True)

    if final_message.tool_calls:
        raise request_error("continue_final_message can't continue a message with tool calls")

    if _continued_field(data) == "reasoning_content":
        if final_message.role != "assistant":
            raise request_error("Only an assistant message has reasoning to continue")
        if final_message.reasoning_content is None:
            raise request_error(
                "continue_final_message is set but the final message has no reasoning to continue"
            )
        final_text = final_message.reasoning_content
        final_message.reasoning_content = final_text + CONTINUE_FINAL_MESSAGE_TAG

        # Templates expect content, which a reply cut off during reasoning doesn't have
        final_message.content = final_message.content or ""
    elif isinstance(final_message.content, str):
        final_text = final_message.content
        final_message.content = final_message.content + CONTINUE_FINAL_MESSAGE_TAG
    elif isinstance(final_message.content, list):
        for part in reversed(final_message.content):
            if part.type == "text" and part.text is not None:
                final_text = part.text
                break
        else:
            raise request_error(
                "continue_final_message is set but the final message has "
                "no text content to continue"
            )
        # A separate final part keeps the tag after any trailing image part.
        final_message.content = final_message.content + [
            ChatCompletionTextPart(text=CONTINUE_FINAL_MESSAGE_TAG)
        ]
    else:
        raise request_error(
            "continue_final_message is set but the final message has no content to continue"
        )

    data.messages = data.messages[:-1] + [final_message]
    return final_text


async def _open_reasoning_block(
    data: ChatCompletionRequest, reasoning: str, messages: Optional[list] = None
):
    """
    Prompt for continuing reasoning that the template doesn't render, as
    Gemma 4's strips it: the generation prompt, with the reasoning block opened
    here as llama.cpp does. messages are those of the prompt, data.messages by
    default. Returns the same as format_messages_with_template.
    """

    start_token = model.container.reasoning_start_token
    end_token = model.container.reasoning_end_token

    messages = data.messages if messages is None else messages
    prompt, mm_embeddings, template_vars = await format_messages_with_template(
        messages[:-1], {**data.template_vars, "add_generation_prompt": True}
    )

    # The generation prompt may open the block itself, or open and close it to
    # skip reasoning
    start = prompt.rfind(start_token)
    if start != -1 and prompt[start + len(start_token) :].strip() in ("", end_token):
        prompt = prompt[:start]

    separator = "" if reasoning[:1].isspace() else "\n"
    return prompt + start_token + separator + reasoning, mm_embeddings, template_vars


def _cut_prompt_at_continue_tag(prompt: str, final_message_text: str) -> str:
    """Cut the rendered prompt back to the end of the continued message."""

    bare_tag = CONTINUE_FINAL_MESSAGE_TAG.strip()

    if final_message_text.strip() not in prompt or bare_tag not in prompt:
        error_message = handle_request_error(
            "continue_final_message is set but the final message does not "
            "appear in the rendered prompt. The prompt template may rewrite "
            "or drop the final message."
        ).error.message
        raise HTTPException(422, error_message)

    tag_loc = prompt.rindex(bare_tag)

    if prompt[tag_loc : tag_loc + len(CONTINUE_FINAL_MESSAGE_TAG)] == CONTINUE_FINAL_MESSAGE_TAG:
        # The template preserves trailing whitespace in message content.
        return prompt[:tag_loc]

    # The template trims trailing whitespace from message content. Trim the
    # continued message the same way so the prompt matches what the template
    # would have produced for that content by itself.
    return prompt[:tag_loc].rstrip()


# What templates call keeping reasoning on turns before the last user message.
# llama.cpp sets the same four by default.
PRESERVE_REASONING_VARS = {
    "preserve_thinking": True,
    "clear_thinking": False,
    "truncate_history_thinking": False,
    "drop_thinking": False,
}


def resolve_template_vars(data: ChatCompletionRequest, container) -> dict:
    """
    Merge chat template variables from all sources. Priority, lowest to
    highest: PRESERVE_REASONING_VARS if there's reasoning to preserve, the
    model's template_vars_default, the request's reasoning object, the
    request's flat reasoning_effort/enable_thinking/verbosity fields, the
    request's template_vars, then the model's template_vars_force.
    """

    request_vars = {}

    # OpenRouter / OpenAI Responses style reasoning object;
    # reasoning.max_tokens is consumed by _resolve_reasoning_budget instead
    if data.reasoning is not None:
        if data.reasoning.enabled is not None:
            request_vars["enable_thinking"] = data.reasoning.enabled
        if data.reasoning.effort is not None:
            request_vars["reasoning_effort"] = data.reasoning.effort

    # Flat fields take precedence over the reasoning object
    if data.reasoning_effort is not None:
        request_vars["reasoning_effort"] = data.reasoning_effort
    if data.enable_thinking is not None:
        request_vars["enable_thinking"] = data.enable_thinking
    if data.verbosity is not None:
        request_vars["verbosity"] = data.verbosity

    request_vars.update(data.template_vars)

    # With no reasoning to keep, these would only give earlier turns empty
    # reasoning blocks, as Qwen 3.6's and DeepSeek V4's templates do
    has_reasoning = any(message.reasoning_content for message in data.messages)

    return {
        **(PRESERVE_REASONING_VARS if has_reasoning else {}),
        **container.template_vars_default,
        **request_vars,
        **container.template_vars_force,
    }


def request_template_vars(data: ChatCompletionRequest, container) -> dict:
    """Everything a request passes to the chat template, other than its messages."""

    return {
        **resolve_template_vars(data, container),
        "add_generation_prompt": data.add_generation_prompt,
        "tools": data.model_dump()["tools"],
        "functions": data.functions,
    }


def normalize_message_roles(data: ChatCompletionRequest):
    """
    Map the OpenAI "developer" role onto "system". Most chat templates only know
    system/user/assistant/tool and raise on anything else; the templates that do
    handle "developer" (Harmony) treat it the same as system.
    """

    for message in data.messages:
        if message.role == "developer":
            message.role = "system"


def tool_choice_instruction(data: ChatCompletionRequest) -> Optional[str]:
    """
    The instruction that applies a chat completion's tool_choice for this reply
    (see _with_turn_instruction), as the Messages API does: every tool stays in
    the prompt, which renders them first, so dropping some would change the
    prompt from its start and lose its cache. None for "auto". A choice the
    tools can't satisfy is a 400, as in the OpenAI API.
    """

    choice = data.tool_choice
    names = [tool.function.name for tool in data.tools or []]

    def request_error(message: str) -> HTTPException:
        return HTTPException(400, handle_request_error(message, exc_info=False).error.message)

    if isinstance(choice, NamedToolChoice):
        name = choice.function.name
        if name not in names:
            raise request_error(f"tool_choice: tool '{name}' is not in tools.")
        return f"Call the {name} tool in this response."
    if choice == "required":
        if not names:
            raise request_error('tool_choice: "required" needs at least one tool.')
        return "Call one of the available tools in this response."
    if choice == "none" and names:
        return "Do not call any tools in this response; reply with text only."
    return None


def forced_tool_choice(choice) -> bool:
    """Whether a tool_choice forces a call: "required", or a named tool."""

    return choice == "required" or isinstance(choice, NamedToolChoice)


def release_text_constraints(data: ChatCompletionRequest, forced: Optional[bool] = None):
    """
    Under a forced tool_choice the reply is a tool call, which an output
    constraint for text would make impossible: a JSON grammar refuses the
    tool tag, and a retry meets the same grammar. As in the OpenAI API, where
    response_format governs text replies, none is applied then, whether the
    request or a sampler default sets it.

    A constraint the server forces (a sampler override with force) stays, as
    forced overrides do: whether it leaves room for the call depends on the
    grammar, and if it doesn't, the reply fails as not following the choice.

    forced says whether the choice forces a call; by default it is read from
    data.tool_choice (the Messages API, which checks calls itself, passes it).
    """

    if forced is None:
        forced = forced_tool_choice(data.tool_choice)
    if not forced:
        return
    dropped = [
        name
        for name in ("json_schema", "regex_pattern", "grammar_string")
        # An empty schema ({}) constrains too: to any JSON value
        if (data.json_schema is not None if name == "json_schema" else getattr(data, name))
        and data.param_source(name) != "forced"
    ]
    if dropped:
        xlogger.warning(
            f"Not applying {', '.join(dropped)}: under a forced tool_choice the reply is "
            "a tool call"
        )
        for name in dropped:
            setattr(data, name, None)


def _append_instruction(message: ChatCompletionMessage, text: str) -> ChatCompletionMessage:
    """A copy of a user message with the instruction at its end."""

    content = message.content
    if isinstance(content, list):
        content = content + [ChatCompletionTextPart(text=TURN_SEPARATOR + text)]
    else:
        content = (content + TURN_SEPARATOR if content else "") + text
    return message.model_copy(update={"content": content})


async def _with_turn_instruction(data: ChatCompletionRequest, text: str) -> list:
    """
    The request's messages with an instruction for this reply only, after
    everything the client sends again, so the prompt before it (tools,
    system prompt, history) and its cache are unchanged: appended to the
    final user message, or added as one (after tool results, say). A
    continued assistant message stays last. data.messages is left as it is.

    Some templates render the turns before the latest user message
    differently, as Qwen's with preserve_thinking false and GLM's with
    clear_thinking drop their reasoning, and some refuse a user message
    after tool results. An added message is used only where the rendered
    history stays the same: a user message, or else a system message, which
    templates don't count as a new query. Failing both, the instruction goes
    at the end of the latest user message: the prompt from there then
    changes with the choice, so a request with another choice reuses the
    cache only up to that message. It never goes inside a tool result, where
    models take it for tool output: a named choice there was followed in 6 of
    24 tries by Qwen 3.8 and 1 of 8 by DeepSeek V4.1, against 22 of 24 and 8
    of 8 as a system message. With no user message, a template that takes
    an added one gets it though the history renders differently; otherwise
    the prompt goes without: a forced choice is still checked on the reply.
    """

    messages = data.messages
    index = len(messages) - 1 if data.continue_final_message else len(messages)
    previous = messages[index - 1] if index > 0 else None
    if previous is not None and previous.role == "user":
        return messages[: index - 1] + [_append_instruction(previous, text)] + messages[index:]

    history_vars = {**data.template_vars, "add_generation_prompt": False}

    async def probe(probe_messages):
        try:
            rendered, _, _ = await format_messages_with_template(
                probe_messages, history_vars, embed_images=False
            )
            return rendered
        except Exception:
            # The template refuses this turn sequence, perhaps a user message
            # after tool results
            return None

    # With no history before it (a continued reply alone) there is none to keep
    history = await probe(messages[:index]) if index else ""
    added = {}
    for role in ("user", "system"):
        added[role] = (
            messages[:index] + [ChatCompletionMessage(role=role, content=text)] + messages[index:]
        )
        extended = await probe(added[role][: index + 1])
        # Many templates render only a leading system message and skip any
        # other without an error: the added turn must show up after the history
        if (
            extended is not None
            and history is not None
            and extended.startswith(history)
            and text in extended[len(history) :]
        ):
            return added[role]
        if role == "user":
            takes_user = extended is not None and text in extended

    latest = next((i for i in range(index - 1, -1, -1) if messages[i].role == "user"), None)
    if latest is not None:
        xlogger.debug(
            "The template refuses or renders the history differently with the tool_choice "
            "instruction after it; the instruction goes at the end of the latest user message"
        )
        return (
            messages[:latest]
            + [_append_instruction(messages[latest], text)]
            + messages[latest + 1 :]
        )
    if takes_user:
        return added["user"]
    # Nowhere the template takes it: the prompt goes without, and the reply
    # is still checked
    xlogger.warning(
        "The template refuses a user message after this history, which has no earlier "
        "one to take the tool_choice instruction; the prompt goes without it"
    )
    return messages


# Between a user message and an instruction appended to it, as in the Messages API
TURN_SEPARATOR = "\n\n"


async def apply_chat_template(data: ChatCompletionRequest, turn_instruction: Optional[str] = None):
    """
    Compile the prompt and get any additional stop strings from the template.
    Template stop strings can be overriden by sampler overrides if force is true.

    turn_instruction, when given, is added to the prompt for this reply alone
    (see _with_turn_instruction): the chat and Messages endpoints apply
    tool_choice with it.
    """

    normalize_message_roles(data)

    try:
        data.template_vars = request_template_vars(data, model.container)

        continued_message_text = None
        original_final_message = None
        if data.continue_final_message:
            original_final_message = data.messages[-1] if data.messages else None
            continued_message_text = _mark_continued_final_message(data)

        messages = data.messages
        if turn_instruction:
            messages = await _with_turn_instruction(data, turn_instruction)

        continues_reasoning = _continued_field(data) == "reasoning_content"
        prompt, mm_embeddings, template_vars = await format_messages_with_template(
            messages, data.template_vars
        )

        if continued_message_text is not None and not continues_reasoning:
            # The final message's content as rendered, sentinel tag last, for
            # the start_in_reasoning guess (found by the tag: tool results
            # are sorted before rendering)
            continued = next(
                m["content"]
                for m in reversed(template_vars["messages"])
                if isinstance(m.get("content"), str)
                and m["content"].endswith(CONTINUE_FINAL_MESSAGE_TAG)
            )
            data._continued_text = continued.removesuffix(CONTINUE_FINAL_MESSAGE_TAG)

        if continued_message_text is not None:
            if (
                continues_reasoning
                and model.container.reasoning
                and CONTINUE_FINAL_MESSAGE_TAG.strip() not in prompt
            ):
                prompt, mm_embeddings, template_vars = await _open_reasoning_block(
                    data, continued_message_text, messages
                )
            else:
                prompt = _cut_prompt_at_continue_tag(prompt, continued_message_text)

            # Restore the caller's final message so request logs and dumps
            # don't show the sentinel tag
            data.messages = data.messages[:-1] + [original_final_message]

        # Append response prefix if present. With continue_final_message it
        # extends the continued turn.
        if data.response_prefix:
            if data.add_generation_prompt or data.continue_final_message:
                prompt += data.response_prefix
            else:
                xlogger.warning(
                    "Could not add response prefix because add_generation_prompt is False"
                )

        # Removes the starting BOS token if the model adds one
        # This is to prevent add_bos_token from adding multiple bos tokens
        bos_token = template_vars.get("bos_token")
        if bos_token and model.container.hf_model.add_bos_token() and prompt.startswith(bos_token):
            prompt = prompt.removeprefix(bos_token)

        return prompt, mm_embeddings

    except KeyError as exc:
        error_message = handle_request_error(
            "Could not find a Conversation from prompt template "
            f"'{model.container.prompt_template.name}'. "
            "Check your spelling?",
        ).error.message

        raise HTTPException(400, error_message) from exc
    except TemplateError as exc:
        # The template rejected the request (e.g. an unsupported reasoning_effort),
        # which is a client error rather than a server fault, so no traceback
        error_message = handle_request_error(
            f"TemplateError: {str(exc)}", exc_info=False
        ).error.message

        raise HTTPException(400, error_message) from exc


def _call_names(call) -> list:
    """The tools a call (an OAI dict, or an UnparsedCall) calls."""

    return call.names if isinstance(call, UnparsedCall) else [call["function"]["name"]]


# The delta field each text channel streams in
_DELTA_FIELDS = {REASONING: "delta_reasoning_content", CONTENT: "delta_content"}


def _append_text_frame(frames: list, key: str, text: str, logprobs: Optional[list] = None):
    """
    Add text to a chunk's frames: to the last frame if it carries the same
    field, otherwise as a new frame. Reasoning, content and tool call deltas
    each get their own frames, in the order they were generated. The token
    logprobs of the text ride with it, under "_logprobs".
    """

    if not text:
        return
    if frames and key in frames[-1]:
        frames[-1][key] += text
    else:
        frames.append({key: text})
    if logprobs:
        frames[-1].setdefault("_logprobs", []).extend(logprobs)


def _frame_packet(index: int, frame: dict) -> dict:
    """A frame as a stream packet for one choice, its logprobs as logprob_response."""

    packet = {"index": index, **frame}
    logprobs = packet.pop("_logprobs", None)
    if logprobs:
        packet["logprob_response"] = ChatCompletionLogprobs(content=logprobs)
    return packet


class _ChoiceOutput:
    """
    One choice's output, routed from the parser's channel events into frames in
    the order generated: reasoning and content text (never both in one frame, as
    clients treat the first content delta as the phase transition) and, with a
    delta streamer, tool call fragments. A streaming response sends each chunk's
    frames and a non-streaming one concatenates them, so both carry the same
    output.

    Tool call text is resolved one run at a time, a run being the tool text
    between other output (one or more call blocks): when output resumes, or at
    the finish. Each run is parsed strictly (_parse_run), and its calls,
    malformed ones included, wait in order for the finish, which settles which
    go out (a forced tool_choice, parallel_tool_calls). If one that would go
    out doesn't parse, none does, and every run is output as text where it
    stood, on the text channel it interrupted (the parser marks phase changes
    with empty events, so this holds even with no text between a reasoning tag
    and a call). Calls are made only by a generation that ended on its own:
    one cut off by the token limit, a cancel or loop detection may end inside
    a call, which a client must not run. It keeps its finish reason, as the
    Messages API keeps max_tokens, and its runs are output as text instead.
    Output after a run waits for the finish, as in the Messages API, so the
    run's text, if output, stands where it was written. So a finish reason of
    tool_calls always comes with calls, and no output is lost or reordered.
    """

    def __init__(
        self,
        tool_format: Optional[str],
        label: str,
        param_types: Optional[dict] = None,
        streamer=None,
        start_in_reasoning: bool = False,
        tool_choice=None,
        parallel: bool = True,
        tool_names: Optional[list] = None,
    ):
        self.tool_format = tool_format
        self.label = label
        self.param_types = param_types
        self.streamer = streamer

        # tool_choice, applied by an instruction in the prompt and checked
        # here: with a named tool, calls to others are dropped once it is
        # called; parallel False keeps only the first call
        self.named = tool_choice.function.name if isinstance(tool_choice, NamedToolChoice) else None
        self.required = tool_choice == "required" or self.named is not None
        self.parallel = parallel
        # The tools a forced choice lets the model call: the named one, or any
        # of the request's. None when the choice isn't forced
        self.allowed = None
        if self.named:
            self.allowed = {self.named}
        elif self.required:
            self.allowed = set(tool_names or ())

        # The frames produced since the last take_frames()
        self.frames: list[dict] = []

        # The text channel output last went to: the one a run of tool text interrupts
        self.channel = REASONING if start_in_reasoning else CONTENT

        self.tool_text = ""  # all tool text, for the streamer's cross-check
        self.run = ""  # the open run
        self.run_streamed = False  # whether the streamer emitted fragments for it
        # The calls of closed runs, as parsed (not streamed): OAI dicts, and
        # UnparsedCall for those that don't parse
        self.calls: list = []
        # Calls that didn't parse and kept the reply from making calls
        self.unparsed: list = []

        # Output from the first run that made calls on, as (channel, text,
        # is_run, logprobs), held until the finish says whether those calls
        # are made
        self.deferred: list = []

        # Content token logprobs not yet matched with text (a JSON answer's
        # stripped lead has none): they go with the next content text
        self.logprobs: list = []

    def feed(self, events: list, logprobs: Optional[list] = None):
        """
        Route a chunk's (channel, text) events. logprobs has a list for each
        event, the logprobs of its content text (iter_generation_events holds
        back those of text the parser holds): they go with that text.
        """

        for index, (channel, text) in enumerate(events):
            if logprobs and logprobs[index]:
                self.logprobs += logprobs[index]
            if channel == TOOL:
                self.tool_text += text
                self.run += text
                if self.streamer is not None:
                    deltas = self.streamer.feed(text)
                    if deltas:
                        self.run_streamed = True
                        self.frames.append({"delta_tool_calls": deltas})
            else:
                # An empty event marks a phase change: it closes the run all the
                # same, and says which channel the next one interrupts
                self._close_run()
                self._emit(channel, text)
                self.channel = channel

    def take_frames(self) -> list:
        """The frames produced since the last call."""

        frames, self.frames = self.frames, []
        return frames

    def finish(self, finish_reason: str) -> tuple[list, str]:
        """
        Settle the choice at its finish. Returns (calls, finish_reason): the
        calls to send in OAI format (none if they were streamed as fragments)
        and the choice's finish reason.
        """

        # A cut-off generation may end inside a call: the open run is output
        # as text, unparsed
        self._close_run(parse=finish_reason == "stop")
        calls, finish_reason = self._settle(finish_reason)
        self._check_choice(calls, finish_reason)

        # The held output goes out in order, with the text of runs whose calls
        # aren't made (nor that of calls past the first with parallel False)
        for channel, text, is_run, logprobs in self.deferred:
            if not (is_run and calls):
                _append_text_frame(self.frames, _DELTA_FIELDS[channel], text, logprobs)
        self.deferred = []
        return calls, finish_reason

    def take_logprobs(self) -> list:
        """Logprobs no text came for: content tokens whose text was never output."""

        logprobs, self.logprobs = self.logprobs, []
        return logprobs

    def _emit(self, channel: str, text: str, is_content_text: bool = True):
        if not text:
            return
        logprobs = []
        if channel == CONTENT and is_content_text:
            logprobs, self.logprobs = self.logprobs, []
        if self.deferred:
            self.deferred.append((channel, text, False, logprobs))
        else:
            _append_text_frame(self.frames, _DELTA_FIELDS[channel], text, logprobs)

    def _close_run(self, parse: bool = True):
        run, streamed = self.run, self.run_streamed
        self.run, self.run_streamed = "", False

        # A streamed run is out already, as call fragments
        if not run or streamed:
            return

        if parse:
            # Malformed calls stay in order with the others until the finish
            # settles which go out (_settle): one that would go out means none
            # does, wherever it stands
            self.calls += self._parse_run(run)
            self.deferred.append((self.channel, run, True, []))
            return

        # Tool text: no content tokens' logprobs belong to it
        self._emit(self.channel, run, is_content_text=False)

    def _parse_run(self, run: str) -> list:
        """
        A run's calls, parsed strictly, as the Messages and Responses APIs parse
        them (parse_tool_run): OAI dicts for the calls that parse and whose
        arguments are a JSON object, UnparsedCall for the others. A malformed
        call that won't go out (to a tool a forced choice leaves out, or past
        the first with parallel_tool_calls false) is dropped like the others.
        """

        try:
            parsed = parse_tool_run(run, self.tool_format, self.param_types)
        except Exception as exc:
            # No single call to put the failure on
            names = [call.function.name for call in parse_toolcalls(run, self.tool_format)]
            return [UnparsedCall(names, exc)]

        calls = []
        for call in parsed:
            if not isinstance(call, UnparsedCall):
                try:
                    arguments = json.loads(call.function.arguments)
                except ValueError:
                    arguments = None
                if not isinstance(arguments, dict):
                    error = ValueError(f"arguments for {call.function.name} are not a JSON object")
                    call = UnparsedCall([call.function.name], error)
                else:
                    call = call.model_dump(mode="json")
            calls.append(call)

        valid = [call for call in calls if not isinstance(call, UnparsedCall)]
        if valid:
            xlogger.info(
                f"{self.label}: parsed {len(valid)} tool call{'' if len(valid) == 1 else 's'} "
                f"({self.tool_format})",
                {"tool_format": self.tool_format, "parsed": valid},
            )
        return calls

    def _settle(self, finish_reason: str) -> tuple[list, str]:
        if not self.tool_text:
            return [], finish_reason

        streamed = self.streamer is not None and self.streamer.emitted
        if streamed:
            names = self.streamer.names
            xlogger.info(
                f"{self.label}: streamed {len(names)} tool call"
                f"{'' if len(names) == 1 else 's'} ({self.tool_format}): " + ", ".join(names)
            )

        if finish_reason != "stop":
            if streamed:
                message = "after streaming tool calls; the last call may be incomplete"
            else:
                message = "inside or after a tool call, so no call is made"
            xlogger.warning(
                f"{self.label}: generation ended with finish_reason {finish_reason} {message}",
                {"tool_format": self.tool_format, "tool_text": self.tool_text},
            )
            return [], finish_reason

        if streamed:
            # The client assembles the streamed calls itself. They are complete
            # only if the end-of-stream parse finds the same calls: a stop string
            # can end the generation inside one
            if self.streamer.verify(self.tool_text, self.label):
                return [], "tool_calls"
            xlogger.warning(
                f"{self.label}: the streamed tool calls are incomplete, so the finish "
                "reason stays stop"
            )
            return [], finish_reason

        if self.calls:
            calls = self._forced_calls(self.calls)
            if not self.parallel and len(calls) > 1:
                xlogger.warning(
                    f"{self.label}: keeping the first of {len(calls)} tool calls, as "
                    "parallel_tool_calls is false"
                )
                calls = calls[:1]
            unparsed = [call for call in calls if isinstance(call, UnparsedCall)]
            if unparsed:
                # A call that would go out doesn't parse. The other APIs fail such
                # a reply; here, as for any tool text that doesn't parse, no call
                # is made and the text is output as is
                self.unparsed += unparsed
                xlogger.warning(
                    f"{self.label}: a tool call could not be parsed ({self.tool_format}): "
                    + "; ".join(str(call.error) for call in unparsed)
                    + "; no call is made and the tool text is output as is",
                    {"tool_format": self.tool_format, "tool_text": self.tool_text},
                )
                return [], finish_reason
            # Numbered within the choice, as OpenAI does
            for index, call in enumerate(calls):
                call["index"] = index
            self.calls = calls
            return calls, "tool_calls"

        return [], finish_reason

    def _forced_calls(self, calls: list) -> list:
        """
        The calls a forced tool_choice lets out: those to the tools it allows,
        and one alone for a named tool, as the OpenAI API makes. The client
        must not run a tool it didn't choose, or a forced one twice. A reply
        with no allowed call fails (ToolChoiceError), as the prompt instruction
        makes the choice likely, not certain.
        """

        if self.allowed is None:
            return calls

        names = [name for c in calls for name in _call_names(c)]
        # A malformed call that names no tool might be one the choice allows
        kept = [
            c for c in calls if not _call_names(c) or any(n in self.allowed for n in _call_names(c))
        ]
        if not kept:
            raise ToolChoiceError(
                f"tool_choice {self._choice_text()}, but the model called " + ", ".join(names)
            )
        if self.named:
            kept = kept[:1]
        if len(kept) < len(calls):
            dropped = [n for c in calls if not any(c is k for k in kept) for n in _call_names(c)]
            xlogger.warning(
                f"{self.label}: dropping the calls to {', '.join(dropped)}, as tool_choice "
                + self._choice_text()
            )
        return kept

    def _choice_text(self) -> str:
        if self.named:
            return f"named {self.named}"
        return "required one of " + ", ".join(sorted(self.allowed))

    def _check_choice(self, calls: list, finish_reason: str):
        """
        Fail a reply that ended on its own without the call a forced
        tool_choice requires (_forced_calls fails one with only calls it
        doesn't allow). A reply cut off before its end keeps its finish.
        """

        if self.required and finish_reason == "stop":
            names = sorted({name for call in self.unparsed for name in call.names})
            if self.unparsed:
                what = f"its call to {', '.join(names)}" if names else "its tool call"
                raise ToolChoiceError(
                    f"tool_choice {self._choice_text()}, but {what} could not be parsed"
                )
            raise ToolChoiceError(f"tool_choice {self._choice_text()}, but the model called none")


def _resolve_reasoning_budget(data: ChatCompletionRequest, mc) -> tuple[Optional[int], str]:
    """
    Resolve the reasoning token budget and forced message from the request and
    model config. Following llama.cpp, a negative budget at any level means
    "unset" and defers to the next source; the resolved budget is either None
    (unlimited) or >= 0.
    """

    def normalize(budget):
        return None if budget is None or budget < 0 else budget

    budget = normalize(data.reasoning_budget_tokens)
    if budget is None and data.reasoning is not None:
        budget = normalize(data.reasoning.max_tokens)
    if budget is None:
        budget = normalize(mc.reasoning_budget_tokens)

    message = data.reasoning_budget_message
    if message is None:
        message = mc.reasoning_budget_message

    return budget, message or ""


def _reasoning_budget_injection(mc, message: str) -> Optional[str]:
    """
    Text forced into the output stream to end the reasoning phase: the budget
    message followed by the tokens that transition the active reasoning format
    to final content. None if the model has no reasoning format to end.
    """

    if mc.harmony:
        suffix = "<|end|><|start|>assistant<|channel|>final<|message|>"
    elif mc.muse_glimmer:
        suffix = "<|eom|><|start|>assistant to=user<|message|>"
    elif mc.reasoning and mc.reasoning_start_token and mc.reasoning_end_token:
        suffix = mc.reasoning_end_token
    else:
        return None

    return message + suffix


async def iter_generation_events(
    request_id,
    prompt,
    params,
    start_in_reasoning_mode,
    mm_embeddings=None,
    disconnect_handler=None,
    label=None,
    include_progress=False,
):
    """Yield ordered channel fragments and unmodified backend termination/usage."""
    mc = model.container
    label = label or f"request {request_id}"

    # A continued message is left open by the prompt, its header already passed
    initial_channel = None
    if params.continue_final_message:
        initial_channel = REASONING if start_in_reasoning_mode else CONTENT

    if mc.harmony:
        # Harmony messages carry their own channel structure, superseding the
        # reasoning and tool format settings
        tool_format = "harmony"
        use_think = False
        use_tool = False
        parser = HarmonyStreamParser(initial_channel, mark_phases=True)
    elif mc.muse_glimmer:
        # Same for Muse Glimmer, with recipients in place of channels
        tool_format = "muse_glimmer"
        use_think = False
        use_tool = False
        parser = GlimmerStreamParser(initial_channel, mark_phases=True)
    else:
        tool_format = mc.tool_format
        t_tool_start, t_tool_end = get_toolcall_tags(tool_format)
        use_tool = params.tool_choice != "none" and bool(t_tool_start)

        use_think = mc.reasoning and bool(mc.reasoning_start_token)

        parser = TagStreamParser(
            reasoning_start=mc.reasoning_start_token if use_think else None,
            reasoning_end=mc.reasoning_end_token if use_think else None,
            tool_start=t_tool_start if use_tool else None,
            tool_end=t_tool_end if use_tool else None,
            start_in_reasoning=start_in_reasoning_mode,
            tool_calls_in_reasoning=mc.tool_calls_in_reasoning,
            # Empty events mark phase changes, for consumers that route
            # tool call text back to text (see _ChoiceOutput); others skip them
            mark_phases=True,
        )

    # Reasoning budget: when the reasoning phase exceeds the budget, force
    # end-of-reasoning tokens into the output stream so the model answers
    # with what it has. The injected text arrives as regular output, so the
    # parser transitions out of reasoning on its own.
    budget, budget_message = _resolve_reasoning_budget(params, mc)
    budget_injection = None
    if budget is not None:
        budget_injection = _reasoning_budget_injection(mc, budget_message)
        if budget_injection is None:
            xlogger.debug(
                "A reasoning budget was requested but the model has no reasoning format; ignoring."
            )
    # Reasoning continued from the request counts as spent, as in llama.cpp
    reasoning_tokens = 0
    if budget_injection is not None and _continued_field(params) == "reasoning_content":
        reasoning_tokens = len(mc.encode_tokens(params.messages[-1].reasoning_content or ""))

    # The backend holds one set of sampler settings for reasoning and one for
    # content (which alone carries any grammar); it's told here when the
    # response moves between the two
    phase_applied = parser.in_reasoning

    # With messages to get through first, any grammar waits for the content's
    channel_parser = None
    if isinstance(parser, ChannelStreamParser) and not parser.in_content:
        channel_parser = parser

    # A JSON answer may be preceded by the blank line models put after their
    # reasoning (the grammar allows it); the client gets the JSON alone
    strip_content_lead = params.json_schema is not None

    # With tool_choice "none" no call may come out. The tag parser is then
    # given no tool tags, so a call the model writes stays text; a channel
    # format's tool messages are turned back into text here, on the text
    # channel they interrupt (which the parser marks before each)
    tools_off = params.tool_choice == "none" and isinstance(parser, ChannelStreamParser)
    text_channel = REASONING if start_in_reasoning_mode else CONTENT

    # Logprobs follow the parser one token at a time, so that each goes with
    # the content text it makes up, however the backend chunks the output. A
    # unit is (logprobs, text): a token and its text, a token that holds part of
    # a character joined with the one that completes it. Fed, it becomes
    # [logprobs, text, clean, rest]: clean if no tag took part of its text, rest
    # the length of its text not yet output. An event is (channel, text, spans),
    # the spans (logprobs, length, clean) making up its text exactly, so text
    # dropped from it (a JSON answer's lead) takes its own tokens along. Only
    # clean spans of content text give their logprobs

    # Units whose text the parser holds back (the possible start of a tag, or
    # whitespace after the reasoning): they wait for the feed that outputs it
    held_units = []

    def entry_bytes(entry) -> bytes:
        return bytes(entry.bytes) if entry.bytes is not None else (entry.token or "").encode()

    def keep_text(units, length, from_end):
        """The units making up length characters from one end of their text; a
        token cut in two stands for neither part."""
        ordered = list(reversed(units)) if from_end else units
        kept, used = [], 0
        for entries, piece in ordered:
            if used + len(piece) <= length:
                kept.append((entries, piece))
                used += len(piece)
                continue
            if used < length:
                part = piece[len(piece) - (length - used) :] if from_end else piece[: length - used]
                kept.append(([], part))
            break
        return list(reversed(kept)) if from_end else kept

    def chunk_units(text, entries):
        """
        The chunk's text split at its tokens, as units. When the tokens make up
        more than the text, as with a stop string or token healing, only those
        of the text count; otherwise the text goes out as one unit without
        logprobs.
        """
        if not entries:
            return [([], text)] if text else []
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        units, group = [], []
        for entry in entries:
            group.append(entry)
            piece = decoder.decode(entry_bytes(entry))
            if piece:
                units.append((group, piece))
                group = []
        rest = decoder.decode(b"", final=True)
        if group or rest:
            units.append((group, rest))
        joined = "".join(piece for _, piece in units)
        if joined == text:
            return units
        if joined.startswith(text):
            # Ended by a stop string, which isn't output
            return keep_text(units, len(text), from_end=False)
        if joined.endswith(text):
            # Token healing: the first token's text begins in the prompt
            return keep_text(units, len(text), from_end=True)
        return [([], text)] if text else []

    def split_held(units):
        """
        (the released units, those of the text the parser holds, how much of the
        first held unit's text came out): the held text is the end of the text
        fed, the last units' text.
        """
        kept, chars = len(units), 0
        while kept and chars < parser.held:
            kept -= 1
            chars += units[kept][3]
        out = max(chars - parser.held, 0)
        if out:
            # Its token goes with the text that completes it, not this
            units[kept][3] -= out
        return units[:kept], units[kept:], out

    def lay(events, spans):
        """events as (channel, text, spans), the spans laid over their text in order."""
        if sum(length for _, length, _ in spans) != sum(len(sub) for _, sub in events):
            # Not the text the units make up: none of it gets logprobs
            spans = [([], sum(len(sub) for _, sub in events), False)]
        out = []
        for channel, sub in events:
            covered, need = [], len(sub)
            while need and spans:
                entries, length, clean = spans[0]
                if length <= need:
                    covered.append(spans.pop(0))
                    need -= length
                else:
                    covered.append(([], need, False))
                    spans[0] = ([], length - need, False)
                    need = 0
            out.append((channel, sub, covered if channel == CONTENT else []))
        return out

    def released_spans(released, out):
        spans = [(u[0], u[3], u[2]) for u in released]
        return spans + [([], out, False)] if out else spans

    def feed(units):
        """The events of feeding the units' text to the parser, unit by unit."""
        nonlocal held_units
        laid = []
        for entries, piece in units:
            old, held_before = held_units, parser.held
            events = parser.feed(piece)
            # The tag's text is this token's, all or in part: it stands for none
            # of the text, even what the parser holds of it to output later
            unit = [entries, piece, not parser.saw_tag, len(piece)]
            if not parser.saw_tag:
                released, held_units, out = split_held([*old, unit])
                laid += lay(events, released_spans(released, out))
                continue
            # The held text comes first: as much as came out before the tag is
            # its units', the rest went into the tag. The text after it is this
            # token's, all of it
            spans, left = [], parser.held_out if held_before else 0
            for held in old:
                if left <= 0:
                    break
                length = min(held[3], left)
                spans.append((held[0], length, held[2] and length == held[3]))
                left -= length
            _, held_units, _ = split_held([*old, unit])
            output = sum(len(sub) for _, sub in events)
            given = sum(length for _, length, _ in spans)
            laid += lay(events, spans + [([], output - given, False)] if output > given else spans)
        return laid

    def flush():
        """The events of the text the parser holds at the end, which comes out."""
        nonlocal held_units
        events = parser.finish()
        # Held whitespace after the reasoning is dropped: it stays held
        released, held_units, out = split_held(held_units)
        return lay(events, released_spans(released, out))

    def merge(events):
        merged = []
        for channel, sub, units in events:
            if merged and merged[-1][0] == channel:
                merged[-1] = (channel, merged[-1][1] + sub, merged[-1][2] + units)
            else:
                merged.append((channel, sub, units))
        return merged

    def tools_as_text(events):
        nonlocal text_channel
        if not tools_off:
            return events
        converted = []
        for channel, sub, units in events:
            if channel == TOOL:
                channel = text_channel
            else:
                text_channel = channel
            converted.append((channel, sub, units))
        return converted

    def strip_lead(events):
        nonlocal strip_content_lead
        if not strip_content_lead:
            return events
        stripped = []
        for channel, sub, spans in events:
            # An empty event is a phase marker, kept as it is
            if channel == CONTENT and strip_content_lead and sub:
                lead = len(sub) - len(sub.lstrip())
                sub = sub[lead:]
                strip_content_lead = not sub
                if not sub:
                    continue
                # The stripped text's tokens go with it, as does one cut in two
                while spans and lead > 0:
                    lead -= spans[0][1]
                    spans = spans[1:]
            stripped.append((channel, sub, spans))
        return stripped

    def packet(events):
        """The events as consumers get them, and a list of logprobs for each."""
        events = strip_lead(tools_as_text(merge(events)))
        return (
            [(channel, sub) for channel, sub, _ in events],
            [
                [entry for entries, _, clean in spans if clean for entry in entries]
                for _, _, spans in events
            ],
        )

    finished = False
    new_generation = None
    try:
        new_generation = mc.stream_generate(
            request_id,
            prompt,
            params,
            disconnect_handler,
            mm_embeddings,
            reasoning_phase=phase_applied,
            channel_parser=channel_parser,
            label=label,
        )
        async for generation in new_generation:
            # Prefill progress events carry no text; pass them through only
            # to callers that forward them to a stream
            if "_prefill_progress" in generation:
                if include_progress:
                    yield {"generation": generation, "progress": True}
                continue

            text = generation.get("text", "")
            finish_reason = generation.get("finish_reason")

            events = feed(chunk_units(text, generation.get("logprobs_content")))
            if finish_reason:
                events += flush()
                finished = True
            events, spans = packet(events)

            if parser.in_reasoning != phase_applied and not finish_reason:
                # Retried on the next chunk if the backend can't switch yet
                if mc.set_generation_phase(request_id, parser.in_reasoning):
                    phase_applied = parser.in_reasoning

            # Count reasoning tokens and force the end of the reasoning phase
            # when the budget is exhausted. Attribution is approximate: a
            # chunk counts as reasoning if the parser is still in reasoning
            # after consuming it, and the injection lands a few tokens late
            # (tokens sampled ahead of this consumer precede it).
            if budget_injection is not None and parser.in_reasoning and not parser.in_tool:
                reasoning_tokens += len(generation.get("token_ids") or [])
                if reasoning_tokens >= budget:
                    if mc.constrain_generation_output(request_id, budget_injection):
                        xlogger.debug(
                            f"Reasoning budget of {budget} tokens exhausted; "
                            "forcing the end of the reasoning phase.",
                            {"injection": budget_injection},
                        )
                    budget_injection = None

            yield {
                "generation": generation,
                "events": events,
                "tool_format": tool_format,
                "use_tool": use_tool,
                # A list for each event: the logprobs of its content text
                "logprobs": spans,
            }
            if finish_reason:
                break

        if not finished:
            # The generation ended without a finish (its job cancelled): the
            # text the parser holds back, as the possible start of a tag, is
            # output all the same, as a last packet without a finish reason
            events, spans = packet(flush())
            if events:
                yield {
                    "generation": {},
                    "events": events,
                    "tool_format": tool_format,
                    "use_tool": use_tool,
                    "logprobs": spans,
                }
    finally:
        if new_generation is not None:
            await new_generation.aclose()


async def _chat_stream_collector(
    task_idx: int,
    gen_queue: asyncio.Queue | None,
    request_id: str,
    prompt: str,
    params: ChatCompletionRequest,
    start_in_reasoning_mode: bool,
    mm_embeddings: Optional[MultimodalEmbeddingWrapper] = None,
    streaming_mode: bool = True,
    disconnect_handler: DisconnectHandler = None,
    label: Optional[str] = None,
):
    """
    Starts a request on the backend and collects generations while tracking phase, for a single
    choice.

    In streaming mode, emits chunks of text to be emitted as deltas to the client, divided into
    reasoning/content/tool phases (see _ChoiceOutput). Tool calls are sent with the last chunk,
    or, on a model loaded with stream_tool_arguments, as fragments while they are generated for
    formats with a delta streamer.

    In non-streaming mode, collects everything with the same logic but then emits a single
    response packet at the end, to be combined with any other choices (for n>1 requests) and
    sent together to the client.
    """

    label = label or f"request {request_id}"
    finish_reason = None
    calls: list = []

    # Non-streaming: the response's text and content logprobs, from the
    # concatenated frames
    full_reasoning = ""
    full_content = ""
    full_logprobs: list = []

    def collect(frames: list):
        nonlocal full_reasoning, full_content
        for frame in frames:
            full_reasoning += frame.get("delta_reasoning_content", "")
            full_content += frame.get("delta_content", "")
            full_logprobs.extend(frame.get("_logprobs", []))

    # Parameter types declared by the request's tools: a string parameter is
    # never reinterpreted as a JSON literal, and the delta streamer can emit it
    # as it is generated
    param_types = param_types_from_tools(params.tools)

    # Created on the first packet, once the active tool format is known. For
    # formats that support it, a delta streamer emits OpenAI-style tool call
    # fragments as they are generated, instead of complete calls at the end.
    output: Optional[_ChoiceOutput] = None

    source = iter_generation_events(
        request_id,
        prompt,
        params,
        start_in_reasoning_mode,
        mm_embeddings,
        disconnect_handler,
        label,
        include_progress=streaming_mode and gen_queue is not None,
    )
    try:
        generation = {"index": task_idx}
        async for packet in source:
            generation = packet["generation"]
            generation["index"] = task_idx

            # Forward prefill progress events directly to the stream
            if packet.get("progress"):
                await gen_queue.put(generation)
                continue

            finish_reason = generation.get("finish_reason")

            if output is None:
                tool_format = packet["tool_format"]
                # Calls go out with the last chunk, once they parse strictly, as
                # in the Messages and Responses APIs: pieces sent while a call is
                # written would reach the client before it is checked. A model
                # loaded with stream_tool_arguments streams them all the same,
                # except where calls are dropped (past the first with
                # parallel_tool_calls false, or with a forced tool_choice), so
                # none may go out before the finish settles which do
                parallel = params.parallel_tool_calls is not False
                settle_at_finish = (
                    not model.container.stream_tool_arguments
                    or not parallel
                    or forced_tool_choice(params.tool_choice)
                )
                streamer = None
                if streaming_mode and packet["use_tool"] and not settle_at_finish:
                    streamer = make_delta_streamer(tool_format, param_types)
                output = _ChoiceOutput(
                    tool_format,
                    label,
                    param_types,
                    streamer,
                    start_in_reasoning_mode,
                    tool_choice=params.tool_choice,
                    parallel=parallel,
                    tool_names=[tool.function.name for tool in params.tools or []],
                )

            # Logprobs in the content span only, skipping chunks that contain a
            # phase transition; they go out with their text
            output.feed(packet["events"], packet["logprobs"])
            if finish_reason:
                calls, finish_reason = output.finish(finish_reason)
            frames = output.take_frames()

            if streaming_mode:
                if finish_reason:
                    generation["finish_reason"] = finish_reason
                generation["delta_tool_calls"] = calls or ""

                # Every frame but the last goes out on its own; the last rides on
                # the backend's chunk, with any finish reason, usage and timings
                last = _frame_packet(task_idx, frames.pop()) if frames else {}
                for frame in frames:
                    await gen_queue.put(_frame_packet(task_idx, frame))
                generation["delta_reasoning_content"] = last.get("delta_reasoning_content", "")
                generation["delta_content"] = last.get("delta_content", "")
                if last.get("delta_tool_calls"):
                    generation["delta_tool_calls"] = last["delta_tool_calls"]
                if "logprob_response" in last:
                    generation["logprob_response"] = last["logprob_response"]
                await gen_queue.put(generation)
            else:
                collect(frames)

            # End
            if finish_reason:
                break

        # The backend ends every generation with a finish reason; one that
        # stops without (its job cancelled) ends the choice as aborted, so the
        # response is never left open or reported as complete. Output still
        # held (a tool call's text) goes out first
        if not finish_reason:
            xlogger.debug(f"{label}: generation ended without a finish reason")
            finish_reason = "abort"
            frames = []
            if output is not None:
                output.finish(finish_reason)
                frames = output.take_frames()
            if streaming_mode:
                for frame in frames:
                    await gen_queue.put(_frame_packet(task_idx, frame))
                await gen_queue.put(aborted_finish(task_idx))
            else:
                collect(frames)
                generation.update(aborted_finish(task_idx))

        # In non-streaming mode, return everything as a single result
        if not streaming_mode:
            # Content tokens whose text was held back and never output count too
            if output is not None:
                full_logprobs.extend(output.take_logprobs())
            has_content = bool(full_content.strip())
            if has_content and full_logprobs:
                generation["logprob_response"] = ChatCompletionLogprobs(content=full_logprobs)
            generation["reasoning_content"] = full_reasoning
            generation["content"] = full_content if has_content else None
            generation["tool_calls"] = calls
            generation["finish_reason"] = finish_reason
            return generation

    except Exception as e:
        if gen_queue:
            await gen_queue.put(e)
        else:
            return e
    finally:
        await source.aclose()


async def stream_generate_chat_completion(
    prompt: str,
    embeddings: MultimodalEmbeddingWrapper,
    data: ChatCompletionRequest,
    request: Request,
    model_path: pathlib.Path,
    disconnect_handler: DisconnectHandler,
):
    """
    Generator for the generation process.
    """

    gen_queue = asyncio.Queue()
    gen_tasks: List[asyncio.Task] = []
    return_usage = data.stream_options and data.stream_options.include_usage

    try:
        xlogger.debug(
            f"{request_tag(request)} chat completion (stream) payload, ID {request.state.id}",
            {
                "request_id": request.state.id,
                "prompt": prompt,
                "data": data.model_dump(mode="json"),
                "model_path": str(model_path),
            },
        )

        # Determine if we're streaming content or reasoning_content to start with
        start_in_reasoning_mode = _resolve_start_in_reasoning(prompt, data)

        # For aggregating usage
        usage_stats_list = []

        # Choice indices whose role has been sent
        role_sent = set()

        # Create a stream collector for each choice
        remaining_n = data.n
        for idx in range(0, data.n):
            task_gen_params = data.for_choice(idx)
            request_id = _parse_gen_request_id(data.n, request.state.id, idx)
            gen_task = asyncio.create_task(
                _chat_stream_collector(
                    idx,
                    gen_queue,
                    request_id,
                    prompt,
                    task_gen_params,
                    start_in_reasoning_mode,
                    mm_embeddings=embeddings,
                    streaming_mode=True,
                    disconnect_handler=disconnect_handler,
                    label=_gen_label(request, "chat/completions", data.n, idx, True),
                )
            )
            gen_tasks.append(gen_task)

        # Consumer loop
        while True:
            generation = await gen_queue.get()

            # Stream collector will push an exception to the queue if it fails
            if isinstance(generation, Exception):
                raise generation

            # llama-server attaches timings to the stream's last chunk: the usage
            # chunk when include_usage is set, otherwise the chunk carrying
            # finish_reason. Timings describe one generation, so n>1 reports none.
            timings = get_timings(generation) if data.n == 1 else None
            suppress_finish = return_usage and remaining_n == 1

            # Create and serialize chunk
            chunk, chunk_dict, finish_reason, is_empty = _compose_serialize_stream_chunk(
                request.state.id,
                generation,
                model_path.name,
                suppress_finish,
                None if suppress_finish else timings,
                include_role=generation.get("index") not in role_sent,
            )
            if not is_empty:
                if "role" in chunk_dict["choices"][0]["delta"]:
                    role_sent.add(generation.get("index"))
                yield chunk

            # Send usage chunk on completing last choice
            if finish_reason:
                remaining_n -= 1
                if return_usage:
                    usage_stats_list.append(get_usage_stats(generation))
                    if remaining_n == 0:
                        usage_chunk, usage_chunk_dict = _compose_serialize_stream_usage_chunk(
                            request.state.id,
                            aggregate_usage_stats(usage_stats_list) or no_usage(),
                            generation["index"],
                            finish_reason,
                            model_path.name,
                            timings,
                        )
                        yield usage_chunk
                        xlogger.debug(
                            f"Sent UsageStats for request {request.state.id}",
                            usage_chunk_dict,
                        )

            # Each choice's collector ends with exactly one finish (or an
            # exception, raised above), its last frame: the stream is done once
            # every choice has finished. Whether the collector tasks have
            # returned doesn't matter, and may lag behind their last frame
            if remaining_n == 0:
                xlogger.debug(f"{request_tag(request)} chat completion stream finished")
                yield "[DONE]"
                break

    except CancelledError:
        raise

    except ContextLengthExceededError as exc:
        yield get_context_length_generator_error(str(exc))

    except GrammarParseError as exc:
        yield get_generator_error(str(exc), exc_info=False)

    except LoopDetectedError as exc:
        yield get_loop_detected_generator_error(str(exc))

    except ToolChoiceError as exc:
        yield get_tool_choice_generator_error(f"{request_tag(request)} {exc}")

    except Exception as e:
        xlogger.error("Error during chat completion", str(e), details=f"\n{str(e)}")
        yield get_generator_error("Chat completion aborted. Please check the server console.")

    finally:
        await finish_request_tasks(gen_tasks, disconnect_handler)


async def generate_chat_completion(
    prompt: str,
    embeddings: MultimodalEmbeddingWrapper,
    data: ChatCompletionRequest,
    request: Request,
    model_path: pathlib.Path,
    disconnect_handler: DisconnectHandler,
):
    gen_tasks: List[asyncio.Task] = []
    return_usage = True  # non-streaming responses always carry usage

    try:
        xlogger.debug(
            f"{request_tag(request)} chat completion payload, ID {request.state.id}",
            {
                "request_id": request.state.id,
                "prompt": prompt,
                "data": data.model_dump(mode="json"),
                "model_path": str(model_path),
            },
        )

        # Determine if we're generating content or reasoning_content to start with
        start_in_reasoning_mode = _resolve_start_in_reasoning(prompt, data)

        # Create a stream collector for each choice
        for idx in range(0, data.n):
            task_gen_params = data.for_choice(idx)
            request_id = _parse_gen_request_id(data.n, request.state.id, idx)
            gen_task = asyncio.create_task(
                _chat_stream_collector(
                    idx,
                    None,
                    request_id,
                    prompt,
                    task_gen_params,
                    start_in_reasoning_mode,
                    mm_embeddings=embeddings,
                    streaming_mode=False,
                    disconnect_handler=disconnect_handler,
                    label=_gen_label(request, "chat/completions", data.n, idx, False),
                )
            )
            gen_tasks.append(gen_task)

        await asyncio.wait([*gen_tasks])

        # Create response
        generations = []
        for task in gen_tasks:
            r = task.result()
            if isinstance(r, Exception):
                raise r
            generations.append(r)
        response = _compose_response(request.state.id, generations, model_path.name, return_usage)

        xlogger.debug(f"{request_tag(request)} chat completion finished", {"response": response})
        return response

    except CancelledError:
        raise

    except ContextLengthExceededError as exc:
        error_message = handle_request_error(str(exc), exc_info=False).error.message
        raise ContextLengthHTTPException(error_message) from exc

    except GrammarParseError as exc:
        error_message = handle_request_error(str(exc), exc_info=False).error.message
        raise HTTPException(400, error_message) from exc

    except LoopDetectedError as exc:
        error_message = handle_request_error(str(exc), exc_info=False).error.message
        raise LoopDetectedHTTPException(error_message) from exc

    except ToolChoiceError as exc:
        error_message = handle_request_error(
            f"{request_tag(request)} {exc}", exc_info=False
        ).error.message
        raise ToolChoiceHTTPException(error_message) from exc

    except Exception as exc:
        error_message = handle_request_error(
            f"{request_tag(request)} chat completion aborted. Maybe the model was unloaded? "
            "Please check the server console."
        ).error.message

        # Server error if there's a generation exception
        raise HTTPException(503, error_message) from exc

    finally:
        await finish_request_tasks(gen_tasks, disconnect_handler)
