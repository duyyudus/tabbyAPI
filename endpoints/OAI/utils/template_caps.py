"""What the loaded model's chat template can render, for llama.cpp's chat_template_caps."""

import json
from typing import List, Optional

from common import model
from common.logger import xlogger
from endpoints.OAI.types.chat_completion import ChatCompletionMessage, ChatCompletionRequest
from endpoints.OAI.types.tools import ToolSpec
from endpoints.OAI.utils.chat_completion import (
    PRESERVE_REASONING_VARS,
    format_messages_with_template,
    normalize_message_roles,
    request_template_vars,
)
from endpoints.core.types.model import ModelChatTemplateCaps

# Text no template has of its own, to look for in a render. Plain letters, so
# that no template escapes or reformats it
MARKERS = ("probemarkeralpha", "probemarkerbravo")
TOOL_NAME = "probetoolcharlie"

# Templates turn thinking on by one of these, where it can be turned on
THINKING_VARS = {"enable_thinking": True, "thinking": True}

# Every value in use. Templates map several to one output, and refuse others
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": "Look something up.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "What to look up"}},
                "required": ["query"],
            },
        },
    }
]

USER = {"role": "user", "content": "Hello."}


async def _render(
    base: ChatCompletionRequest, messages: List[dict], tools: Optional[list] = None, **fields
) -> Optional[str]:
    """
    The prompt for a chat completions request, checked and converted as one
    that a client sends. None if the server or the template refuses it. base
    is a request to take all other fields from: validating a whole one for
    each probe would also resolve, and warn about, the sampler settings.
    """

    try:
        data = base.model_copy(
            update={
                "messages": [ChatCompletionMessage.model_validate(message) for message in messages],
                "tools": [ToolSpec.model_validate(tool) for tool in tools] if tools else None,
                **fields,
            }
        )
        normalize_message_roles(data)
        prompt, _, _ = await format_messages_with_template(
            data.messages, request_template_vars(data, model.container)
        )
        return prompt
    except Exception as exc:
        xlogger.debug(f"A chat template capability probe failed to render: {exc}")
        return None


async def _renders(
    base: ChatCompletionRequest, markers, conversations: List[List[dict]], **fields
) -> bool:
    """Whether every marker is in the prompt of one of the conversations."""

    for messages in conversations:
        prompt = await _render(base, messages, **fields)
        if prompt is not None and all(marker in prompt for marker in markers):
            return True
    return False


def _tool_conversations(markers, object_arguments: bool = False) -> List[List[dict]]:
    """
    Conversations with one assistant message that makes a tool call per
    marker, which is the call's argument. Templates differ in what else they
    require, so there are several.
    """

    calls, results = [], []
    for index, marker in enumerate(markers):
        arguments = {"query": marker}
        # Mistral's templates refuse ids that aren't 9 letters and digits
        call_id = f"probecal{index}"
        calls.append(
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": TOOL_NAME,
                    "arguments": arguments if object_arguments else json.dumps(arguments),
                },
            }
        )
        results.append({"role": "tool", "tool_call_id": call_id, "content": "Found."})

    call_message = {"role": "assistant", "content": "", "tool_calls": calls}
    return [
        [USER, call_message, *results],
        # Some need reasoning on every assistant message
        [USER, {**call_message, "reasoning_content": "Look it up."}, *results],
        [USER, call_message, *results, {"role": "assistant", "content": "Done."}, USER],
    ]


async def _supports_reasoning_effort(base: ChatCompletionRequest) -> Optional[bool]:
    """Whether the prompt changes with reasoning_effort. None if that can't be told."""

    async def render(effort: Optional[str]) -> Optional[str]:
        return await _render(base, [USER], reasoning_effort=effort, template_vars=THINKING_VARS)

    unset = await render(None)
    prompts = [await render(effort) for effort in REASONING_EFFORTS]
    rendered = [prompt for prompt in prompts if prompt is not None]

    if not rendered:
        return False
    # The prompt changes by itself, e.g. with the time
    if await render(None) != unset:
        return None
    if len({*rendered, *([unset] if unset is not None else [])}) > 1:
        return True
    # All but one value refused: there is nothing to compare it with
    return False if len(rendered) > 1 else None


async def _detect(base: ChatCompletionRequest) -> dict:
    parts = [{"type": "text", "text": marker} for marker in MARKERS]
    system = {"role": "system", "content": MARKERS[0]}

    history = []
    for marker in MARKERS:
        history += [USER, {"role": "assistant", "content": "Hi.", "reasoning_content": marker}]

    return {
        "supports_string_content": await _renders(
            base, MARKERS[:1], [[{"role": "user", "content": MARKERS[0]}]]
        ),
        "supports_typed_content": await _renders(
            base, MARKERS, [[{"role": "user", "content": parts}]]
        ),
        "supports_tools": await _renders(
            base,
            [TOOL_NAME],
            [[USER], [{"role": "system", "content": "Be brief."}, USER]],
            tools=TOOLS,
        ),
        "supports_tool_calls": await _renders(
            base, MARKERS[:1], _tool_conversations(MARKERS[:1]), tools=TOOLS
        ),
        "supports_parallel_tool_calls": await _renders(
            base, MARKERS, _tool_conversations(MARKERS), tools=TOOLS
        ),
        "supports_system_role": await _renders(base, MARKERS[:1], [[system, USER]]),
        "supports_preserve_reasoning": await _renders(
            base,
            MARKERS,
            [[*history, USER]],
            template_vars={**THINKING_VARS, **PRESERVE_REASONING_VARS},
        ),
        "supports_reasoning_effort": await _supports_reasoning_effort(base),
        "supports_object_arguments": await _renders(
            base, MARKERS[:1], _tool_conversations(MARKERS[:1], object_arguments=True), tools=TOOLS
        ),
    }


async def get_chat_template_caps() -> Optional[ModelChatTemplateCaps]:
    """
    What chat completions requests can use with the loaded model's template,
    including what the server converts before rendering. Found by rendering
    test conversations the first time it is asked for. None without a template,
    or while invalid sampler overrides make the server refuse every request.
    """

    template = model.container.prompt_template
    if template is None:
        return None
    if template.caps is None:
        try:
            base = ChatCompletionRequest(messages=[])
        except ValueError:
            return None
        template.caps = await _detect(base)
    return ModelChatTemplateCaps(**template.caps)
