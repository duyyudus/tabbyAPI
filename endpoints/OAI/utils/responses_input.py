"""Validate Responses capabilities and adapt items to model chat templates."""

import json
import re
from collections import Counter
from copy import deepcopy

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError as JSONSchemaValidationError
from referencing import Registry
from lark import Lark

from common.logger import xlogger
from endpoints.OAI.types.chat_completion import ChatCompletionRequest
from endpoints.OAI.types.responses import (
    AllowedTools,
    FunctionTool,
    InputMessage,
    LOGPROBS_INCLUDE,
    NamedToolChoice,
    NamespaceTool,
    ReasoningItem,
    ToolResult,
    UnsupportedTool,
)
from endpoints.OAI.utils.toolcall_formats.common import param_types_from_tools
from endpoints.OAI.utils.tools import UnparsedCall, call_names


class ResponseRequestError(ValueError):
    def __init__(self, message, param=None, code="invalid_value"):
        super().__init__(message)
        self.param = param
        self.code = code


class InvalidModelOutput(ValueError):
    pass


def check_schema(schema):
    """Validate locally; remote references must never trigger network retrieval."""
    if isinstance(schema, dict):
        for key, value in schema.items():
            if key in {"$ref", "$dynamicRef"} and not str(value).startswith("#"):
                raise ResponseRequestError("Only local JSON schema references are supported")
            check_schema(value)
    elif isinstance(schema, list):
        for value in schema:
            check_schema(value)


def schema_validator(schema):
    try:
        check_schema(schema)
        Draft202012Validator.check_schema(schema)
        return Draft202012Validator(schema, registry=Registry())
    except ResponseRequestError:
        raise
    except Exception as exc:
        raise ResponseRequestError(f"Invalid JSON schema: {exc}") from exc


def decode_structured_arguments(args, schema):
    """Recover JSON containers quoted by a model inside a tool argument value."""
    properties = schema.get("properties", {})
    result = args.copy()
    for key, value in args.items():
        if not isinstance(value, str):
            continue
        property_schema = properties.get(key)
        expected = property_schema.get("type") if isinstance(property_schema, dict) else None
        if expected not in ("array", "object"):
            continue
        try:
            decoded = json.loads(value)
        except (TypeError, ValueError):
            continue
        if isinstance(decoded, list if expected == "array" else dict):
            result[key] = decoded
    return result


def normalize_strict(schema, explicit=False, preserve_optional=False):
    """Normalize supported object schemas, without changing property value types."""
    result = deepcopy(schema)

    def visit(node):
        if not isinstance(node, dict):
            return
        unsupported = {"format", "patternProperties", "unevaluatedProperties", "$dynamicRef"}
        if unsupported.intersection(node):
            raise ResponseRequestError(
                "Unsupported strict schema constraint: "
                + ", ".join(sorted(unsupported.intersection(node)))
            )
        if node.get("type") == "object" or "properties" in node:
            properties = node.get("properties", {})
            if preserve_optional and set(node.get("required", [])) != set(properties):
                raise ResponseRequestError("Optional properties require non-strict tool validation")
            if node.get("additionalProperties") not in (None, False):
                raise ResponseRequestError("Strict schemas require additionalProperties:false")
            if explicit and (
                node.get("additionalProperties") is not False
                or set(node.get("required", [])) != set(properties)
            ):
                raise ResponseRequestError("Strict schemas must require every property")
            node["additionalProperties"] = False
            node["required"] = list(properties)
        for key in ("properties", "$defs", "definitions", "patternProperties"):
            for child in node.get(key, {}).values():
                visit(child)
        for key in ("items", "additionalProperties", "not", "if", "then", "else"):
            visit(node.get(key))
        for key in ("anyOf", "oneOf", "allOf", "prefixItems"):
            for child in node.get(key, []):
                visit(child)

    visit(result)
    schema_validator(result)
    return result


# Fields that identify a hosted tool without exposing its configuration: an MCP
# definition can also carry server URLs and authorization headers.
HOSTED_TOOL_LABELS = ("name", "server_label")
# Tool sets already warned about. Agent clients resend the same tools every turn,
# so repeats drop to debug; the set is bounded because tool types are client-chosen.
_warned_tool_sets = set()


def loggable(value, limit=64):
    """Reduce client-supplied text to one printable console line."""
    text = " ".join("".join(c if c.isprintable() else " " for c in str(value)).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def describe_ignored_tool(definition):
    # One token per tool, e.g. mcp:github, so console wrapping only breaks between tools.
    kind = loggable(definition.get("type", "unknown"))
    label = next((definition[key] for key in HOSTED_TOOL_LABELS if definition.get(key)), None)
    return f"{kind}:{loggable(label).replace(' ', '_')}" if label is not None else kind


def warn_ignored_tools(definitions):
    counts = Counter(describe_ignored_tool(definition) for definition in definitions)
    listed = ", ".join(
        name if count == 1 else f"{name}(x{count})" for name, count in counts.items()
    )
    message = "Ignoring hosted or unknown tool types, which are not executed locally:"
    types = ", ".join(
        sorted({loggable(definition.get("type", "unknown")) for definition in definitions})
    )
    extra = {"types": types, "tools": listed}
    signature = frozenset(counts.items())
    if signature in _warned_tool_sets:
        xlogger.debug(message, extra, details=listed)
        return
    if len(_warned_tool_sets) >= 256:
        _warned_tool_sets.clear()
    _warned_tool_sets.add(signature)
    xlogger.warning(message, extra, details=listed)


class ToolAdapter:
    def __init__(self, data):
        self.tools = {}
        self.validators = {}
        self.grammars = {}
        self.chat_tools = []
        self.ignored_types = []
        self.parallel = data.parallel_tool_calls
        self.required = data.tool_choice == "required"
        ignored = []
        for tool in data.tools:
            if isinstance(tool, UnsupportedTool):
                self.ignored_types.append(tool.definition.get("type", "unknown"))
                ignored.append(tool.definition)
            elif isinstance(tool, NamespaceTool):
                for child in tool.tools:
                    self._register_tool(child, f"{tool.name}.{child.name}", tool.description)
            else:
                self._register_tool(tool, tool.name)
        if ignored:
            warn_ignored_tools(ignored)
        self.allowed = set(self.tools)
        choice = data.tool_choice
        if choice == "none":
            self.allowed = set()
        elif isinstance(choice, NamedToolChoice):
            self.allowed = {self._choice_name(choice)}
            self.required = True
        elif isinstance(choice, AllowedTools):
            self.allowed = {self._choice_name(item) for item in choice.tools}
            self.required = choice.mode == "required"
        if self.required and not self.allowed:
            raise ResponseRequestError("tool_choice requires at least one tool", "tool_choice")
        self.named = choice.name if isinstance(choice, NamedToolChoice) else None
        # Every tool stays in the prompt whatever tool_choice says: tools render first,
        # so dropping some would change the prompt from its start and lose its cache
        # (keeping the list stable is what allowed_tools is for). tool_choice is applied
        # by a one-turn instruction, which apply_chat_template places after the
        # conversation, and by the checks on the output (chosen_calls)
        self.instruction = self._instruction()
        # Formats that write argument values as bare text need the declared types,
        # or a string such as "true" or '{"a": 1}' comes back as a bool or an object.
        self.param_types = param_types_from_tools(self.chat_tools)

    def _instruction(self):
        """The instruction for tool_choice, worded as in chat completions; None for auto."""

        if not self.tools:
            return None
        if not self.allowed:
            return "Do not call any tools in this response; reply with text only."
        if self.allowed == set(self.tools):
            return "Call one of the available tools in this response." if self.required else None
        names = sorted(self.allowed)
        if self.required:
            if len(names) == 1:
                return f"Call the {names[0]} tool in this response."
            return f"Call one of these tools in this response: {', '.join(names)}."
        if len(names) == 1:
            return f"Of the available tools, only call {names[0]} in this response, if any."
        return (
            "Of the available tools, only call these in this response, if any: "
            + ", ".join(names)
            + "."
        )

    def choice_text(self):
        names = ", ".join(sorted(self.allowed))
        if not self.allowed:
            return "none"
        if self.named:
            return f"named {self.named}"
        if self.required:
            return f"required one of {names}"
        return f"allows only {names}"

    def chosen_calls(self, calls):
        """
        The calls that go out, in order: those to the tools tool_choice allows (every
        declared tool, unless it names some or none). As in chat completions and the
        Messages API, calls to other tools are dropped when an allowed one is made, so
        the client never gets a call it didn't allow, and a reply whose calls are all to
        other tools fails: the instruction makes the choice likely, not certain. With
        parallel_tool_calls false only the first call goes out.

        A call that failed strict parsing (UnparsedCall) fails the reply if it would go
        out, or if what it calls can't be told; one left out is dropped like the others.
        """

        kept = [call for call in calls if self._allows(call)]
        if calls and not kept:
            names = ", ".join(name for call in calls for name in call_names(call))
            if self.allowed == set(self.tools) and not self.required:
                raise InvalidModelOutput(f"The model called an unavailable tool: {names}")
            raise InvalidModelOutput(
                f"tool_choice {self.choice_text()}, but the model called {names}"
            )
        if len(kept) < len(calls):
            dropped = [
                name
                for call in calls
                if not any(call is k for k in kept)
                for name in call_names(call)
            ]
            xlogger.warning(
                f"Dropping the calls to {', '.join(dropped)}, as tool_choice " + self.choice_text()
            )
        if self.required and not kept:
            raise InvalidModelOutput("The model did not produce the required tool call")
        # A named tool is called once, as in chat completions and the OpenAI API
        # ("call exactly one specific function"), whatever parallel_tool_calls says
        if (self.named or not self.parallel) and len(kept) > 1:
            reason = (
                f"tool_choice names {self.named}" if self.named else "parallel_tool_calls is false"
            )
            xlogger.warning(f"Keeping the first of {len(kept)} tool calls, as {reason}")
            kept = kept[:1]
        for call in kept:
            if isinstance(call, UnparsedCall):
                raise InvalidModelOutput(
                    "The model produced an unparseable tool call"
                ) from call.error
        return kept

    def _allows(self, call):
        names = call_names(call)
        # A malformed call that names no tool might be one the choice allows
        return not names or any(name in self.allowed for name in names)

    def _register_tool(self, tool, name, namespace_description=""):
        if name in self.tools:
            raise ResponseRequestError("Tool names must be unique", "tools")
        self.tools[name] = tool
        description = "\n".join(part for part in (namespace_description, tool.description) if part)
        if isinstance(tool, FunctionTool):
            schema_validator(tool.parameters)
            if tool.parameters.get("type") != "object":
                raise ResponseRequestError("Function parameters must be an object schema", "tools")
            if tool.strict is not False:
                try:
                    tool.parameters = normalize_strict(
                        tool.parameters,
                        explicit=tool.strict is True,
                        preserve_optional=tool.strict is None,
                    )
                    tool.strict = True
                except ResponseRequestError:
                    if tool.strict is True:
                        raise
                    tool.strict = False
            parameters = tool.parameters
            if tool.strict:
                self.validators[name] = schema_validator(parameters)
        else:
            parameters = {
                "type": "object",
                "properties": {"input": {"type": "string"}},
                "required": ["input"],
                "additionalProperties": False,
            }
            self.validators[name] = schema_validator(parameters)
            description += ("\n" if description else "") + (
                "Pass the exact raw tool input in the input string."
            )
            fmt = tool.format
            if fmt.type == "grammar":
                if fmt.syntax != "lark" or not fmt.definition:
                    raise ResponseRequestError("Custom grammars require a Lark definition", "tools")
                # Lark allows local file imports; only bundled common terminals are allowed.
                for line in fmt.definition.splitlines():
                    if "%import" in line and not re.fullmatch(
                        r"\s*%import common\.[A-Za-z_][A-Za-z_0-9]*(?:\s*->\s*\w+)?\s*", line
                    ):
                        raise ResponseRequestError(
                            "Only common terminal imports are supported", "tools"
                        )
                try:
                    self.grammars[name] = Lark(fmt.definition, parser="earley")
                except Exception as exc:
                    raise ResponseRequestError(f"Unsupported Lark grammar: {exc}", "tools") from exc
                description += "\nThe input must match this Lark grammar:\n" + fmt.definition
            elif fmt.syntax is not None or fmt.definition is not None:
                raise ResponseRequestError("Text tools cannot specify a grammar", "tools")
        self.chat_tools.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": parameters,
                },
            }
        )

    def _choice_name(self, choice):
        tool = self.tools.get(choice.name)
        if tool is None or tool.type != choice.type:
            raise ResponseRequestError("tool_choice must reference a declared tool", "tool_choice")
        return choice.name

    def validate_calls(self, calls):
        """Raise if a call that goes out (chosen_calls) is invalid."""

        if len({call.id for call in calls}) != len(calls):
            raise InvalidModelOutput("The model generated duplicate tool call IDs")
        for call in calls:
            name = call.function.name
            try:
                args = json.loads(call.function.arguments)
                if not isinstance(args, dict):
                    raise ValueError("Function arguments must be a JSON object")
                tool = self.tools[name]
                if isinstance(tool, FunctionTool):
                    decoded = decode_structured_arguments(args, tool.parameters)
                    if decoded != args:
                        args = decoded
                        call.function.arguments = json.dumps(args, ensure_ascii=False)
                if name in self.validators:
                    self.validators[name].validate(args)
                if name in self.grammars:
                    self.grammars[name].parse(args["input"])
            except JSONSchemaValidationError as exc:
                location = ".".join(map(str, exc.path)) or "arguments"
                detail = (
                    f"expected {exc.validator_value}"
                    if exc.validator == "type"
                    else exc.message[:200]
                )
                if exc.validator == "required" and isinstance(args, dict):
                    names = ", ".join(sorted(args)[:10]) or "none"
                    detail += f" (provided keys: {names})"
                raise InvalidModelOutput(
                    f"Invalid arguments for tool {name} at {location}: {detail}"
                ) from exc
            except Exception as exc:
                raise InvalidModelOutput(f"Invalid arguments for tool {name}: {exc}") from exc
        return calls


def convert_content(content, vision):
    if isinstance(content, str):
        return content
    parts = []
    for part in content:
        if part.type in {"input_text", "output_text"}:
            parts.append({"type": "text", "text": part.text})
        else:
            # Without vision the template gets a note in the image's place, as in chat
            # completions and the Messages API: the client keeps images in its history,
            # so rejecting one would fail every later turn
            # Schemes are case-insensitive; only the start is lowered (data URLs are long)
            scheme = part.image_url[:11].lower()
            if vision and not scheme.startswith(("https://", "http://", "data:image/")):
                raise ResponseRequestError("Images require HTTP(S) or image data URLs", "input")
            parts.append({"type": "image_url", "image_url": {"url": part.image_url}})
    return parts


def adapt_request(data, vision=False):
    tools = ToolAdapter(data)
    messages = []
    if data.instructions is not None:
        messages.append({"role": "system", "content": data.instructions})
    items = (
        [InputMessage(role="user", content=data.input)]
        if isinstance(data.input, str)
        else data.input
    )
    calls = {}
    answered = set()
    pending_reasoning = []

    def attach_reasoning(message):
        if pending_reasoning:
            prior = message.get("reasoning_content")
            message["reasoning_content"] = (prior + "\n\n" if prior else "") + "\n\n".join(
                pending_reasoning
            )
            pending_reasoning.clear()

    for item in items:
        if isinstance(item, ReasoningItem):
            # Local output puts the full trace in content. External items may only
            # carry a summary; opaque encrypted content cannot be reconstructed.
            parts = item.content or item.summary
            pending_reasoning.extend(
                part["text"]
                for part in parts
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            )
            continue
        elif isinstance(item, InputMessage):
            if pending_reasoning and item.role != "assistant":
                message = {"role": "assistant"}
                attach_reasoning(message)
                messages.append(message)
            message = {"role": item.role, "content": convert_content(item.content, vision)}
            if item.role == "assistant":
                attach_reasoning(message)
            messages.append(message)
        elif isinstance(item, ToolResult):
            if pending_reasoning:
                if messages and messages[-1]["role"] == "assistant":
                    attach_reasoning(messages[-1])
                else:
                    message = {"role": "assistant"}
                    attach_reasoning(message)
                    messages.append(message)
            if item.call_id not in calls or item.call_id in answered:
                raise ResponseRequestError("Tool output requires a unique preceding call", "input")
            expected = calls[item.call_id] + "_output"
            if item.type != expected:
                raise ResponseRequestError("Tool output type does not match its call", "input")
            answered.add(item.call_id)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": item.call_id,
                    "content": convert_content(item.output, vision),
                }
            )
        else:
            if item.call_id in calls:
                raise ResponseRequestError("Duplicate call_id", "input")
            calls[item.call_id] = item.type
            arguments = (
                item.arguments
                if item.type == "function_call"
                else json.dumps({"input": item.input})
            )
            try:
                if not isinstance(json.loads(arguments), dict):
                    raise ValueError()
            except ValueError as exc:
                raise ResponseRequestError(
                    "Replayed function arguments must be a JSON object", "input"
                ) from exc
            call = {
                "id": item.call_id,
                "type": "function",
                "function": {"name": item.name, "arguments": arguments},
            }
            if messages and messages[-1]["role"] == "assistant":
                attach_reasoning(messages[-1])
                messages[-1].setdefault("tool_calls", []).append(call)
            else:
                message = {"role": "assistant", "tool_calls": [call]}
                attach_reasoning(message)
                messages.append(message)
    if pending_reasoning:
        message = {"role": "assistant"}
        attach_reasoning(message)
        messages.append(message)
    if set(calls) != answered:
        raise ResponseRequestError(
            "Every replayed call needs a tool result before generation", "input"
        )
    if not messages:
        raise ResponseRequestError("Provide input or instructions", "input")
    schema = None
    fmt = data.text.format
    if fmt.type != "json_schema" and any(
        v is not None for v in (fmt.schema_, fmt.name, fmt.strict, fmt.description)
    ):
        raise ResponseRequestError("Schema options require json_schema format", "text.format")
    if fmt.type == "json_object":
        schema = {"type": "object"}
    elif fmt.type == "json_schema":
        if fmt.schema_ is None or not fmt.name:
            raise ResponseRequestError("json_schema requires name and schema", "text.format")
        schema = fmt.schema_
        if fmt.strict:
            schema = normalize_strict(schema, explicit=True)
        schema_validator(schema)
    if schema is not None and tools.allowed:
        raise ResponseRequestError(
            "Combining structured text and tools is unsupported", "text.format"
        )
    params = {
        k: getattr(data, k)
        for k in ("temperature", "top_p", "model")
        if getattr(data, k) is not None
    }
    if data.max_output_tokens is not None:
        params["max_tokens"] = data.max_output_tokens
    # Logprobs are produced only when the include asks for them, whatever a
    # sampler preset's default
    wanted = LOGPROBS_INCLUDE in data.include
    params["logprobs"] = 1 if wanted else 0
    params["top_logprobs"] = (data.top_logprobs or 0) if wanted else 0
    # Tool tags are parsed when tools are declared, including when none are allowed, to
    # detect violations. With no tools the model was told of none, and under a JSON
    # format the grammar admits a tag only inside a string: a tag is then text
    parse_tools = bool(tools.tools) and schema is None
    chat = ChatCompletionRequest(
        messages=messages,
        tools=tools.chat_tools,
        n=1,
        tool_choice="auto" if parse_tools else "none",
        json_schema=schema,
        reasoning_effort=data.reasoning.effort if data.reasoning else None,
        verbosity=data.text.verbosity,
        **params,
    )
    return chat, tools
