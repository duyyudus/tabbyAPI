"""Messages event accumulation and serialization over the shared generation iterator."""

import asyncio
import json
from uuid import uuid4

import anyio

from common.logger import xlogger
from endpoints.Anthropic.utils.messages_input import UnparsedCall
from endpoints.Anthropic.utils.signature import reasoning_signature
from endpoints.OAI.utils.chat_completion import _resolve_start_in_reasoning, iter_generation_events
from endpoints.OAI.utils.responses_input import InvalidModelOutput
from endpoints.OAI.utils.stream_parser import CONTENT, REASONING, TOOL
from endpoints.OAI.utils.tools import parse_toolcalls, split_toolcalls


CANCELLED = "Generation was cancelled before it finished"


class MessageGenerationError(RuntimeError):
    """Generation failed after validation; reported as api_error."""


def usage(input_tokens, output_tokens=0, cached_tokens=0):
    # Anthropic reports cache reads separately from input_tokens.
    return {
        "input_tokens": input_tokens - cached_tokens,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": cached_tokens,
        "output_tokens": output_tokens,
    }


class MessagesAccumulator:
    def __init__(self, data, tools, model_name, input_tokens):
        self.tools = tools
        self.stop_sequences = getattr(data, "stop_sequences", None) or []
        thinking = data.thinking
        self.show_thinking = thinking is not None and thinking.type in ("enabled", "adaptive")
        self.omit_thinking = self.show_thinking and thinking.display in ("omitted", "updates")
        self.message = {
            "id": "msg_" + uuid4().hex[:24],
            "type": "message",
            "role": "assistant",
            "model": model_name,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": usage(input_tokens),
        }
        self.index = -1
        self.open = None
        # Reasoning of the open thinking block when its text is omitted
        self.omitted = ""
        self.held_whitespace = ""
        self.deferred = False
        self.segments = []
        self.tool_format = None
        # The tool_use blocks returned, for the auto mode review
        self.calls = []
        self.finished = False

    def start(self):
        message = {**self.message, "usage": dict(self.message["usage"])}
        return [{"type": "message_start", "message": message}]

    def open_block(self, block):
        events = self.close_block()
        self.index += 1
        self.open = block["type"]
        events.append({"type": "content_block_start", "index": self.index, "content_block": block})
        return events

    def close_block(self):
        if self.open is None:
            return []
        events = []
        if self.open == "thinking":
            # Omitted reasoning travels in the signature, to be restored on replay
            signature = reasoning_signature(self.omitted) if self.omitted else uuid4().hex
            self.omitted = ""
            events.append(self.delta({"type": "signature_delta", "signature": signature}))
        self.open = None
        events.append({"type": "content_block_stop", "index": self.index})
        return events

    def delta(self, delta):
        return {"type": "content_block_delta", "index": self.index, "delta": delta}

    def text(self, text):
        if self.open != "text":
            # Whitespace between blocks (after reasoning or a tool call) is not content.
            if not (self.held_whitespace + text).strip():
                self.held_whitespace += text
                return []
            text = self.held_whitespace + text
            events = self.open_block({"type": "text", "text": ""})
        else:
            events = []
        self.held_whitespace = ""
        return events + [self.delta({"type": "text_delta", "text": text})]

    def reasoning(self, text):
        if not self.show_thinking:
            return []
        self.held_whitespace = ""
        events = []
        if self.open != "thinking":
            events += self.open_block({"type": "thinking", "thinking": "", "signature": ""})
        if self.omit_thinking:
            self.omitted += text
        else:
            events.append(self.delta({"type": "thinking_delta", "thinking": text}))
        return events

    def tool_use(self, call):
        block = {
            "type": "tool_use",
            "id": "toolu_" + uuid4().hex[:24],
            "name": call.function.name,
            "input": {},
        }
        self.held_whitespace = ""
        self.calls.append(
            {"id": block["id"], "name": block["name"], "input": json.loads(call.function.arguments)}
        )
        events = self.open_block(block)
        events.append(
            self.delta({"type": "input_json_delta", "partial_json": call.function.arguments})
        )
        return events + self.close_block()

    def consume(self, packet):
        self.tool_format = packet["tool_format"]
        events = []
        for channel, text in packet["events"]:
            if not text:
                continue
            if channel == TOOL:
                # Calls are parsed once complete; later output waits so block order holds.
                self.deferred = True
            if self.deferred:
                if self.segments and self.segments[-1][0] == channel:
                    self.segments[-1][1] += text
                else:
                    self.segments.append([channel, text])
            elif channel == CONTENT:
                events += self.text(text)
            elif channel == REASONING:
                events += self.reasoning(text)
        return events

    def replay(self, parsed):
        """Output the held segments, as (channel, text, calls to make)."""

        events = []
        for channel, text, found in parsed:
            if channel == CONTENT:
                events += self.text(text)
            elif channel == REASONING:
                events += self.reasoning(text)
            else:
                for call in found:
                    events += self.tool_use(call)
        self.segments = []
        return events

    def release_text(self):
        """
        The text held behind a call, without the calls: what a cancelled
        generation, which may have stopped inside a call, still outputs
        before it fails.
        """

        return self.replay([(channel, text, []) for channel, text in self.segments])

    def parse_calls(self, text):
        """
        The calls in a run of tool text, parsed strictly. If the run fails as a
        whole, its calls are parsed one by one where the format tells them apart,
        and those that fail stand in as UnparsedCall: they fail the reply only if
        they would go out, so a malformed call the tool choice leaves out can't
        fail a valid one.
        """

        tool_format, param_types = self.tool_format, self.tools.param_types
        try:
            return parse_toolcalls(text, tool_format, param_types, strict=True)
        except Exception as exc:
            error = exc
        calls = []
        for call_text in split_toolcalls(text, tool_format) or []:
            try:
                calls += parse_toolcalls(call_text, tool_format, param_types, strict=True)
            except Exception as exc:
                names = [c.function.name for c in parse_toolcalls(call_text, tool_format)]
                calls.append(UnparsedCall(names, exc))
        if not any(isinstance(call, UnparsedCall) for call in calls):
            # No single call to put the failure on
            raise InvalidModelOutput(f"The model produced an invalid tool call: {error}") from error
        return calls

    def finish(self, generation):
        if generation.get("eos_reason") == "loop_detected":
            raise InvalidModelOutput("Generation was stopped by loop detection")
        if generation.get("finish_reason") == "abort":
            # Ended by generate_message_events, after release_text()
            raise InvalidModelOutput(CANCELLED)
        limited = generation.get("finish_reason") == "length"
        parsed = []
        for channel, text in self.segments:
            found = []
            if channel == TOOL and not limited:
                # A token-limit stop may truncate a call, which is never released.
                found = self.parse_calls(text)
            parsed.append((channel, text, found))

        # The calls that go out: those a forced tool_choice allows, then the first
        # alone with parallel tool use disabled. A call left out is never run, so
        # only the others are validated
        calls = self.tools.chosen_calls([call for _, _, found in parsed for call in found])
        try:
            self.tools.validate_calls(calls)
        except Exception as exc:
            raise InvalidModelOutput(f"The model produced an invalid tool call: {exc}") from exc
        parsed = [
            (channel, text, [call for call in found if any(call is c for c in calls)])
            for channel, text, found in parsed
        ]
        if self.tools.required and not calls and not limited:
            # A reply cut off by the token limit keeps its max_tokens
            raise InvalidModelOutput(
                f"tool_choice {self.tools.choice_text()}, but the model called none"
            )

        events = self.replay(parsed)
        events += self.close_block()

        stop_sequence = None
        if calls:
            stop_reason = "tool_use"
        elif limited:
            stop_reason = "max_tokens"
        elif (
            generation.get("eos_reason") == "stop_string"
            and generation.get("stop_str") in self.stop_sequences
        ):
            stop_reason = "stop_sequence"
            stop_sequence = generation["stop_str"]
        else:
            stop_reason = "end_turn"

        prompt_tokens = generation.get("prompt_tokens")
        if prompt_tokens is not None:
            self.message["usage"] = usage(
                prompt_tokens,
                generation.get("gen_tokens") or 0,
                round(generation.get("cached_tokens") or 0),
            )
        self.finished = True
        events.append(
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": stop_sequence},
                "usage": self.message["usage"],
            }
        )
        events.append({"type": "message_stop"})
        return events


def error_event(message, kind="api_error"):
    return {"type": "error", "error": {"type": kind, "message": message}}


async def generate_message_events(
    data,
    params,
    tools,
    prompt,
    embeddings,
    input_tokens,
    request_id,
    model_name,
    disconnect,
    review=None,
):
    """
    review, when given, judges the returned tool calls for Claude Code's auto mode; its
    safeguard_results go on message_delta, which the client waits for before running them.
    """

    accumulator = MessagesAccumulator(data, tools, model_name, input_tokens)
    source = None
    try:
        source = iter_generation_events(
            request_id,
            prompt,
            params,
            _resolve_start_in_reasoning(prompt, params),
            embeddings,
            disconnect,
            f"request {request_id} messages",
        )
        for event in accumulator.start():
            yield event
        final = None
        async for packet in source:
            await disconnect.poll()
            for event in accumulator.consume(packet):
                yield event
            generation = packet["generation"]
            if generation.get("finish_reason") == "abort":
                # Cancelled from the status page or by an unload, possibly
                # inside a call. No stop reason says the turn was interrupted,
                # so it fails, once the text generated so far is out
                for event in accumulator.release_text():
                    yield event
                raise InvalidModelOutput(CANCELLED)
            if generation.get("finish_reason"):
                final = accumulator.finish(generation)
                break
        if final is None:
            raise InvalidModelOutput("Generation ended without a terminal result")
        *content, message_delta, message_stop = final
        for event in content:
            yield event
        if review is not None:
            # The finished job lets go of its cache pages before the review starts its own
            await source.aclose()
            message_delta["delta"]["safeguard_results"] = await review(accumulator.calls)
        yield message_delta
        yield message_stop
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        xlogger.error("Messages generation failed", {"error": str(exc)})
        message = (
            str(exc)
            if isinstance(exc, InvalidModelOutput)
            else "Generation failed; check server logs."
        )
        yield error_event(message)
    finally:
        # SSE disconnects cancel an AnyIO task group. Cleanup must survive that
        # cancellation scope so backend jobs and their cache allocations are freed.
        with anyio.CancelScope(shield=True):
            try:
                if source is not None:
                    await source.aclose()
            finally:
                await disconnect.cleanup()


async def stream_message(events):
    try:
        async for event in events:
            yield {"event": event["type"], "data": json.dumps(event, ensure_ascii=False)}
    finally:
        with anyio.CancelScope(shield=True):
            await events.aclose()


async def collect_message(events):
    """Fold the event stream into a Message, the way SDK stream helpers do."""

    message = None
    async for event in events:
        kind = event["type"]
        if kind == "error":
            raise MessageGenerationError(event["error"]["message"])
        if kind == "message_start":
            message = {**event["message"], "content": []}
        elif kind == "content_block_start":
            message["content"].append(dict(event["content_block"]))
        elif kind == "content_block_delta":
            block = message["content"][event["index"]]
            delta = event["delta"]
            if delta["type"] == "text_delta":
                block["text"] += delta["text"]
            elif delta["type"] == "thinking_delta":
                block["thinking"] += delta["thinking"]
            elif delta["type"] == "signature_delta":
                block["signature"] = delta["signature"]
            elif delta["type"] == "input_json_delta":
                block.setdefault("partial_json", "")
                block["partial_json"] += delta["partial_json"]
        elif kind == "content_block_stop":
            block = message["content"][event["index"]]
            if block["type"] == "tool_use":
                block["input"] = json.loads(block.pop("partial_json", "") or "{}")
        elif kind == "message_delta":
            message.update(event["delta"])
            message["usage"] = event["usage"]
    return message
