"""Responses accumulation and serialization over the shared generation iterator."""

import asyncio
import json
import math

import anyio
from time import time
from uuid import uuid4

from common.logger import xlogger
from endpoints.OAI.types.responses import (
    CustomCall,
    CustomTool,
    FunctionCall,
    GeneratedText,
    InputTokenDetails,
    LOGPROBS_INCLUDE,
    OutputMessage,
    OutputReasoning,
    ReasoningText,
    ResponseEvent,
    ResponseObject,
    ResponseUsage,
    TokenLogprob,
    TopLogprob,
)
from endpoints.OAI.utils.chat_completion import iter_generation_events, _resolve_start_in_reasoning
from endpoints.OAI.utils.responses_input import InvalidModelOutput, schema_validator
from endpoints.OAI.utils.stream_parser import CONTENT, REASONING, TOOL
from endpoints.OAI.utils.tools import parse_tool_run


CANCELLED = "Generation was cancelled before it finished"


def _wire_logprob(token, logprob, raw_bytes=None):
    """A token and its logprob as the Responses API gives them, with the token's bytes."""

    token = token or ""
    # A token the sampler was made to pick (forced, or filtered by a grammar) can
    # have no probability at all; JSON has no -Infinity
    logprob = logprob if math.isfinite(logprob) else -1000.0
    # The backend gives a token's own bytes: its text is U+FFFD where it holds
    # part of a character
    token_bytes = list(token.encode("utf-8")) if raw_bytes is None else list(raw_bytes)
    return {"token": token, "logprob": logprob, "bytes": token_bytes}


def token_logprob(entry, alternatives: int) -> TokenLogprob:
    """
    A backend token logprob, which comes in chat completion form, as a Responses
    one with at most alternatives top logprobs (a forced preset can ask for more).
    """

    return TokenLogprob(
        **_wire_logprob(entry.token, entry.logprob, entry.bytes),
        top_logprobs=[
            TopLogprob(**_wire_logprob(top.token, top.logprob, top.bytes))
            for top in (entry.top_logprobs or [])[:alternatives]
        ],
    )


def _dump_logprobs(logprobs):
    return [entry.model_dump(mode="json") for entry in logprobs]


class ResponsesAccumulator:
    def __init__(self, data, tools, model_name):
        self.response = ResponseObject(
            model=model_name,
            # Tools pass through as parsed instances: serialization unwraps an
            # unsupported tool to its original tag, which would fail re-validation.
            tools=list(data.tools),
            **data.model_dump(
                include={
                    "instructions",
                    "max_output_tokens",
                    "temperature",
                    "top_p",
                    "parallel_tool_calls",
                    "tool_choice",
                    "text",
                    "reasoning",
                    "metadata",
                },
                by_alias=True,
            ),
        )
        self.tools = tools
        # Logprobs go out only when asked for: a sampler preset can have the
        # backend produce them all the same
        self.want_logprobs = LOGPROBS_INCLUDE in data.include
        self.alternatives = data.top_logprobs or 0
        self.sequence = 0
        self.message = None
        self.reasoning = None
        # Output held behind a call until the finish, as [channel, text, logprobs]
        self.segments = []
        # Content token logprobs not yet matched with text: they go with the
        # next content text
        self.logprobs = []
        self.last_channel = None
        self.deferred = False
        self.tool_format = None
        self.finished = False

    def event(self, kind, **payload):
        event = ResponseEvent(type=kind, sequence_number=self.sequence, **payload)
        self.sequence += 1
        # Snapshot now: later mutation must not change already emitted events.
        return event.model_dump(mode="json", by_alias=True)

    def snapshot(self):
        return self.response.model_dump(mode="json", by_alias=True)

    def start(self):
        return [
            self.event("response.created", response=self.snapshot()),
            self.event("response.in_progress", response=self.snapshot()),
        ]

    def text(self, text, logprobs=()):
        events = []
        if self.message is None:
            self.message = OutputMessage()
            self.response.output.append(self.message)
            index = len(self.response.output) - 1
            events.append(
                self.event(
                    "response.output_item.added", output_index=index, item=self.message.model_dump()
                )
            )
            self.message.content.append(GeneratedText())
            events.append(
                self.event(
                    "response.content_part.added",
                    output_index=index,
                    item_id=self.message.id,
                    content_index=0,
                    part=self.message.content[0].model_dump(),
                )
            )
        part = self.message.content[0]
        part.text += text
        part.logprobs += logprobs
        events.append(
            self.event(
                "response.output_text.delta",
                output_index=len(self.response.output) - 1,
                item_id=self.message.id,
                content_index=0,
                delta=text,
                logprobs=_dump_logprobs(logprobs),
            )
        )
        return events

    def close_text(self, status="completed"):
        if self.message is None:
            return []
        message = self.message
        self.message = None
        message.status = status
        common = {
            "output_index": len(self.response.output) - 1,
            "item_id": message.id,
            "content_index": 0,
        }
        return [
            self.event(
                "response.output_text.done",
                **common,
                text=message.content[0].text,
                logprobs=_dump_logprobs(message.content[0].logprobs),
            ),
            self.event(
                "response.content_part.done", **common, part=message.content[0].model_dump()
            ),
            self.event(
                "response.output_item.done",
                output_index=common["output_index"],
                item=message.model_dump(),
            ),
        ]

    def think(self, text):
        events = []
        if self.reasoning is None:
            self.reasoning = OutputReasoning(content=[ReasoningText()])
            self.response.output.append(self.reasoning)
            events.append(
                self.event(
                    "response.output_item.added",
                    output_index=len(self.response.output) - 1,
                    item=self.reasoning.model_dump(),
                )
            )
        self.reasoning.content[0].text += text
        events.append(
            self.event(
                "response.reasoning_text.delta",
                output_index=len(self.response.output) - 1,
                item_id=self.reasoning.id,
                content_index=0,
                delta=text,
            )
        )
        return events

    def close_reasoning(self, status="completed"):
        if self.reasoning is None:
            return []
        item = self.reasoning
        self.reasoning = None
        item.status = status
        index = len(self.response.output) - 1
        return [
            self.event(
                "response.reasoning_text.done",
                output_index=index,
                item_id=item.id,
                content_index=0,
                text=item.content[0].text,
            ),
            self.event("response.output_item.done", output_index=index, item=item.model_dump()),
        ]

    def consume(self, packet):
        self.tool_format = packet["tool_format"]
        # A list for each event: the logprobs of its content text
        # (iter_generation_events holds back those of text the parser holds)
        spans = packet.get("logprobs") or []
        events = []
        for index, (channel, text) in enumerate(packet["events"]):
            if self.want_logprobs and index < len(spans) and spans[index]:
                self.logprobs += [token_logprob(e, self.alternatives) for e in spans[index]]
            if not text:
                continue
            if channel != CONTENT and self.last_channel == CONTENT and not self.deferred:
                events += self.close_text()
            if channel != REASONING and self.last_channel == REASONING and not self.deferred:
                events += self.close_reasoning()
            if channel == TOOL:
                self.deferred = True
            logprobs = []
            if channel == CONTENT:
                logprobs, self.logprobs = self.logprobs, []
            if self.deferred:
                if self.segments and self.segments[-1][0] == channel:
                    self.segments[-1][1] += text
                    self.segments[-1][2] += logprobs
                else:
                    self.segments.append([channel, text, logprobs])
            elif channel == CONTENT:
                events += self.text(text, logprobs)
            elif channel == REASONING:
                events += self.think(text)
            self.last_channel = channel
        return events

    def emit_call(self, call):
        name = call.function.name
        custom = isinstance(self.tools.tools[name], CustomTool)
        value = json.loads(call.function.arguments)["input"] if custom else call.function.arguments
        common = {
            "id": ("ctc_" if custom else "fc_") + uuid4().hex,
            "call_id": "call_" + uuid4().hex,
            "name": name,
            "status": "in_progress",
        }
        item = CustomCall(**common, input="") if custom else FunctionCall(**common, arguments="")
        index = len(self.response.output)
        self.response.output.append(item)
        events = [
            self.event("response.output_item.added", output_index=index, item=item.model_dump())
        ]
        prefix = "response.custom_tool_call_input" if custom else "response.function_call_arguments"
        events.append(
            self.event(prefix + ".delta", output_index=index, item_id=item.id, delta=value)
        )
        if custom:
            item.input = value
        else:
            item.arguments = value
        events.append(
            self.event(
                prefix + ".done",
                output_index=index,
                item_id=item.id,
                **({"input": value} if custom else {"arguments": value, "name": name}),
            )
        )
        item.status = "completed"
        events.append(
            self.event("response.output_item.done", output_index=index, item=item.model_dump())
        )
        return events

    def replay(self, parsed_segments, status):
        """
        Output the held segments, as (channel, text, calls to make, logprobs),
        closing the items they end with status.
        """

        events = []
        for channel, text, calls, logprobs in parsed_segments:
            if channel == CONTENT:
                events += self.close_reasoning(status)
                events += self.text(text, logprobs)
            elif channel == REASONING:
                events += self.close_text(status)
                events += self.think(text)
            else:
                events += self.close_text(status)
                events += self.close_reasoning(status)
                for call in calls or []:
                    events += self.emit_call(call)
        self.segments = []
        return events

    def release_text(self):
        """
        The text held behind a call, without the calls: what a cancelled
        generation, which may have stopped inside a call, still outputs
        before it fails.
        """

        return self.replay([(c, t, None, lp) for c, t, lp in self.segments], "incomplete")

    def record_usage(self, generation):
        """Take the token counts from the backend's finish chunk."""

        prompt_tokens = generation.get("prompt_tokens")
        output_tokens = generation.get("gen_tokens")
        if prompt_tokens is not None and output_tokens is not None:
            self.response.usage = ResponseUsage(
                input_tokens=prompt_tokens,
                output_tokens=output_tokens,
                total_tokens=prompt_tokens + output_tokens,
                input_tokens_details=InputTokenDetails(
                    cached_tokens=round(generation.get("cached_tokens") or 0)
                ),
            )

    def finish(self, generation):
        events = []
        self.record_usage(generation)
        limited = generation.get("finish_reason") == "length"
        if generation.get("eos_reason") == "loop_detected":
            raise InvalidModelOutput("Generation was stopped by loop detection")
        if generation.get("finish_reason") == "abort":
            # Ended by generate_response_events, after release_text()
            raise InvalidModelOutput(CANCELLED)
        # Never release a possibly truncated executable call on a token-limit stop.
        parsed_segments = []
        if not limited:
            for channel, text, logprobs in self.segments:
                parsed = None
                if channel == TOOL:
                    try:
                        parsed = parse_tool_run(text, self.tool_format, self.tools.param_types)
                    except Exception as exc:
                        raise InvalidModelOutput(
                            "The model produced an unparseable tool call"
                        ) from exc
                parsed_segments.append((channel, text, parsed, logprobs))
            # The calls that go out (chosen_calls); a call left out is never run, so
            # only the others are validated
            calls = self.tools.chosen_calls(
                [call for _, _, parsed, _ in parsed_segments for call in parsed or []]
            )
            self.tools.validate_calls(calls)
            parsed_segments = [
                (
                    channel,
                    text,
                    None if parsed is None else [c for c in parsed if any(c is k for k in calls)],
                    logprobs,
                )
                for channel, text, parsed, logprobs in parsed_segments
            ]
            fmt = self.response.text.format
            if fmt.type != "text":
                text = "".join(
                    part.text
                    for item in self.response.output
                    if isinstance(item, OutputMessage)
                    for part in item.content
                )
                try:
                    value = json.loads(text)
                    schema_validator(
                        fmt.schema_ if fmt.type == "json_schema" else {"type": "object"}
                    ).validate(value)
                except Exception as exc:
                    raise InvalidModelOutput(
                        "Generated text does not satisfy the requested JSON format"
                    ) from exc
        else:
            parsed_segments = [(c, t, None, lp) for c, t, lp in self.segments]
        events += self.replay(parsed_segments, "incomplete" if limited else "completed")
        events += self.close_text("incomplete" if limited else "completed")
        events += self.close_reasoning("incomplete" if limited else "completed")
        self.response.status = "incomplete" if limited else "completed"
        if limited:
            self.response.incomplete_details = {"reason": "max_output_tokens"}
        else:
            self.response.completed_at = int(time())
        self.finished = True
        events.append(self.event("response." + self.response.status, response=self.snapshot()))
        return events

    def fail(self, message, code="server_error"):
        events = self.close_text("incomplete")
        events += self.close_reasoning("incomplete")
        self.response.status = "failed"
        self.response.error = {"code": code, "message": message}
        self.finished = True
        events.append(self.event("response.failed", response=self.snapshot()))
        return events


async def generate_response_events(
    data, params, tools, prompt, embeddings, request_id, model_name, disconnect_handler
):
    accumulator = ResponsesAccumulator(data, tools, model_name)
    source = None
    try:
        source = iter_generation_events(
            request_id,
            prompt,
            params,
            _resolve_start_in_reasoning(prompt, params),
            embeddings,
            disconnect_handler,
            f"request {request_id} responses",
        )
        for event in accumulator.start():
            yield event
        async for packet in source:
            await disconnect_handler.poll()
            for event in accumulator.consume(packet):
                yield event
            generation = packet["generation"]
            if generation.get("finish_reason") == "abort":
                # Cancelled from the status page or by an unload, possibly
                # inside a call. No incomplete reason the API defines says
                # cancelled, so the response fails, keeping its output so far
                # and the tokens it used
                accumulator.record_usage(generation)
                for event in accumulator.release_text():
                    yield event
                raise InvalidModelOutput(CANCELLED)
            if generation.get("finish_reason"):
                for event in accumulator.finish(generation):
                    yield event
                break
        if not accumulator.finished:
            raise InvalidModelOutput("Generation ended without a terminal result")
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        xlogger.error("Responses generation failed", {"error": str(exc)})
        message = (
            str(exc)
            if isinstance(exc, InvalidModelOutput)
            else "Generation failed; check server logs."
        )
        for event in accumulator.fail(message):
            yield event
    finally:
        # SSE disconnects cancel an AnyIO task group. Cleanup must survive that
        # cancellation scope so backend jobs and their cache allocations are freed.
        with anyio.CancelScope(shield=True):
            try:
                if source is not None:
                    await source.aclose()
            finally:
                await disconnect_handler.cleanup()


async def stream_response(events):
    try:
        async for event in events:
            yield {"event": event["type"], "data": json.dumps(event, ensure_ascii=False)}
    finally:
        with anyio.CancelScope(shield=True):
            await events.aclose()


async def collect_response(events):
    result = None
    async for event in events:
        if event["type"] in {"response.completed", "response.incomplete", "response.failed"}:
            result = event["response"]
    return result
