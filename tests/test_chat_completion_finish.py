"""
How a chat completion choice ends, and the order of its stream frames.

- Tool calls are made only by a generation that ended on its own and parsed to
  at least one call. A call cut off by max_tokens keeps finish_reason length,
  and tool text that makes no call is returned as content: finish_reason
  tool_calls always comes with calls, and the model's output is never dropped.
- Every choice ends with a finish reason, even when the backend's generation
  stops without one, and the stream ends once every choice has finished.
- Frames follow the order of generation within a chunk: text written before a
  tool call goes out before it.

The backend container is mocked, as in the other chat completion tests.
"""

import asyncio
import random
import json
import pathlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from endpoints.OAI.types.chat_completion import ChatCompletionLogprob, ChatCompletionRequest
from endpoints.OAI.types.completion import CompletionRequest
from endpoints.OAI.utils import chat_completion as cc
from endpoints.OAI.utils import completion as oai_completion
from endpoints.OAI.utils.tools import get_toolcall_tags

LT, GT = chr(60), chr(62)
QS, QE = get_toolcall_tags("qwen3_coder")
HS, HE = get_toolcall_tags("hermes")
RS, RE = LT + "think" + GT, LT + "/think" + GT

QWEN_CALL = (
    QS + f"{LT}function=f{GT}\n{LT}parameter=a{GT}\nx\n{LT}/parameter{GT}\n{LT}/function{GT}\n" + QE
)
QWEN_CUT = QS + f"{LT}function=f{GT}\n{LT}parameter=a{GT}\nlong val"
HERMES_CALL = HS + '{"name": "f", "arguments": {"a": 1}}' + HE
HERMES_BAD = HS + '{"name": "f", "arguments": {"a": 1}' + HE  # missing a brace
HERMES_CUT = HS + '{"name": "f", "argu'

STOP = ("stop", "stop_token")
LENGTH = ("length", "max_new_tokens")


def make_mc(
    chunks,
    finish=STOP,
    tool_format="qwen3_coder",
    pause=0.0,
    cleanup_delay=0.0,
    no_finish_for=(),
    stream_tool_arguments=False,
):
    """
    A mocked container streaming chunks, then a finish chunk (none if finish is
    None, as for a cancelled job, or for the request ids in no_finish_for).
    pause sleeps before each chunk, as the real backend awaits its job queue;
    cleanup_delay sleeps when the generation is closed.
    """

    mc = SimpleNamespace(
        harmony=False,
        muse_glimmer=False,
        tool_format=tool_format,
        reasoning=True,
        reasoning_start_token=RS,
        reasoning_end_token=RE,
        reasoning_budget_tokens=None,
        reasoning_budget_message=None,
        tool_calls_in_reasoning=True,
        start_in_reasoning="never",
        stream_tool_arguments=stream_tool_arguments,
    )

    async def stream_generate(request_id, *args, **kwargs):
        try:
            for chunk in chunks:
                if pause:
                    await asyncio.sleep(pause)
                if isinstance(chunk, dict):
                    yield chunk
                else:
                    yield {"text": chunk, "token_ids": [1]}
            if finish is not None and request_id not in no_finish_for:
                yield {
                    "text": "",
                    "finish_reason": finish[0],
                    "eos_reason": finish[1],
                    "prompt_tokens": 10,
                    "gen_tokens": len(chunks),
                    "prompt_time": 0.1,
                    "gen_time": 0.2,
                    "total_time": 0.3,
                }
            elif pause:
                await asyncio.sleep(pause)
        finally:
            if cleanup_delay:
                await asyncio.sleep(cleanup_delay)

    mc.stream_generate = stream_generate
    mc.constrain_generation_output = lambda *a, **k: False
    mc.set_generation_phase = lambda *a, **k: True
    return mc


def make_request(**kwargs):
    kwargs.setdefault("messages", [{"role": "user", "content": "hi"}])
    kwargs.setdefault(
        "tools",
        [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
    )
    return ChatCompletionRequest(**kwargs)


class FakeDisconnectHandler:
    async def cleanup(self):
        pass


def http_request():
    return SimpleNamespace(state=SimpleNamespace(id="rid", serial=1))


async def stream_chunks(mc, data, timeout=3.0):
    """The SSE payloads of a streamed chat completion, decoded; [DONE] as is."""

    async def collect():
        out = []
        async for item in cc.stream_generate_chat_completion(
            "PROMPT", None, data, http_request(), pathlib.Path("m"), FakeDisconnectHandler()
        ):
            out.append(item if item == "[DONE]" else json.loads(item))
        return out

    with patch.object(cc, "model") as mocked:
        mocked.container = mc
        return await asyncio.wait_for(collect(), timeout)


async def complete(mc, data):
    with patch.object(cc, "model") as mocked:
        mocked.container = mc
        return await cc.generate_chat_completion(
            "PROMPT", None, data, http_request(), pathlib.Path("m"), FakeDisconnectHandler()
        )


def deltas(chunks):
    return [c["choices"][0]["delta"] for c in chunks if c != "[DONE]"]


def text_of(chunks, field="content"):
    return "".join(d.get(field, "") for d in deltas(chunks))


def finish_reasons(chunks):
    return [c["choices"][0]["finish_reason"] for c in chunks if c != "[DONE]"]


class ToolCallFinishTests(unittest.IsolatedAsyncioTestCase):
    async def test_cut_off_call_keeps_length_non_streaming(self):
        response = await complete(make_mc(["Checking. ", QWEN_CUT], finish=LENGTH), make_request())

        choice = response.choices[0]
        self.assertEqual(choice.finish_reason, "length")
        self.assertIsNone(choice.message.tool_calls)
        self.assertEqual(choice.message.content, "Checking. " + QWEN_CUT)

    async def test_unparseable_call_returned_as_content_non_streaming(self):
        response = await complete(
            make_mc(["Before ", HERMES_BAD, " after"], tool_format="hermes"), make_request()
        )

        choice = response.choices[0]
        self.assertEqual(choice.finish_reason, "stop")
        self.assertIsNone(choice.message.tool_calls)
        # In the order generated, around the surrounding content
        self.assertEqual(choice.message.content, "Before " + HERMES_BAD + " after")

    async def test_valid_call_still_makes_tool_calls_non_streaming(self):
        response = await complete(
            make_mc(["Sure. ", HERMES_CALL], tool_format="hermes"), make_request()
        )

        choice = response.choices[0]
        self.assertEqual(choice.finish_reason, "tool_calls")
        self.assertEqual(choice.message.tool_calls[0].function.name, "f")
        self.assertEqual(choice.message.content, "Sure. ")

    async def test_unparseable_call_returned_as_content_streaming(self):
        chunks = await stream_chunks(
            make_mc(["Hm. ", HERMES_BAD], tool_format="hermes"), make_request(stream=True)
        )

        self.assertFalse([d for d in deltas(chunks) if d.get("tool_calls")])
        self.assertEqual(text_of(chunks), "Hm. " + HERMES_BAD)
        self.assertEqual(finish_reasons(chunks)[-1], "stop")
        self.assertEqual(chunks[-1], "[DONE]")

    async def test_cut_off_call_keeps_length_streaming(self):
        chunks = await stream_chunks(
            make_mc([HERMES_CUT], finish=LENGTH, tool_format="hermes"), make_request(stream=True)
        )

        self.assertFalse([d for d in deltas(chunks) if d.get("tool_calls")])
        self.assertEqual(text_of(chunks), HERMES_CUT)
        self.assertEqual(finish_reasons(chunks)[-1], "length")

    async def test_valid_call_streaming_without_delta_streamer(self):
        chunks = await stream_chunks(
            make_mc([HERMES_CALL], tool_format="hermes"), make_request(stream=True)
        )

        final = chunks[-2]["choices"][0]
        self.assertEqual(final["finish_reason"], "tool_calls")
        self.assertEqual(final["delta"]["tool_calls"][0]["function"]["name"], "f")

    async def test_streamed_fragments_of_a_cut_off_call_keep_length(self):
        # Fragments of the unfinished call already went out and can't be
        # taken back; length tells the client the call is incomplete
        mc = make_mc([QWEN_CUT], finish=LENGTH, stream_tool_arguments=True)
        chunks = await stream_chunks(mc, make_request(stream=True))

        self.assertTrue([d for d in deltas(chunks) if d.get("tool_calls")])
        self.assertEqual(finish_reasons(chunks)[-1], "length")


class ChoiceEndTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream_ends_when_generation_stops_without_finish(self):
        # A cancelled job's generation stops after an await, with no finish.
        # The stream used to wait for a finish forever
        mc = make_mc(["Hello", " world"], finish=None, pause=0.01)

        chunks = await stream_chunks(mc, make_request(stream=True))

        self.assertEqual(text_of(chunks), "Hello world")
        self.assertEqual(finish_reasons(chunks)[-1], "abort")
        self.assertEqual(chunks[-1], "[DONE]")

    async def test_stream_ends_while_a_collector_is_still_closing(self):
        # The finish frame is processed while its collector is still closing
        # the backend generation, which suspends: the stream must end on the
        # finish, not wait for the task
        mc = make_mc(["Hi"], pause=0.01, cleanup_delay=0.2)

        chunks = await stream_chunks(mc, make_request(stream=True, n=2))

        self.assertEqual(chunks[-1], "[DONE]")
        self.assertEqual(
            sorted(
                c["choices"][0]["index"] for c in chunks[:-1] if c["choices"][0]["finish_reason"]
            ),
            [0, 1],
        )

    async def test_non_streaming_generation_without_finish_is_aborted(self):
        response = await complete(make_mc(["Hello"], finish=None, pause=0.01), make_request())

        self.assertEqual(response.choices[0].finish_reason, "abort")
        self.assertEqual(response.choices[0].message.content, "Hello")

    async def test_completions_stream_ends_when_generation_stops_without_finish(self):
        mc = make_mc(["Hello"], finish=None, pause=0.01)
        data = CompletionRequest(prompt="PROMPT", stream=True)

        async def collect():
            out = []
            async for item in oai_completion.stream_generate_completion(
                "PROMPT", data, http_request(), pathlib.Path("m"), FakeDisconnectHandler()
            ):
                out.append(item if item == "[DONE]" else json.loads(item))
            return out

        with patch.object(oai_completion, "model") as mocked:
            mocked.container = mc
            chunks = await asyncio.wait_for(collect(), 3.0)

        self.assertEqual(chunks[-1], "[DONE]")
        self.assertEqual(chunks[-2]["choices"][0]["finish_reason"], "abort")


class FrameOrderTests(unittest.IsolatedAsyncioTestCase):
    async def test_text_before_a_tool_call_in_one_chunk_goes_out_first(self):
        # Speculative decoding merges several tokens into one chunk
        chunks = await stream_chunks(
            make_mc(["Let me check." + QWEN_CALL]), make_request(stream=True)
        )

        kinds = [
            "content" if d.get("content") else "tool"
            for d in deltas(chunks)
            if d.get("content") or d.get("tool_calls")
        ]
        self.assertEqual(kinds[0], "content")
        self.assertEqual(text_of(chunks), "Let me check.")
        self.assertEqual(finish_reasons(chunks)[-1], "tool_calls")

    async def test_reasoning_and_content_in_one_chunk_stay_separate(self):
        chunks = await stream_chunks(
            make_mc([RS + "plan" + RE + "answer"]), make_request(stream=True)
        )

        fields = [
            [k for k in ("reasoning_content", "content") if d.get(k)]
            for d in deltas(chunks)
            if d.get("reasoning_content") or d.get("content")
        ]
        self.assertEqual(fields, [["reasoning_content"], ["content"]])

    async def test_logprobs_ride_on_the_first_content_frame(self):
        # "<" could open a tool tag, so its text is held back while its
        # logprobs are collected; the next chunk resolves it into content and
        # opens a call (a chunk with a tag adds no logprobs of its own). The
        # collected logprobs go out with that content, before the call
        logprob = ChatCompletionLogprob(token="<", logprob=-0.5)
        held = {"text": "<", "token_ids": [1], "logprobs_content": [logprob]}
        resolved = {"text": "b>bold." + QWEN_CALL, "token_ids": [1], "logprobs_content": [logprob]}

        chunks = await stream_chunks(make_mc([held, resolved]), make_request(stream=True))

        frames = [c["choices"][0] for c in chunks if c != "[DONE]"]
        first_tool = next(i for i, f in enumerate(frames) if f["delta"].get("tool_calls"))
        content = [(i, f) for i, f in enumerate(frames) if f["delta"].get("content")]
        self.assertEqual(len(content), 1)
        index, frame = content[0]
        self.assertLess(index, first_tool)
        self.assertEqual(frame["delta"]["content"], "<b>bold.")
        self.assertEqual(len(frame["logprobs"]["content"]), 1)


class ReviewFollowUpTests(unittest.IsolatedAsyncioTestCase):
    """Cases a review of the first fix found."""

    async def test_streamed_call_cut_by_a_stop_string_is_not_tool_calls(self):
        # A stop string ends the generation inside a call: the backend reports
        # stop, fragments of the call went out, and no complete call exists
        mc = make_mc([QWEN_CUT], stream_tool_arguments=True)
        chunks = await stream_chunks(mc, make_request(stream=True))

        self.assertTrue([d for d in deltas(chunks) if d.get("tool_calls")])
        self.assertEqual(finish_reasons(chunks)[-1], "stop")

    async def test_streamed_complete_call_is_still_tool_calls(self):
        for stream_tool_arguments in (False, True):
            with self.subTest(stream_tool_arguments=stream_tool_arguments):
                mc = make_mc([QWEN_CALL], stream_tool_arguments=stream_tool_arguments)
                chunks = await stream_chunks(mc, make_request(stream=True))
                self.assertEqual(finish_reasons(chunks)[-1], "tool_calls")

    async def test_calls_go_out_with_the_last_chunk_by_default(self):
        # Once they parse strictly, as in the Messages and Responses APIs: no
        # piece of a call reaches the client before it is checked
        mc = make_mc(["Checking. ", QWEN_CALL[:30], QWEN_CALL[30:], " Done."])
        chunks = await stream_chunks(mc, make_request(stream=True))
        with_calls = [
            i for i, c in enumerate(chunks) if any(d.get("tool_calls") for d in deltas([c]))
        ]
        self.assertEqual(len(with_calls), 1)
        self.assertEqual(finish_reasons(chunks)[-1], "tool_calls")
        call = [tc for d in deltas(chunks) for tc in d.get("tool_calls") or []]
        self.assertEqual(len(call), 1)
        self.assertEqual(json.loads(call[0]["function"]["arguments"]), {"a": "x"})
        # On a model loaded with stream_tool_arguments they stream in pieces
        mc = make_mc(
            ["Checking. ", QWEN_CALL[:30], QWEN_CALL[30:], " Done."], stream_tool_arguments=True
        )
        chunks = await stream_chunks(mc, make_request(stream=True))
        with_calls = [
            i for i, c in enumerate(chunks) if any(d.get("tool_calls") for d in deltas([c]))
        ]
        self.assertGreater(len(with_calls), 1)

    async def test_aborted_choice_beside_a_finished_one_streaming_usage(self):
        mc = make_mc(["Hi"], pause=0.01, no_finish_for=("rid-1",))
        data = make_request(stream=True, n=2, stream_options={"include_usage": True})

        chunks = await stream_chunks(mc, data)

        self.assertEqual(chunks[-1], "[DONE]")
        self.assertFalse([c for c in chunks if c != "[DONE]" and "error" in c])
        usage = chunks[-2]["usage"]
        self.assertEqual((usage["prompt_tokens"], usage["completion_tokens"]), (10, 1))
        finishes = {
            c["choices"][0]["index"]: c["choices"][0]["finish_reason"]
            for c in chunks[:-1]
            if c["choices"][0]["finish_reason"]
        }
        self.assertEqual(finishes, {0: "stop", 1: "abort"})

    async def test_aborted_choice_beside_a_finished_one_non_streaming(self):
        mc = make_mc(["Hi"], pause=0.01, no_finish_for=("rid-1",))

        response = await complete(mc, make_request(n=2))

        self.assertEqual([c.finish_reason for c in response.choices], ["stop", "abort"])
        self.assertEqual(response.usage.completion_tokens, 1)

    async def test_only_choice_aborted_streaming_usage(self):
        mc = make_mc(["Hi"], finish=None, pause=0.01)
        data = make_request(stream=True, stream_options={"include_usage": True})

        chunks = await stream_chunks(mc, data)

        self.assertEqual(chunks[-1], "[DONE]")
        self.assertEqual(chunks[-2]["choices"][0]["finish_reason"], "abort")
        self.assertEqual(chunks[-2]["usage"]["total_tokens"], 0)

    async def test_malformed_call_streams_in_place(self):
        mc = make_mc(["Before ", HERMES_BAD, " after"], tool_format="hermes")

        chunks = await stream_chunks(mc, make_request(stream=True))
        response = await complete(mc, make_request())

        # The block is resolved, and sent, as the next text arrives: before it
        contents = [d["content"] for d in deltas(chunks) if d.get("content")]
        self.assertEqual(contents, ["Before ", HERMES_BAD + " after"])
        self.assertEqual(response.choices[0].message.content, "".join(contents))
        self.assertEqual(finish_reasons(chunks)[-1], "stop")

    async def test_malformed_call_in_place_within_one_chunk(self):
        mc = make_mc(["Before " + HERMES_BAD + " after"], tool_format="hermes")

        chunks = await stream_chunks(mc, make_request(stream=True))

        self.assertEqual(text_of(chunks), "Before " + HERMES_BAD + " after")

    async def test_malformed_call_inside_reasoning_stays_in_reasoning(self):
        mc = make_mc([RS + "plan " + HERMES_BAD + " more" + RE + "answer"], tool_format="hermes")

        chunks = await stream_chunks(mc, make_request(stream=True))
        response = await complete(mc, make_request())

        reasoning = "plan " + HERMES_BAD + " more"
        self.assertEqual(text_of(chunks, "reasoning_content"), reasoning)
        self.assertEqual(text_of(chunks), "answer")
        self.assertEqual(response.choices[0].message.reasoning_content, reasoning)
        self.assertEqual(response.choices[0].message.content, "answer")

    async def test_valid_call_then_cut_off_keeps_order(self):
        # A complete call, more text, then the token limit: no call is made,
        # and the call's text stands where it was written, in both modes
        mc = make_mc([HERMES_CALL, " and then"], finish=LENGTH, tool_format="hermes")

        chunks = await stream_chunks(mc, make_request(stream=True))
        response = await complete(mc, make_request())

        self.assertEqual(text_of(chunks), HERMES_CALL + " and then")
        self.assertEqual(response.choices[0].message.content, HERMES_CALL + " and then")
        self.assertEqual(response.choices[0].finish_reason, "length")
        self.assertIsNone(response.choices[0].message.tool_calls)

    async def test_valid_call_text_then_truncated_call_keeps_order(self):
        mc = make_mc([HERMES_CALL, " then ", HERMES_CUT], finish=LENGTH, tool_format="hermes")

        chunks = await stream_chunks(mc, make_request(stream=True))
        response = await complete(mc, make_request())

        expected = HERMES_CALL + " then " + HERMES_CUT
        self.assertEqual(text_of(chunks), expected)
        self.assertEqual(response.choices[0].message.content, expected)
        self.assertEqual(finish_reasons(chunks)[-1], "length")

    async def test_text_after_a_made_call_comes_without_the_call(self):
        # Held until the finish says the call is made; then sent without it
        mc = make_mc(["Sure. ", HERMES_CALL, " done"], tool_format="hermes")

        chunks = await stream_chunks(mc, make_request(stream=True))
        response = await complete(mc, make_request())

        self.assertEqual(text_of(chunks), "Sure.  done")
        self.assertEqual(finish_reasons(chunks)[-1], "tool_calls")
        self.assertEqual(response.choices[0].message.content, "Sure.  done")
        self.assertEqual(len(response.choices[0].message.tool_calls), 1)

    async def test_malformed_call_right_after_think_is_reasoning(self):
        mc = make_mc([RS + HERMES_BAD + " more" + RE + "answer"], tool_format="hermes")

        chunks = await stream_chunks(mc, make_request(stream=True))
        response = await complete(mc, make_request())

        self.assertEqual(text_of(chunks, "reasoning_content"), HERMES_BAD + " more")
        self.assertEqual(text_of(chunks), "answer")
        self.assertEqual(response.choices[0].message.reasoning_content, HERMES_BAD + " more")
        self.assertEqual(response.choices[0].message.content, "answer")

    async def test_malformed_call_right_after_end_of_think_is_content(self):
        mc = make_mc([RS + "plan" + RE + HERMES_BAD], tool_format="hermes")

        chunks = await stream_chunks(mc, make_request(stream=True))
        response = await complete(mc, make_request())

        self.assertEqual(text_of(chunks, "reasoning_content"), "plan")
        self.assertEqual(text_of(chunks), HERMES_BAD)
        self.assertEqual(response.choices[0].message.reasoning_content, "plan")
        self.assertEqual(response.choices[0].message.content, HERMES_BAD)

    async def test_phase_markers_survive_across_chunks(self):
        # The end of reasoning and the call arrive in separate chunks
        mc = make_mc([RS + "plan", RE, HERMES_BAD], tool_format="hermes")

        chunks = await stream_chunks(mc, make_request(stream=True))

        self.assertEqual(text_of(chunks, "reasoning_content"), "plan")
        self.assertEqual(text_of(chunks), HERMES_BAD)

    async def test_text_held_by_the_parser_survives_a_missing_finish(self):
        # "<tool_" could open a tool tag, so the parser holds it back
        partial = "Hello" + QS[:6]
        mc = make_mc([partial], finish=None, pause=0.01)

        chunks = await stream_chunks(mc, make_request(stream=True))
        response = await complete(mc, make_request())

        self.assertEqual(text_of(chunks), partial)
        self.assertEqual(finish_reasons(chunks)[-1], "abort")
        self.assertEqual(response.choices[0].message.content, partial)
        self.assertEqual(response.choices[0].finish_reason, "abort")

    async def test_unclosed_call_without_finish_is_output(self):
        mc = make_mc(["Ok " + HERMES_CUT], finish=None, pause=0.01, tool_format="hermes")

        chunks = await stream_chunks(mc, make_request(stream=True))

        self.assertEqual(text_of(chunks), "Ok " + HERMES_CUT)
        self.assertEqual(finish_reasons(chunks)[-1], "abort")


class DeferredLogprobTests(unittest.IsolatedAsyncioTestCase):
    """Held text keeps its own tokens' logprobs when it is released."""

    async def test_each_released_frame_carries_its_own_logprobs(self):
        def lp(token):
            return ChatCompletionLogprob(token=token, logprob=-0.5)

        def chunk(text, *tokens):
            return {"text": text, "token_ids": [1], "logprobs_content": [lp(t) for t in tokens]}

        # Held behind a complete call: "ab", a reasoning frame, then "d"
        chunks = [
            HERMES_CALL,
            chunk("ab", "a", "b"),
            RS + "c" + RE,
            chunk("d", "d"),
        ]
        mc = make_mc(chunks, tool_format="hermes")

        stream = await stream_chunks(mc, make_request(stream=True))
        response = await complete(mc, make_request())

        content_frames = [
            c["choices"][0]
            for c in stream
            if c != "[DONE]" and c["choices"][0]["delta"].get("content")
        ]
        self.assertEqual([f["delta"]["content"] for f in content_frames], ["ab", "d"])
        self.assertEqual(
            [[t["token"] for t in f["logprobs"]["content"]] for f in content_frames],
            [["a", "b"], ["d"]],
        )
        self.assertEqual(finish_reasons(stream)[-1], "tool_calls")
        self.assertEqual([t.token for t in response.choices[0].logprobs.content], ["a", "b", "d"])


def lp(token):
    return ChatCompletionLogprob(token=token, logprob=-0.5)


def lp_chunk(text, *tokens):
    return {"text": text, "token_ids": [1], "logprobs_content": [lp(t) for t in tokens]}


async def content_logprobs(mc):
    """The streamed content frames as (text, tokens), and the non-streamed tokens."""

    stream = await stream_chunks(mc, make_request(stream=True))
    response = await complete(mc, make_request())
    frames = [
        c["choices"][0] for c in stream if c != "[DONE]" and c["choices"][0]["delta"].get("content")
    ]
    streamed = [
        (f["delta"]["content"], [t["token"] for t in (f.get("logprobs") or {}).get("content", [])])
        for f in frames
    ]
    return streamed, [t.token for t in response.choices[0].logprobs.content]


class HeldTextLogprobTests(unittest.IsolatedAsyncioTestCase):
    """A token's logprob goes out with the text that completes it, never before."""

    async def test_held_tag_prefix_keeps_its_logprob_until_released(self):
        # "<" could open a tag, so the parser holds it back with the first chunk
        mc = make_mc([lp_chunk("abc<", "abc", "<"), lp_chunk("b>", "b>")])
        streamed, tokens = await content_logprobs(mc)
        self.assertEqual(streamed, [("abc", ["abc"]), ("<b>", ["<", "b>"])])
        self.assertEqual(tokens, ["abc", "<", "b>"])

    async def test_token_across_the_hold_goes_with_the_text_that_ends_it(self):
        mc = make_mc([lp_chunk("ab<", "a", "b<"), lp_chunk("i>", "i>")])
        streamed, _ = await content_logprobs(mc)
        self.assertEqual(streamed, [("ab", ["a"]), ("<i>", ["b<", "i>"])])

    async def test_held_text_that_opens_a_call_takes_its_logprob_along(self):
        # The held "<" is the start of a call tag: no content carries its
        # logprob (a chunk with a tag adds none of its own)
        mc = make_mc(
            [lp_chunk("x<", "x", "<"), HERMES_CALL[1:], lp_chunk("y", "y")],
            tool_format="hermes",
        )
        streamed, tokens = await content_logprobs(mc)
        self.assertEqual(streamed, [("x", ["x"]), ("y", ["y"])])
        self.assertEqual(tokens, ["x", "y"])

    async def test_held_text_that_ends_in_a_stray_tag_takes_its_logprob_along(self):
        # A stray end-of-reasoning tag in content: the next content text isn't
        # the held text, so it doesn't get the held text's logprob
        mc = make_mc([lp_chunk("a" + RE[:2], "a", RE[:2]), RE[2:] + "b", lp_chunk("c", "c")])
        streamed, tokens = await content_logprobs(mc)
        self.assertEqual(streamed, [("a", ["a"]), ("b", []), ("c", ["c"])])
        self.assertEqual(tokens, ["a", "c"])

    async def test_whitespace_before_a_call_takes_no_content_logprob_along(self):
        # The newline held after the reasoning led up to the call: the content
        # after the call has its own text and logprobs, not the call's tokens
        call_tokens = [QS, "<function=f>", "\n<parameter=a>\nx\n</parameter>\n</function>\n"]
        call_tokens += [QE[:-1], QE[-1]]
        assert "".join(call_tokens) == QWEN_CALL
        chunks = [lp_chunk(RS + "hm", RS, "hm"), lp_chunk(RE, RE), lp_chunk("\n\n", "\n\n")]
        chunks += [lp_chunk(t, t) for t in call_tokens]
        chunks += [lp_chunk("Hello", "Hello")]
        streamed, tokens = await content_logprobs(make_mc(chunks))
        self.assertEqual(streamed, [("Hello", ["Hello"])])
        self.assertEqual(tokens, ["Hello"])

    async def test_held_text_released_by_the_finish_keeps_its_logprob(self):
        mc = make_mc([lp_chunk("ok <", "ok", " <")])
        streamed, tokens = await content_logprobs(mc)
        self.assertEqual(streamed, [("ok ", ["ok"]), ("<", [" <"])])
        self.assertEqual(tokens, ["ok", " <"])


class TagChunkLogprobTests(unittest.IsolatedAsyncioTestCase):
    """
    A chunk can hold several tokens (drafting accepts them together): the end of
    the reasoning and the first words of the answer often come in one. The
    content after the tag keeps its tokens' logprobs; a short answer would
    otherwise have none.
    """

    async def test_answer_after_the_end_of_reasoning(self):
        mc = make_mc(
            [
                lp_chunk(RS + "hmm", RS, "hmm"),
                lp_chunk(RE + "\nMercury", RE, "\n", "Mer", "cury"),
                lp_chunk(", Venus", ",", " Venus"),
            ]
        )
        streamed, tokens = await content_logprobs(mc)
        self.assertEqual(
            streamed, [("\nMercury", ["\n", "Mer", "cury"]), (", Venus", [",", " Venus"])]
        )
        self.assertEqual(tokens, ["\n", "Mer", "cury", ",", " Venus"])

    async def test_one_word_answer_in_the_last_chunk(self):
        mc = make_mc([lp_chunk(RS + "hmm" + RE + "Yes", RS, "hmm", RE, "Yes")])
        streamed, tokens = await content_logprobs(mc)
        self.assertEqual(streamed, [("Yes", ["Yes"])])
        self.assertEqual(tokens, ["Yes"])

    async def test_held_text_after_the_tag_waits_for_its_release(self):
        mc = make_mc([lp_chunk(RE + "ok <", RE, "ok", " <"), lp_chunk("b>", "b>")])
        streamed, tokens = await content_logprobs(mc)
        self.assertEqual(streamed, [("ok ", ["ok"]), ("<b>", [" <", "b>"])])
        self.assertEqual(tokens, ["ok", " <", "b>"])

    async def test_content_on_both_sides_of_a_tag(self):
        # Each text keeps its own tokens' logprobs
        mc = make_mc([lp_chunk("A" + RS + "think" + RE + "B", "A", RS, "think", RE, "B")])
        streamed, tokens = await content_logprobs(mc)
        self.assertEqual(streamed, [("A", ["A"]), ("B", ["B"])])
        self.assertEqual(tokens, ["A", "B"])

    async def test_content_on_both_sides_of_a_call(self):
        mc = make_mc(
            [lp_chunk("Sure." + HERMES_CALL + "Done", "Sure", ".", HERMES_CALL, "Done")],
            tool_format="hermes",
        )
        streamed, tokens = await content_logprobs(mc)
        self.assertEqual(streamed, [("Sure.", ["Sure", "."]), ("Done", ["Done"])])
        self.assertEqual(tokens, ["Sure", ".", "Done"])

    async def test_content_between_two_tags(self):
        chunk = lp_chunk(RS + "a" + RE + "mid" + RS + "b", RS, "a", RE, "mid", RS, "b")
        # The last chunk comes without logprobs: its text has none to go with
        mc = make_mc([chunk, RE + "end"])
        streamed, tokens = await content_logprobs(mc)
        self.assertEqual(streamed, [("mid", ["mid"]), ("end", [])])
        self.assertEqual(tokens, ["mid"])

    async def test_logprobs_dont_depend_on_the_chunking(self):
        tokens = [RS, "x", RE, "A", RS, "y", RE, "B", ",", " C"]
        text = "".join(tokens)
        whole = make_mc([lp_chunk(text, *tokens)])
        single = make_mc([lp_chunk(t, t) for t in tokens])
        pairs = make_mc([lp_chunk(a + b, a, b) for a, b in zip(tokens[::2], tokens[1::2])])
        expected = ["A", "B", ",", " C"]
        for mc in (whole, single, pairs):
            streamed, all_tokens = await content_logprobs(mc)
            self.assertEqual(all_tokens, expected)
            self.assertEqual("".join(text for text, _ in streamed), "AB, C")
            self.assertEqual([t for _, ts in streamed for t in ts], expected)

    async def test_random_chunkings_agree(self):
        # A tag split across tokens, the newline held after the reasoning, a
        # held "<" that turns out to be text, and a tag that is one token
        tokens = [RS, "x", RE[:2], RE[2:-1], RE[-1] + "\n", "A", " <", "b>"]
        tokens += [RS, "y", RE, "\n", "Z"]
        rng = random.Random(0)
        results = set()
        for trial in range(30):
            cuts = sorted(rng.sample(range(1, len(tokens)), rng.randint(0, len(tokens) - 1)))
            groups = [tokens[a:b] for a, b in zip([0, *cuts], [*cuts, len(tokens)])]
            streamed, all_tokens = await content_logprobs(
                make_mc([lp_chunk("".join(g), *g) for g in groups])
            )
            results.add(("".join(text for text, _ in streamed), tuple(all_tokens)))
        self.assertEqual(results, {("\nA <b>\nZ", ("A", " <", "b>", "\n", "Z"))})

    async def test_json_after_a_split_tag_keeps_its_logprobs(self):
        # The token ending the tag holds the newline the strip removes: it goes,
        # and the JSON keeps its own
        pieces = [RS, "hmm", RE[:2], RE[2:-1], RE[-1] + "\n", "{}"]
        data = {"tools": None, "json_schema": {"type": "object"}}
        for chunks in ([lp_chunk("".join(pieces), *pieces)], [lp_chunk(p, p) for p in pieces]):
            mc = make_mc(chunks)
            response = await complete(mc, make_request(**data))
            self.assertEqual(response.choices[0].message.content, "{}")
            self.assertEqual([t.token for t in response.choices[0].logprobs.content], ["{}"])

    async def test_stripped_json_lead_takes_its_logprobs_along(self):
        # The client gets the JSON alone, and its logprobs alone: a token cut by
        # the strip stands for neither part
        for chunks, expected in (
            ([lp_chunk("   ", "   "), lp_chunk("{}", "{}")], ["{}"]),
            ([lp_chunk(" {}", " {", "}")], ["}"]),
        ):
            mc = make_mc(chunks)
            data = {"tools": None, "json_schema": {"type": "object"}}
            stream = await stream_chunks(mc, make_request(stream=True, **data))
            frames = [c["choices"][0] for c in stream if c != "[DONE]"]
            content = [f for f in frames if f["delta"].get("content")]
            self.assertEqual("".join(f["delta"]["content"] for f in content), "{}")
            self.assertEqual(
                [t["token"] for f in content for t in (f.get("logprobs") or {}).get("content", [])],
                expected,
            )
            response = await complete(mc, make_request(**data))
            self.assertEqual([t.token for t in response.choices[0].logprobs.content], expected)

    async def test_token_ending_a_split_tag_stays_out_when_released(self):
        # ">" + "\n" ends the tag, and the parser holds the newline after the
        # reasoning until the answer comes: the token goes out with no text
        pieces = [RS, "hmm", RE[:2], RE[2:-1], RE[-1] + "\n", "Answer"]
        for chunks in (
            [lp_chunk("".join(pieces), *pieces)],
            [lp_chunk(piece, piece) for piece in pieces],
        ):
            streamed, tokens = await content_logprobs(make_mc(chunks))
            self.assertEqual("".join(text for text, _ in streamed), "\nAnswer")
            self.assertEqual(tokens, ["Answer"])

    async def test_token_across_the_tag_is_left_out(self):
        # Its text isn't all content, so it can't stand for any of it, and the
        # tokens before it aren't matched either
        mc = make_mc([lp_chunk(RS + "hm" + RE + "Yes", RS, "hm" + RE[:3], RE[3:] + "Ye", "s")])
        streamed, tokens = await content_logprobs(mc)
        self.assertEqual(streamed, [("Yes", ["s"])])
        self.assertEqual(tokens, ["s"])


if __name__ == "__main__":
    unittest.main()
