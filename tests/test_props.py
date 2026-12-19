"""GET /props: the loaded model's properties and what its chat template can render."""

import asyncio
import json
import pathlib
import subprocess
from types import SimpleNamespace
from unittest import mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from common import auth, model, optional_dependencies, sampling
from common.tabby_config import config
from common.templating import PromptTemplate
from common.transformers_utils import HuggingFaceConfig
from endpoints.core.router import router
from endpoints.core.types.model import ModelCard, ModelCardParameters
from endpoints.OAI.utils.template_caps import MARKERS, _render

PLAIN = (
    "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}\n{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}"
)
TOOLS = (
    "{% if tools %}Tools: {{ tools | tojson }}\n{% endif %}"
    "{% for m in messages %}<|{{ m.role }}|>"
    "{% if m.reasoning_content %}<think>{{ m.reasoning_content }}</think>{% endif %}"
    "{{ m.content }}"
    "{% for call in m.tool_calls or [] %}"
    "<call>{{ call.function.name }}"
    "{% for key, value in call.function.arguments.items() %}{{ key }}={{ value }}{% endfor %}"
    "</call>{% endfor %}\n{% endfor %}"
)
ALL_CAPS = {
    "supports_string_content",
    "supports_typed_content",
    "supports_tools",
    "supports_tool_calls",
    "supports_parallel_tool_calls",
    "supports_system_role",
    "supports_preserve_reasoning",
    "supports_reasoning_effort",
    "supports_object_arguments",
}


class FakeContainer:
    """The parts of a container that /props and prompt rendering read."""

    loaded = True
    max_seq_len = 4096
    use_vision = True
    harmony = False

    def __init__(self, model_dir, template=PLAIN, quantization=None):
        self.model_dir = model_dir
        self.prompt_template = PromptTemplate("test", template) if template else None
        self.template_vars_default = {}
        self.template_vars_force = {}
        self.hf_model = SimpleNamespace(
            hf_config=HuggingFaceConfig(quantization_config=quantization)
        )

    def get_special_tokens(self):
        return {"bos_token": "<s>", "eos_token": "</s>", "pad_token": None, "unk_token": None}

    def model_info(self):
        template = self.prompt_template
        return ModelCard(
            id=self.model_dir.name,
            parameters=ModelCardParameters(
                max_seq_len=self.max_seq_len,
                max_batch_size=4,
                use_vision=self.use_vision,
                prompt_template_content=template.raw_template if template else None,
            ),
        )


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A server with one model loaded, another on disk, and loads recorded."""

    for name in ("loaded/4bpw", "other"):
        (tmp_path / name).mkdir(parents=True)
        (tmp_path / name / "config.json").write_text(json.dumps({"architectures": ["A"]}))

    keys = auth.AuthKeys(api_key="user", admin_key="admin")
    monkeypatch.setattr(auth, "DISABLE_AUTH", False)
    monkeypatch.setattr(auth, "AUTH_KEYS", keys)
    monkeypatch.setattr(config.model, "model_dir", str(tmp_path))
    monkeypatch.setattr(config.model, "inline_model_loading", True)
    monkeypatch.setattr(config.model, "use_dummy_models", False)
    monkeypatch.setattr(config.draft_model, "draft_model_dir", str(tmp_path / "drafts"))
    monkeypatch.setattr(sampling, "overrides_container", sampling.SamplerOverridesContainer())

    touched = mock.Mock(side_effect=AssertionError("/props must not load or unload a model"))
    for name in ("load_model", "load_model_gen", "unload_model"):
        monkeypatch.setattr(model, name, touched)

    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    def use(**kwargs):
        container = FakeContainer((tmp_path / "loaded/4bpw").resolve(), **kwargs)
        monkeypatch.setattr(model, "container", container)
        return container

    def get(model_id=None, key="admin"):
        params = {} if model_id is None else {"model": model_id}
        return client.get("/props", params=params, headers={"X-Api-Key": key})

    use()
    yield SimpleNamespace(root=tmp_path, use=use, get=get, monkeypatch=monkeypatch)
    touched.assert_not_called()


def caps(env, template, **attributes):
    container = env.use(template=template)
    for name, value in attributes.items():
        setattr(container, name, value)
    response = env.get()
    assert response.status_code == 200
    return response.json()["chat_template_caps"]


def test_existing_fields_are_unchanged(env):
    body = env.get().json()

    assert body["total_slots"] == 4
    assert body["model_path"] == str(env.root / "loaded/4bpw")
    assert body["chat_template"] == PLAIN
    assert body["default_generation_settings"]["n_ctx"] == 4096
    assert body["modalities"]["vision"] is True


def test_no_model_loaded_is_still_a_503(env):
    env.monkeypatch.setattr(model, "container", None)

    assert env.get().status_code == 503
    assert env.get("").status_code == 503


def test_needs_an_api_key(env):
    assert env.get("other", key="wrong").status_code == 401


@pytest.mark.parametrize("key", ["admin", "user"])
def test_loaded_model_under_every_accepted_name(env, key):
    (env.root / "alias").symlink_to(env.root / "loaded/4bpw", target_is_directory=True)

    for name in ("loaded/4bpw", "4bpw", "alias", str(env.root / "loaded/4bpw")):
        response = env.get(name, key=key)
        assert response.status_code == 200, name
        assert response.json()["model_alias"] == "loaded/4bpw"


def test_unloaded_and_unknown_models(env):
    response = env.get("other")
    assert (response.status_code, response.json()["detail"]) == (400, "model is not loaded")

    response = env.get("missing")
    assert (response.status_code, response.json()["detail"]) == (400, "model 'missing' not found")


def test_unloaded_model_is_unknown_to_a_key_that_cannot_list_it(env):
    response = env.get("other", key="user")

    assert (response.status_code, response.json()["detail"]) == (400, "model 'other' not found")


def test_named_model_while_none_is_loaded(env):
    env.monkeypatch.setattr(model, "container", None)

    assert env.get("other").json()["detail"] == "model is not loaded"
    assert env.get("missing").json()["detail"] == "model 'missing' not found"


def test_dummy_name_stands_for_the_loaded_model(env):
    env.monkeypatch.setattr(config.model, "use_dummy_models", True)
    env.monkeypatch.setattr(config.model, "dummy_model_names", ["gpt-3.5-turbo"])

    assert env.get("gpt-3.5-turbo", key="user").json()["model_alias"] == "loaded/4bpw"
    env.monkeypatch.setattr(model, "container", None)
    assert env.get("gpt-3.5-turbo").json()["detail"] == "model is not loaded"


def test_alias_of_a_model_symlinked_into_the_model_dir(env, tmp_path_factory):
    real = tmp_path_factory.mktemp("elsewhere") / "real"
    real.mkdir()
    (real / "config.json").write_text(json.dumps({"architectures": ["A"]}))
    (env.root / "link").symlink_to(real, target_is_directory=True)
    env.use().model_dir = real.resolve()

    # As /v1/models lists it for each key
    assert env.get().json()["model_alias"] == "link"
    assert env.get(key="user").json()["model_alias"] == "real"


def test_plain_template_caps(env):
    assert caps(env, PLAIN) == {
        **dict.fromkeys(ALL_CAPS, False),
        "supports_string_content": True,
        # The server joins the parts into a string
        "supports_typed_content": True,
        "supports_system_role": True,
    }


def test_tool_template_caps(env):
    assert caps(env, TOOLS) == {
        **dict.fromkeys(ALL_CAPS, True),
        "supports_reasoning_effort": False,
        # Requests only take a JSON string, whatever the template reads
        "supports_object_arguments": False,
    }


def test_template_that_renders_only_the_first_call(env):
    result = caps(env, TOOLS.replace("m.tool_calls or []", "(m.tool_calls or [])[:1]"))

    assert result["supports_tool_calls"] is True
    assert result["supports_parallel_tool_calls"] is False


def test_tools_only_mentioned_to_raise(env):
    result = caps(env, "{% if tools %}{{ raise_exception('No tools') }}{% endif %}" + PLAIN)

    assert result["supports_tools"] is False
    assert result["supports_tool_calls"] is False
    assert result["supports_string_content"] is True


def test_template_that_raises_on_system_messages(env):
    result = caps(
        env,
        "{% if messages[0].role == 'system' %}{{ raise_exception('No system') }}{% endif %}"
        + PLAIN,
    )

    assert result["supports_system_role"] is False
    assert result["supports_string_content"] is True


def test_latest_reasoning_only_is_not_preserved(env):
    latest = TOOLS.replace("if m.reasoning_content", "if m.reasoning_content and loop.index > 3")
    assert caps(env, latest)["supports_preserve_reasoning"] is False

    # Dropped by default, but the server asks templates to keep it
    switch = TOOLS.replace(
        "if m.reasoning_content",
        "if m.reasoning_content and (preserve_thinking is defined and preserve_thinking)",
    )
    assert caps(env, switch)["supports_preserve_reasoning"] is True


EFFORT = "{% if enable_thinking %}Effort: {{ 'max' if reasoning_effort == 'max' else 'high' }}{% endif %}"


def test_reasoning_effort(env):
    # Only one value differs, and only with thinking on
    assert caps(env, EFFORT + PLAIN)["supports_reasoning_effort"] is True
    # A value the server forces leaves clients no say
    forced = {"reasoning_effort": "low"}
    assert (
        caps(env, EFFORT + PLAIN, template_vars_force=forced)["supports_reasoning_effort"] is False
    )


def test_inconclusive_reasoning_effort_is_left_out(env):
    # Nothing to compare the one accepted value with
    only_high = (
        "{% if reasoning_effort is defined and reasoning_effort != 'high' %}"
        "{{ raise_exception('high only') }}{% endif %}"
    )
    assert set(caps(env, only_high + PLAIN)) == ALL_CAPS - {"supports_reasoning_effort"}

    # The prompt changes with every render
    ticks = iter(range(1000))
    with mock.patch.dict(PromptTemplate.environment.globals, {"tick": lambda: next(ticks)}):
        assert set(caps(env, "{{ tick() }}" + PLAIN)) == ALL_CAPS - {"supports_reasoning_effort"}


def test_template_that_always_raises(env):
    template = "{{ raise_exception('broken') }}"

    assert caps(env, template) == dict.fromkeys(ALL_CAPS, False)
    assert env.get().json()["chat_template"] == template


def test_no_template_has_no_caps(env):
    env.use(template=None)
    body = env.get().json()

    assert body["chat_template"] == ""
    assert "chat_template_caps" not in body


def test_caps_are_found_once_per_template(env):
    container = env.use()
    with mock.patch.object(
        PromptTemplate, "render", autospec=True, side_effect=PromptTemplate.render
    ) as render:
        env.get()
        count = render.call_count
        assert count > 0
        env.get()
        assert render.call_count == count

        # As /v1/template/switch does
        container.prompt_template = PromptTemplate("new", TOOLS)
        assert env.get().json()["chat_template_caps"]["supports_tools"] is True
        assert render.call_count > count


def test_probes_render_what_requests_do(env):
    """The probe shortcut past sampler validation must not change the prompt."""

    from endpoints.OAI.types.chat_completion import ChatCompletionRequest
    from endpoints.OAI.utils.chat_completion import apply_chat_template

    container = env.use(template=TOOLS + "{{ reasoning_effort }}{{ functions }}")
    container.hf_model.add_bos_token = lambda: False
    messages = [
        {"role": "developer", "content": "Be brief."},
        {"role": "user", "content": [{"type": "text", "text": MARKERS[0]}]},
    ]
    request = ChatCompletionRequest(messages=messages, reasoning_effort="low")

    probed = asyncio.run(
        _render(ChatCompletionRequest(messages=[]), messages, reasoning_effort="low")
    )
    sent, _ = asyncio.run(apply_chat_template(request))
    assert probed == sent
    assert "<|system|>" in probed


def params(env):
    return env.get().json()["default_generation_settings"]["params"]


def test_default_params(env):
    result = params(env)

    assert result["temperature"] == 1.0
    assert result["repeat_penalty"] == 1.0
    # llama.cpp's values for the whole context and no limit
    assert result["repeat_last_n"] == -1
    assert result["dry_penalty_last_n"] == -1
    assert result["max_tokens"] == -1
    # Accepted in requests, but the backend ignores it
    assert "typical_p" not in result


def test_default_params_reflect_overrides(env):
    sampling.overrides_container.overrides = {
        "temperature": {"override": 0.6},
        "repetition_penalty": {"override": 1.1, "force": True},
        "penalty_range": {"override": 256},
        "dry_range": {"override": 512},
        "max_tokens": {"override": 300},
        "top_p": {"override": 0.9},
    }
    # The loaded model's own sampling section
    sampling.overrides_container.model_overrides = {"top_p": {"override": 0.8}}
    result = params(env)

    assert result["temperature"] == 0.6
    assert result["repeat_penalty"] == 1.1
    assert result["repeat_last_n"] == 256
    assert result["dry_penalty_last_n"] == 512
    assert result["max_tokens"] == 300
    assert result["top_p"] == 0.8

    sampling.overrides_container.overrides["repetition_decay"] = {"override": 64}
    assert "repeat_last_n" not in params(env)


def test_invalid_overrides_leave_the_params_out(env):
    sampling.overrides_container.overrides = {"min_temp": {"override": 5.0}}
    body = env.get().json()

    assert body["default_generation_settings"] == {"n_ctx": 4096}
    # Every chat request fails as well. Found once that is fixed
    assert "chat_template_caps" not in body
    sampling.overrides_container.overrides = {}
    assert env.get().json()["chat_template_caps"]["supports_string_content"] is True


def test_smaller_fields(env):
    env.use(quantization={"quant_method": "exl3", "bits": 4})
    body = env.get().json()

    assert body["modalities"] == {"vision": True, "audio": False, "video": False}
    assert body["model_ftype"] == "exl3 4.0bpw"
    assert body["build_info"].startswith("tabbyAPI")


@pytest.mark.parametrize(
    "quantization, expected",
    [
        (None, None),
        ({"bits": 4}, None),
        ({"quant_method": "exl3"}, "exl3"),
        ({"quant_method": "exl3", "avg_bits": 2.92}, "exl3 2.92bpw"),
    ],
)
def test_model_ftype(env, quantization, expected):
    env.use(quantization=quantization)

    assert env.get().json().get("model_ftype") == expected


def test_build_info_without_git():
    build_info = optional_dependencies.server_build_info.__wrapped__
    with mock.patch.object(subprocess, "run", side_effect=FileNotFoundError("git")):
        result = build_info()

    assert result.startswith("tabbyAPI")
    assert "(" not in result


def test_build_info_has_the_commit():
    build_info = optional_dependencies.server_build_info.__wrapped__
    with (
        mock.patch.object(subprocess, "run", return_value=SimpleNamespace(stdout="abc1234\n")),
        mock.patch.object(pathlib.Path, "exists", return_value=True),
    ):
        assert build_info().endswith("(abc1234)")
