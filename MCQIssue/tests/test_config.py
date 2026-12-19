import pytest

from mcq_issue.config import Config


def test_defaults():
    config = Config.from_env({})
    assert config.limit is None and config.expected_count == 524
    assert config.batch_size == config.concurrency == 30
    assert config.requests_per_minute == 0
    assert config.generator.max_output_tokens == 65536
    assert config.generator.parameters == {} and not config.save_reasoning
    assert config.generator.model == "Qwen/Qwen3-4B"
    assert "api_key" not in config.generator.request_settings()


@pytest.mark.parametrize(("mode", "effort", "expected"), [
    ("", "", {}), ("default", "", {}), ("off", "", {"thinking": False}),
    ("deepseek_vllm_on", "", {"thinking": True}), ("on", "", {"thinking": True}),
    ("low", "", {"thinking": True, "reasoning_effort": 25}),
    ("high", "", {"thinking": True, "reasoning_effort": 50}),
    ("xhigh", "", {"thinking": True, "reasoning_effort": 75}),
    ("deepseek_vllm_max", "", {"thinking": True, "reasoning_effort": 100}),
    ("1", "", {"thinking": True, "reasoning_effort": 1}),
    ("", "100", {"thinking": True, "reasoning_effort": 100}),
    ("low", "37", {"thinking": True, "reasoning_effort": 37}),
])
def test_deepseek_modes(mode, effort, expected):
    config = Config.from_env({"GENERATOR_MODEL": "org/DeepSeek-V4.1-Flash", "GENERATOR_THINKING_MODE": mode,
                              "GENERATOR_REASONING_EFFORT": effort})
    assert config.generator.parameters == ({"chat_template_kwargs": expected} if expected else {})


@pytest.mark.parametrize(("mode", "enabled"), [("qwen3_on", True), ("qwen3_off", False)])
def test_qwen_thinking(mode, enabled):
    config = Config.from_env({"GENERATOR_THINKING_MODE": mode})
    assert config.generator.parameters == {"chat_template_kwargs": {"enable_thinking": enabled}}
    assert Config.from_env({"GENERATOR_MODEL": "generic"}).generator.parameters == {}


@pytest.mark.parametrize("env", [
    {"GENERATOR_MODEL": "generic", "GENERATOR_THINKING_MODE": "off"},
    {"GENERATOR_MODEL": "DeepSeek-V4", "GENERATOR_THINKING_MODE": "off", "GENERATOR_REASONING_EFFORT": "50"},
    {"GENERATOR_MODEL": "DeepSeek-V4", "GENERATOR_REASONING_EFFORT": "101"},
    {"GENERATOR_REASONING_EFFORT": "50"}, {"GENERATOR_BASE_URL": "https://user:secret@example.test/v1"},
    {"GENERATOR_CONCURRENCY": "0"}, {"GENERATOR_REQUESTS_PER_MINUTE": "-1"},
    {"GENERATOR_REQUESTS_PER_MINUTE": "2.5"}, {"BATCH_SIZE": "0"}, {"LIMIT": "0"}, {"EXPECTED_COUNT": "all"},
    {"RESUME": "1"}, {"RUN_ID": "../unsafe"}, {"API_TIMEOUT_SECONDS": "nan"}, {"MODE": "score-only"},
])
def test_invalid_config(env):
    with pytest.raises(ValueError):
        Config.from_env(env)
