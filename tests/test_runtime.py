from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from e2e_evaluation.config import E2EConfig
from legal_application.pipeline import load_config as application_config
from legal_conclusion_evaluation.pipeline import load_config as conclusion_config
from mcq_issue.config import Config as IssueConfig
from rule_recall.config import RecallConfig
from shared.evaluation.config import BENCHMARK_ROOT, Endpoint
from shared.evaluation.context import resolve_contexts

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = {
    "issue": ("MCQIssue", "evaluate_mcq.sh", "mcq_issue", "mcq.jsonl"),
    "application": ("LegalApplication", "run_application.sh", "legal_application", "rule_application_latest.jsonl"),
    "conclusion": ("LegalConclusion", "evaluate_conclusion.sh", "legal_conclusion_evaluation", "rule_conclusion_latest.jsonl"),
    "e2e": ("e2e", "evaluate_e2e.sh", "e2e_evaluation", "e2e_latest.jsonl"),
    "recall": ("RuleRecall", "evaluate_rule_recall.sh", "rule_recall", "rule_recall_latest.jsonl"),
}


@pytest.mark.parametrize("task", SCRIPTS)
def test_runtime_defaults_and_script_overrides_from_other_directory(task, tmp_path):
    project, script, module, filename = SCRIPTS[task]
    loaders = {"issue": IssueConfig.from_env, "application": application_config,
               "conclusion": conclusion_config, "e2e": lambda env: E2EConfig.from_env(env).run,
               "recall": RecallConfig.from_env}
    uses_harness = task in {"e2e", "recall"}
    has_judge = task not in {"issue", "recall"}
    tokens, concurrency = (131072, 100) if uses_harness else (65536, 30)
    direct = loaders[task]({})
    assert direct.input_path == BENCHMARK_ROOT / project / "input" / filename
    assert direct.generator.max_output_tokens == tokens and direct.batch_size == concurrency
    assert direct.generator.context_window is None
    if task == "issue":
        assert direct.concurrency == concurrency
    else:
        assert direct.generator.concurrency == concurrency
    if has_judge:
        assert direct.judge.concurrency == concurrency
        assert direct.judge.max_output_tokens == tokens
        assert direct.judge.context_window is None
        assert direct.judge_json_retries == 5
    expected_output = BENCHMARK_ROOT / project / "outputs"
    if task == "e2e":
        expected_output /= "free"
    assert direct.run_dir.parent == expected_output

    probe = tmp_path / "python probe"
    probe.write_text(
        '#!/bin/bash\n'
        '[[ "$1" == -m && "$2" == vt_legal_reasoning.launch ]] || exit 1\n'
        'printf "%s\\n" "$1" "$3" "$BENCHMARK_ROOT" "$PROJECT_ROOT" "$INPUT_JSONL" "$OUTPUT_DIR" '
        '"${CORPUS_DIR-unset}" "${JUDGE_MODEL-unset}" "${E2E_STRATEGY-unset}" "$LIMIT" '
        '"$GENERATOR_MAX_OUTPUT_TOKENS" "$GENERATOR_CONCURRENCY" "$BATCH_SIZE" '
        '"${JUDGE_MAX_OUTPUT_TOKENS-unset}" "${JUDGE_CONCURRENCY-unset}" "${WORKERS-unset}" '
        '"${EMBEDDING_BASE_URL-unset}" "${EMBEDDING_MODEL-unset}" '
        '"${JUDGE_THINKING_MODE-unset}" "${JUDGE_REASONING_EFFORT-unset}" '
        '"${MAX_STEPS-unset}" "$GENERATOR_CONTEXT_WINDOW" "${JUDGE_CONTEXT_WINDOW-unset}" '
        '"$GENERATOR_EXTRA_BODY" "${GENERATOR_THINKING_MODE-unset}" "${GENERATOR_REASONING_EFFORT-unset}" '
        '"${JUDGE_JSON_RETRIES-unset}"\n',
        encoding="utf-8",
    )
    probe.chmod(0o755)
    defaults = subprocess.check_output(
        ["bash", str(ROOT / project / "scripts" / script)], cwd=tmp_path, text=True, env={"PYTHON_BIN": str(probe)},
    ).splitlines()
    assert defaults[:6] == ["-m", module, str(BENCHMARK_ROOT), str(BENCHMARK_ROOT / project),
                            str(direct.input_path), str(expected_output)]
    assert (defaults[7] != "unset") is has_judge
    assert defaults[10:13] == [str(tokens), str(concurrency), str(concurrency)]
    assert defaults[13:15] == ([str(tokens), str(concurrency)] if has_judge else ["unset", "unset"])
    assert defaults[15] == ("100" if uses_harness else "unset")
    if uses_harness:
        assert defaults[6] == str(BENCHMARK_ROOT / project / "input/vietnamese-legal-corpus")
        assert defaults[16:21] == [
            "http://172.29.131.136:8000/v1", "Nemotron-3-Embed-8B-BF16", "unset", "unset", "64",
        ]
    assert defaults[21:] == ["auto", "auto" if has_judge else "unset", "", "unset", "unset", "5" if has_judge else "unset"]
    if task == "e2e":
        assert defaults[8] == "free"

    benchmark = tmp_path / "benchmark"
    input_path, output = tmp_path / "selected.jsonl", tmp_path / "custom outputs"
    extra_body = '{"chat_template_kwargs":{"enable_thinking":true,"force_nonempty_content":true}}'
    overrides = {"GENERATOR_MAX_OUTPUT_TOKENS": "1024", "GENERATOR_CONCURRENCY": "5", "BATCH_SIZE": "7",
                 "CONTEXT_WINDOW": "8192", "GENERATOR_EXTRA_BODY": extra_body}
    if has_judge:
        overrides.update(JUDGE_MAX_OUTPUT_TOKENS="2048", JUDGE_CONCURRENCY="4", JUDGE_CONTEXT_WINDOW="16384",
                         JUDGE_JSON_RETRIES="3")
    if uses_harness:
        overrides.update(WORKERS="3", EMBEDDING_BASE_URL="http://localhost:9000/v1", EMBEDDING_MODEL="",
                         MAX_STEPS="9")
    if task == "e2e":
        overrides.update(JUDGE_THINKING_MODE="off", JUDGE_REASONING_EFFORT="")
    dispatched = subprocess.check_output(
        ["bash", str(ROOT / "scripts/evaluate.sh"), task], cwd=tmp_path, text=True,
        env={"PYTHON_BIN": str(probe), "BENCHMARK_ROOT": str(benchmark), "INPUT_JSONL": str(input_path),
             "OUTPUT_DIR": str(output), "LIMIT": "10", "E2E_STRATEGY": "irac", "CORPUS_DIR": str(tmp_path / "external"),
             **overrides},
    ).splitlines()
    assert dispatched[2:6] == [str(benchmark), str(benchmark / project), str(input_path), str(output)]
    assert dispatched[9:13] == ["10", "1024", "5", "7"]
    assert dispatched[13:15] == (["2048", "4"] if has_judge else ["unset", "unset"])
    if uses_harness:
        assert dispatched[6] == str(tmp_path / "external")
        assert dispatched[15:18] == ["3", "http://localhost:9000/v1", ""]
        assert dispatched[20] == "9"
    assert dispatched[21:24] == ["8192", "16384" if has_judge else "unset", extra_body]
    assert dispatched[26] == ("3" if has_judge else "unset")
    if task == "e2e":
        assert dispatched[8] == "irac"
        assert dispatched[18:20] == ["off", ""]


def test_e2e_finds_checkout_sources_with_an_active_external_venv(tmp_path):
    active_env = tmp_path / "active venv"
    executable = active_env / "bin/python"
    executable.parent.mkdir(parents=True)
    executable.write_text(
        """#!/bin/bash
exec "$PROBE_PYTHON" -S -c '
from importlib.util import find_spec
from pathlib import Path
import os
import sys

assert sys.argv[1:] == ["-m", "vt_legal_reasoning.launch", "e2e_evaluation"]
root = Path(os.environ["CHECKOUT"])
for module in ("vt_legal_reasoning", "e2e_evaluation", "legal_conclusion_evaluation", "shared"):
    assert Path(find_spec(module).origin).is_relative_to(root)
print("checkout sources found")
' "$@"
""",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    result = subprocess.check_output(
        ["bash", str(ROOT / "e2e/scripts/evaluate_e2e.sh")], cwd=tmp_path, text=True,
        env={"VIRTUAL_ENV": str(active_env), "PROBE_PYTHON": sys.executable, "CHECKOUT": str(ROOT)},
    )
    assert result.strip() == "checkout sources found"


@pytest.mark.parametrize(("value", "match"), [
    ('{"messages":[]}', "cannot override"),
    ('{"base_url":"https://example.test/v1"}', "cannot override"),
    ('{"tools":[]}', "cannot override"),
    ('{"truncate_prompt_tokens":10}', "cannot override"),
    ('{"response_format":{"type":"json_object"}}', "cannot override"),
    ('{"chat_template_kwargs":[]}', "must be an object"),
    ('{"extra_body":{"max_tokens":1}}', "cannot override"),
    ('{"x":{"api_key":"key"}}', "credentials"),
    ('{"x":NaN}', "valid JSON"),
    ('{"x":1,"x":2}', "valid JSON"),
    ("[]", "JSON object"),
])
def test_generator_extra_body_rejects_invalid_or_reserved_fields(value, match):
    with pytest.raises(ValueError, match=match):
        E2EConfig.from_env({"GENERATOR_EXTRA_BODY": value})


def test_independent_thinking_and_shapes():
    options = {
        "GENERATOR_MODEL": "DeepSeek-V4",
        "GENERATOR_REASONING_EFFORT": "49",
        "GENERATOR_EXTRA_BODY": '{"extra_body":{"chat_template_kwargs":{"enable_thinking":true,'
                                '"force_nonempty_content":true,"reasoning_effort":"custom"},"temperature":0}}',
        "JUDGE_MODEL": "Qwen3",
        "JUDGE_THINKING_MODE": "qwen3_off",
        "JUDGE_EXTRA_BODY": '{"response_format":{"type":"json_object"},"seed":20}',
    }
    parsed = E2EConfig.from_env(options)
    assert parsed.run.generator.parameters == {
        "chat_template_kwargs": {"enable_thinking": True, "force_nonempty_content": True, "reasoning_effort": "custom"},
        "temperature": 0,
    }
    assert parsed.run.judge.parameters == {"chat_template_kwargs": {"enable_thinking": False}, "seed": 20}
    assert parsed.run.judge.response_format == "json_object"
    assert "api_key" not in json.dumps(parsed.run.generator.request_settings())
    with pytest.raises(ValueError, match="conflicts"):
        E2EConfig.from_env({**options, "JUDGE_RESPONSE_FORMAT": "json_schema"})
    assert E2EConfig.from_env({**options, "GENERATOR_EXTRA_BODY": ""}).run.generator.parameters == {}
    with pytest.raises(ValueError, match="credentials"):
        Endpoint.from_env({"GENERATOR_API_KEY": "test-secret-key",
                           "GENERATOR_EXTRA_BODY": '{"metadata":"test-secret-key"}'}, "GENERATOR", "e2e")


def test_embedding_alias_requires_same_index_model():
    source = "nvidia/Nemotron-3-Embed-8B-BF16"
    default = E2EConfig.from_env({})
    assert default.embedding_url == "http://172.29.131.136:8000/v1"
    assert default.served_embedding_model(source) == "Nemotron-3-Embed-8B-BF16"
    with pytest.raises(ValueError, match="does not match"):
        default.served_embedding_model("another-checkpoint")
    assert E2EConfig.from_env({"EMBEDDING_MODEL": ""}).served_embedding_model(source) == source
    with pytest.raises(ValueError, match="differs"):
        E2EConfig.from_env({"EMBEDDING_MODEL": "different"}).served_embedding_model(source)
    with pytest.raises(ValueError, match="does not match"):
        E2EConfig.from_env({"EMBEDDING_MODEL": "alias", "EMBEDDING_INDEX_MODEL": "another"}).served_embedding_model(source)
    assert E2EConfig.from_env({"EMBEDDING_MODEL": "alias", "EMBEDDING_INDEX_MODEL": source}).served_embedding_model(source) == "alias"


@pytest.mark.parametrize(("env", "expected"), [
    ({}, {"chat_template_kwargs": {"thinking": True, "reasoning_effort": 75}}),
    ({"JUDGE_THINKING_MODE": "default"}, {}),
    ({"JUDGE_THINKING_MODE": "off"}, {"chat_template_kwargs": {"thinking": False}}),
    ({"JUDGE_REASONING_EFFORT": "37"}, {"chat_template_kwargs": {"thinking": True, "reasoning_effort": 37}}),
    ({"JUDGE_MODEL": "Qwen3"}, {}),
    ({"JUDGE_EXTRA_BODY": '{"temperature":0}'},
     {"temperature": 0, "chat_template_kwargs": {"thinking": True, "reasoning_effort": 75}}),
])
def test_e2e_judge_thinking_default_and_overrides(env, expected):
    assert E2EConfig.from_env(env).run.judge.parameters == expected


@pytest.mark.parametrize(("key", "value"), [
    ("E2E_STRATEGY", "wrong"), ("WORKERS", "0"), ("SEARCH_THREADS", "9"),
    ("CONTEXT_WINDOW", "1"), ("GENERATOR_CONTEXT_WINDOW", "guess"), ("JUDGE_CONTEXT_WINDOW", "-1"),
    ("VERBOSITY", "2"), ("GENERATOR_REASONING_FIELD", "guess"),
])
def test_e2e_execution_config(key, value):
    with pytest.raises(ValueError, match=key):
        E2EConfig.from_env({key: value})


@pytest.mark.parametrize("config_type", [E2EConfig, RecallConfig])
def test_agent_worker_count_can_exceed_default(config_type):
    assert config_type.from_env({"WORKERS": "128"}).workers == 128


@pytest.mark.parametrize("config_type", [E2EConfig, RecallConfig])
def test_agent_context_defaults_to_auto_with_manual_override(config_type):
    default = config_type.from_env({})
    assert default.workers == 100 and default.max_steps == 64
    assert default.context_window is None
    assert getattr(default, "run", default).generator.max_output_tokens == 131072

    override = config_type.from_env({"CONTEXT_WINDOW": "65536"})
    assert override.context_window == 65536
    assert config_type.from_env({"CONTEXT_WINDOW": "65536", "GENERATOR_CONTEXT_WINDOW": "auto"}).context_window is None


def test_model_context_uses_manual_setting_and_ignores_another_models_metadata():
    config = conclusion_config({"GENERATOR_MODEL": "missing", "JUDGE_CONTEXT_WINDOW": "8192"})

    def generator(request):
        assert request.method == "GET" and request.url.path == "/v1/models"
        return httpx.Response(200, json={"data": [{"id": "another-model", "max_model_len": 4096}]})

    resolved = asyncio.run(resolve_contexts(
        config, generator_transport=httpx.MockTransport(generator),
        judge_transport=httpx.MockTransport(lambda _: pytest.fail("Manual context must skip discovery")),
    ))
    assert resolved.generator.context_window is None
    assert resolved.judge.context_window == 8192
