from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from e2e_evaluation.config import E2EConfig
from vt_legal_reasoning.cli import main
from vt_legal_reasoning.config import CONFIG_ENV, CONFIG_FILENAME, runner_environment

ROOT = Path(__file__).resolve().parents[1]


def test_configuration_layers_and_mode_specific_settings(tmp_path):
    path = tmp_path / "eval.toml"
    path.write_text(
        '[common]\nLIMIT = 10\nBATCH_SIZE = 8\n'
        'GENERATOR_EXTRA_BODY = { chat_template_kwargs = { enable_thinking = true, force_nonempty_content = true } }\n'
        '[issue]\nEXPECTED_COUNT = 42\n'
        '[e2e]\nE2E_STRATEGY = "irac"\nBATCH_SIZE = 6\nMAX_STEPS = 64\n'
        '[e2e.free]\nLIMIT = 5\n'
        '[e2e.irac]\nGENERATOR_CONTEXT_WINDOW = 500000\nSAVE_REASONING_CONTENT = false\nGENERATOR_EXTRA_BODY = {}\n'
        'CHUNK_SCORE_MAX_TOKENS = 512\nCOMPACTION_MAX_TOKENS = 1024\nSAVE_TRAJECTORIES = false\n'
        'TOKEN_COUNT_URL = "http://tokenizer:8000/tokenize"\n',
        encoding="utf-8",
    )
    issue = runner_environment("issue", path, {}, {})
    extra_body = {"chat_template_kwargs": {"enable_thinking": True, "force_nonempty_content": True}}
    assert json.loads(issue.pop("GENERATOR_EXTRA_BODY")) == extra_body
    assert issue == {"LIMIT": "10", "BATCH_SIZE": "8", "EXPECTED_COUNT": "42"}

    irac = E2EConfig.from_env(runner_environment("e2e", path, {}, {}))
    assert irac.strategy == "irac" and irac.context_window == 500000 and irac.max_steps == 64
    assert not irac.save_reasoning and irac.run.generator.parameters == {}
    assert (irac.chunk_score_max_tokens, irac.compaction_max_tokens, irac.save_trajectories) == (512, 1024, False)
    assert irac.token_count_url == "http://tokenizer:8000/tokenize"
    assert irac.run.judge.parameters["chat_template_kwargs"] == {"thinking": True, "reasoning_effort": 75}

    process = {"E2E_STRATEGY": "free", "BATCH_SIZE": "4", "GENERATOR_API_KEY": "fixture-key"}
    free = E2EConfig.from_env(runner_environment("e2e", path, process, {"LIMIT": "2"}))
    assert free.strategy == "free" and free.run.limit == 2 and free.run.batch_size == 4
    assert free.save_reasoning and free.context_window is None
    assert (free.chunk_score_max_tokens, free.compaction_max_tokens, free.save_trajectories) == (2048, 2048, True)
    assert free.run.generator.api_key == "fixture-key"
    assert free.run.generator.parameters == extra_body
    assert runner_environment("e2e", path, {}, {}, strategy="free")["LIMIT"] == "5"
    assert runner_environment("e2e", path, process, {}, strategy="irac")["E2E_STRATEGY"] == "irac"


def test_config_discovery_order(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    user = tmp_path / "user-config/vt-legal-reasoning/config.toml"
    user.parent.mkdir(parents=True)
    user.write_text("[common]\nLIMIT = 1\n", encoding="utf-8")
    env = {"XDG_CONFIG_HOME": str(user.parents[1])}
    assert runner_environment("issue", None, env, {})["LIMIT"] == "1"

    local = tmp_path / CONFIG_FILENAME
    local.write_text("[common]\nLIMIT = 2\n", encoding="utf-8")
    assert runner_environment("issue", None, env, {})["LIMIT"] == "2"

    env_file = tmp_path / "env.toml"
    env_file.write_text("[common]\nLIMIT = 3\n", encoding="utf-8")
    env[CONFIG_ENV] = str(env_file)
    assert runner_environment("issue", None, env, {})["LIMIT"] == "3"
    assert runner_environment("issue", local, env, {})["LIMIT"] == "2"
    with pytest.raises(FileNotFoundError, match="missing.toml"):
        runner_environment("issue", tmp_path / "missing.toml", env, {})


@pytest.mark.parametrize(("toml", "error"), [
    ('[e2e]\nCONTEXT_WIDNOW = 500000\n', "unknown setting"),
    ('[common]\nPYTHONPATH = "/wrong/path"\n', "unknown setting"),
    ('[irac]\nLIMIT = 2\n', "unknown section"),
    ('[e2e.irac]\nE2E_STRATEGY = "free"\n', "Set E2E_STRATEGY"),
    ('[common]\nGENERATOR_EXTRA_BODY = []\n', "must be a string"),
    ('[common]\nGENERATOR_EXTRA_BODY = { temperature = nan }\n', "JSON-compatible"),
    ('[common\nLIMIT = 2\n', "Expected"),
])
def test_config_errors_name_the_file(tmp_path, toml, error):
    path = tmp_path / "bad.toml"
    path.write_text(toml, encoding="utf-8")
    with pytest.raises(ValueError, match=rf"bad\.toml:.*{error}"):
        runner_environment("issue", path, {}, {})


@pytest.mark.parametrize("run_id", [None, "fresh"])
def test_irac_alias_and_cli_resume_flags(tmp_path, monkeypatch, run_id):
    path = tmp_path / "eval.toml"
    path.write_text('[e2e.irac]\nCONTEXT_WINDOW = 500000\nGENERATOR_MODEL = "org/DeepSeek-V4.1 Flash"\n', encoding="utf-8")
    monkeypatch.setenv("E2E_STRATEGY", "free")
    monkeypatch.setenv("RESUME", "1")
    monkeypatch.delenv("RUN_ID", raising=False)
    monkeypatch.delenv("GENERATOR_MODEL", raising=False)

    def handoff(executable, command, env):
        assert executable == sys.executable and command == [sys.executable, "-m", "e2e_evaluation"]
        assert env["E2E_STRATEGY"] == "irac" and env["CONTEXT_WINDOW"] == "500000"
        assert env["MODE"] == "validate-only" and env["RESUME"] == "0"
        assert env["TOKEN_COUNT_URL"] == "http://mock:8001/tokenize"
        if run_id is None:
            assert re.fullmatch(r"\d{8}T\d{6}\.\d{6}Z-org-DeepSeek-V4\.1-Flash", env["RUN_ID"])
        else:
            assert env["RUN_ID"] == run_id
        raise SystemExit(0)

    monkeypatch.setattr("vt_legal_reasoning.launch.os.execve", handoff)
    args = ["--task", "irac", "--config", str(path), "--mode", "validate-only", "--no-resume",
            "--token-count-url", "http://mock:8001/tokenize"]
    if run_id is not None:
        args += ["--run-id", run_id]
    with pytest.raises(SystemExit) as result:
        main(args)
    assert result.value.code == 0


@pytest.mark.parametrize("run_id", [None, "legacy"])
def test_cli_resumes_shell_issue_run_from_another_directory(tmp_path, run_id):
    runtime = tmp_path / "runtime"
    project = runtime / "MCQIssue"
    input_path = project / "input/mcq.jsonl"
    input_path.parent.mkdir(parents=True)
    row = {"id": "case", "category": "Civil", "muc_do": "de", "question": "Tình huống?",
           "options": {option: f"Phương án {option}" for option in "ABCDE"}, "answer": ["A"], "num_correct": 1}
    input_path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    cwd = tmp_path / "work"
    cwd.mkdir()
    env = {"BENCHMARK_ROOT": str(runtime), "MODE": "validate-only", "EXPECTED_COUNT": "1",
           "GENERATOR_MODEL": "Qwen/Qwen3-4B"}
    if run_id is not None:
        env["RUN_ID"] = run_id
    subprocess.run(["bash", str(ROOT / "scripts/evaluate.sh"), "issue"], cwd=cwd,
                   env={**env, "PYTHON_BIN": sys.executable}, capture_output=True, check=True, text=True)
    run_dir, = (project / "outputs").iterdir()
    if run_id is None:
        assert re.fullmatch(r"\d{8}T\d{6}\.\d{6}Z-Qwen-Qwen3-4B", run_dir.name)
    else:
        assert run_dir.name == run_id
    snapshot = (run_dir / "config.json").read_bytes()
    path = cwd / CONFIG_FILENAME
    path.write_text(f'[common]\nBENCHMARK_ROOT = {json.dumps(str(runtime))}\n[issue]\nEXPECTED_COUNT = 1\n',
                    encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "vt_legal_reasoning", "--task", "issue", "--mode", "validate-only",
         "--run-id", run_dir.name, "--resume"],
        cwd=cwd, env={"PYTHONPATH": f"{ROOT}:{ROOT / 'MCQIssue/src'}"}, capture_output=True, check=True, text=True,
    )
    assert "input_validated" in result.stdout
    assert (run_dir / "config.json").read_bytes() == snapshot
