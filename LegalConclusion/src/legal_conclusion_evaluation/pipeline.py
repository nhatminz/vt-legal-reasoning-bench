from pathlib import Path

from shared.evaluation.config import JudgeRunConfig
from shared.evaluation.storage import implementation_hash, sha256
from shared.evaluation.text_pipeline import run_text

from .data import read_dataset
from .prompts import generator_messages, judge_protocol, judge_system, prompt_text
from .scoring import CMDRS_METRIC, JUDGE_VALIDATION_PROTOCOL


def load_config(env=None) -> JudgeRunConfig:
    return JudgeRunConfig.from_env("LegalConclusion", "rule_conclusion_latest.jsonl", env)


async def run(config: JudgeRunConfig, *, generator_transport=None, judge_transport=None) -> dict:
    samples, digest = read_dataset(config.input_path)
    return await run_text(
        config, samples, digest, generator_messages=generator_messages, judge=judge_protocol(),
        prompts={"generator": sha256(prompt_text("model").encode("utf-8")),
                 "judge": sha256(judge_system().encode("utf-8"))},
        implementation=implementation_hash(Path(__file__).parent),
        metric=CMDRS_METRIC, score_field="sample_score", main_score="conclusion_score",
        additional_identity={"judge_validation_protocol": JUDGE_VALIDATION_PROTOCOL},
        generator_transport=generator_transport, judge_transport=judge_transport,
    )
