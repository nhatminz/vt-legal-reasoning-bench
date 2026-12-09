from pathlib import Path

from shared.evaluation.config import JudgeRunConfig
from shared.evaluation.judging import JudgeProtocol
from shared.evaluation.storage import implementation_hash, sha256
from shared.evaluation.text_pipeline import run_text

from .data import canonical_category, read_dataset
from .prompts import prompt_text, rubric_generator_messages, rubric_judge_messages
from .scoring import IMRS_METRIC, JUDGE_VALIDATION_PROTOCOL, RUBRIC_JUDGE_SCHEMA, parse_evaluation, repair_parser


def load_config(env=None) -> JudgeRunConfig:
    return JudgeRunConfig.from_env("LegalApplication", "rule_application_latest.jsonl", env)


async def run(config: JudgeRunConfig, *, generator_transport=None, judge_transport=None) -> dict:
    samples, digest, manifest = read_dataset(config.input_path)
    return await run_text(
        config, samples, digest, generator_messages=rubric_generator_messages,
        judge=JudgeProtocol(RUBRIC_JUDGE_SCHEMA, "judge", rubric_judge_messages, parse_evaluation, repair_parser),
        prompts={"generator": sha256(prompt_text("generator_system").encode("utf-8")),
                 "judge": sha256(prompt_text("judge_system").encode("utf-8"))},
        implementation=implementation_hash(Path(__file__).parent),
        metric=IMRS_METRIC, score_field="application_score", main_score="application_score",
        category_of=lambda sample: canonical_category(sample.identity["category"]),
        additional_identity={"rubric_manifest_sha256": manifest, "judge_validation_protocol": JUDGE_VALIDATION_PROTOCOL},
        generator_transport=generator_transport, judge_transport=judge_transport,
    )
