from dataclasses import dataclass
from typing import Callable

from .api import EvaluationClient, RequestFailure
from .workflow import pipelined_samples


@dataclass(frozen=True)
class JudgeProtocol:
    schema: dict
    schema_name: str
    messages: Callable
    parse: Callable
    repair_parser: Callable | None = None
    replay: Callable | None = None


async def evaluate_sample(sample, journal, client: EvaluationClient, protocol: JudgeProtocol) -> None:
    answer = journal.generations[sample.doc_name]["raw_response"]
    parse = protocol.repair_parser(sample, answer) if protocol.repair_parser else (
        lambda content: protocol.parse(sample, answer, content)
    )
    try:
        raw, parsed, calls = await client.request(
            sample.doc_name, lambda repair: protocol.messages(sample, answer, repair),
            schema=protocol.schema, schema_name=protocol.schema_name,
            parse=parse, detailed_repair=protocol.repair_parser is not None,
        )
    except RequestFailure as exc:
        journal.save_failure(sample, "evaluation", exc)
    else:
        journal.save_evaluation(sample, parsed, raw, calls)


async def stream_evaluation(journal, generate, evaluate, summarize, *, generator_concurrency: int) -> None:
    config = journal.config
    saved, pending = [], []
    for name, sample in journal.samples.items():
        if name in journal.evaluations:
            continue
        if name in journal.generations:
            saved.append(sample)
        elif generator_concurrency:
            pending.append(sample)

    async def generate_one(sample):
        await generate(sample)
        return sample.doc_name in journal.generations

    completed = 0

    async def evaluate_one(sample):
        nonlocal completed
        await evaluate(sample)
        completed += 1
        if completed % config.batch_size == 0:
            summarize("running")

    await pipelined_samples(pending, saved, generator_concurrency=generator_concurrency,
                            judge_concurrency=config.judge.concurrency, queue_size=config.batch_size,
                            generate=generate_one, judge=evaluate_one)
