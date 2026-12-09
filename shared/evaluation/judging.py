from dataclasses import dataclass
from typing import Callable

from .api import EvaluationClient, RequestFailure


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
