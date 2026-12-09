from __future__ import annotations

from dataclasses import dataclass


class JudgeValidationError(ValueError):
    def __init__(self, kind: str, message: str, errors: list[dict]):
        super().__init__(message)
        self.kind = kind
        self.errors = errors
        self.recovery: dict | None = None


@dataclass(frozen=True)
class JudgeRepair:
    previous_judge_response: str | None
    error_type: str
    validation_errors: list[dict]
