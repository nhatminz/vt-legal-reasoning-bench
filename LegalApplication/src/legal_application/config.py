from __future__ import annotations

import os
from dataclasses import dataclass, replace

from shared.evaluation.config import Endpoint, JudgeRunConfig, integer


@dataclass(frozen=True, kw_only=True)
class ApplicationConfig(JudgeRunConfig):
    targeted_retries: int = 2
    criterion_attempts: int = 1
    secondary_attempts: int = 1
    secondary_judge: Endpoint | None = None

    def recovery_identity(self) -> dict:
        return {
            "targeted_retries": self.targeted_retries,
            "criterion_attempts": self.criterion_attempts,
            "secondary_attempts": self.secondary_attempts,
            "secondary_judge": (
                {**self.secondary_judge.request_settings(), "concurrency": self.secondary_judge.concurrency}
                if self.secondary_judge else None
            ),
        }


def load_config(env=None) -> ApplicationConfig:
    env = os.environ if env is None else env
    config = ApplicationConfig.from_env("LegalApplication", "rule_application_latest.jsonl", env)
    secondary_options = {key.removeprefix("SECONDARY_"): value for key, value in env.items()
                         if key.startswith("SECONDARY_JUDGE_")}
    url, model = (secondary_options.get(key, "").strip() for key in ("JUDGE_BASE_URL", "JUDGE_MODEL"))
    if bool(url) != bool(model):
        raise ValueError("Set both SECONDARY_JUDGE_BASE_URL and SECONDARY_JUDGE_MODEL to enable the secondary Judge")
    secondary = Endpoint.from_env(secondary_options, "JUDGE", config.task) if url and config.judge else None
    return replace(config, secondary_judge=secondary,
                   targeted_retries=integer(env, "JUDGE_TARGETED_RETRIES", min(2, config.judge_json_retries), minimum=0),
                   criterion_attempts=integer(env, "JUDGE_CRITERION_ATTEMPTS", 1, minimum=0),
                   secondary_attempts=integer(env, "SECONDARY_JUDGE_ATTEMPTS", 1, minimum=1))
