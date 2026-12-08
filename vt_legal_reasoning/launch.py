"""Set launcher defaults and hand off to the selected evaluation module."""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import NoReturn

from shared.evaluation.config import GENERATOR_MODEL


def launch(module: str, env: Mapping[str, str]) -> NoReturn:
    env = dict(env)
    if not env.get("RUN_ID") and env.get("RESUME", "0") == "0":
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        model = env.get("GENERATOR_MODEL") or GENERATOR_MODEL
        name = re.sub(r"[^a-zA-Z0-9_.-]+", "-", model).strip("._-")
        # Fit the generated directory name into Linux's usual 255-byte component limit.
        name = name[:255 - len(stamp) - 1].rstrip("._-") or "generator"
        env["RUN_ID"] = f"{stamp}-{name}"
    os.execve(sys.executable, [sys.executable, "-m", module], env)


if __name__ == "__main__":
    launch(sys.argv[1], os.environ)
