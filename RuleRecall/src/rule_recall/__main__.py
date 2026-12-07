from shared.evaluation.cli import main

from .config import RecallConfig
from .pipeline import run

if __name__ == "__main__":
    raise SystemExit(main(RecallConfig.from_env, run))
