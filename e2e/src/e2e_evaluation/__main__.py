from shared.evaluation.cli import main

from .config import E2EConfig
from .pipeline import run

if __name__ == "__main__":
    raise SystemExit(main(E2EConfig.from_env, run))
