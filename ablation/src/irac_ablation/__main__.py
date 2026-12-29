from e2e_evaluation.pipeline import run
from shared.evaluation.cli import main

from .config import load_config


if __name__ == "__main__":
    raise SystemExit(main(load_config, run))
