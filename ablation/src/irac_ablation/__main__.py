from shared.evaluation.cli import main

from .config import load_config
from .pipeline import run


if __name__ == "__main__":
    raise SystemExit(main(load_config, run))
