from shared.evaluation.cli import main

from .pipeline import load_config, run

if __name__ == "__main__":
    raise SystemExit(main(load_config, run))
