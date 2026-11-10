import sys
from pathlib import Path

PROJECT_SRC = Path(__file__).resolve().parents[2]
if str(PROJECT_SRC) not in sys.path:
    sys.path.insert(0, str(PROJECT_SRC))

from modeling.runners.training_runner import run_training_runner


if __name__ == "__main__":
    run_training_runner(model_choices=("vanilla", "spicy", "vanilla_small"))