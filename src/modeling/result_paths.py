import argparse
from pathlib import Path


def ca_prediction_mode(disable_test_time_ensemble):
    return "raw" if disable_test_time_ensemble else "ensemble"


def add_ca_prediction_mode_argument(parser):
    def parse_boolean(value):
        if value.lower() == "true":
            return True
        if value.lower() == "false":
            return False
        raise argparse.ArgumentTypeError("expected True or False")

    parser.add_argument(
        "--disable-test-time-ensemble",
        nargs="?",
        const=True,
        default=None,
        type=parse_boolean,
        metavar="True|False",
        help=(
            "Select CA raw results (True) or ensemble results (False). "
            "With no value, selects True. Omit for legacy results or the "
            "ensemble mode of newly saved runs."
        ),
    )


def resolve_ca_results_dir(run_dir, disable_test_time_ensemble):
    run_dir = Path(run_dir)
    if disable_test_time_ensemble is None:
        if not any((run_dir / mode).is_dir() for mode in ("raw", "ensemble")):
            return run_dir
        disable_test_time_ensemble = False
    return run_dir / ca_prediction_mode(disable_test_time_ensemble)
