import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from modeling.plotting.plotting import LOSS_MAX_EPOCHS, ModelPlotter, maximum_visible_loss
from modeling.plotting.performance_heatmap import model_display_name


def main():
    parser = argparse.ArgumentParser(
        description="Plot training and validation loss from saved run histories."
    )
    parser.add_argument("--results_dir", type=Path, required=True)
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Output folder; defaults to results_dir/plots/<domain>/training_loss_plots.",
    )
    parser.add_argument("--domain", choices=["plants", "insects"], required=True)
    parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help=(
            "Run directories relative to results_dir, e.g. "
            "vanilla_single/100_epochs or consistency_aware/my_run/raw."
        ),
    )
    args = parser.parse_args()
    output_dir = (
        args.output_dir
        or args.results_dir / "plots" / args.domain / "training_loss_plots"
    )

    runs = [Path(run) for run in args.runs]
    filenames = set()
    for run in runs:
        if run.is_absolute() or ".." in run.parts or len(run.parts) < 2:
            parser.error(f"Run must be a relative model/run directory: {run}")
        filename = f"{run.parts[0]}_{run.parts[1]}_loss_curve.png"
        if filename in filenames:
            parser.error(f"Multiple runs would write the same plot: {filename}")
        filenames.add(filename)
        history_path = args.results_dir / run / "loss_history.csv"
        if not history_path.is_file():
            raise FileNotFoundError(f"Missing loss history: {history_path}")

    histories = {}
    for run in runs:
        history_path = args.results_dir / run / "loss_history.csv"
        history = pd.read_csv(history_path)
        if history.empty:
            raise ValueError(f"Empty loss history: {history_path}")
        histories[run] = history

    max_loss = maximum_visible_loss(histories.values(), args.domain)
    print(f"Shared maximum loss (epochs 0–{LOSS_MAX_EPOCHS[args.domain]}): {max_loss:g}")

    plotter = ModelPlotter(output_dir, domain=args.domain)
    for run in runs:
        results_dir = args.results_dir / run
        history = histories[run]

        selected_epoch = None
        validation_path = results_dir / "val_history.csv"
        if validation_path.is_file():
            validation = pd.read_csv(validation_path)
            if not validation.empty and "epoch" in validation.columns:
                selected_epoch = validation.iloc[-1]["epoch"]

        plot_path = plotter.plot_loss_history(
            history,
            filename=f"{run.parts[0]}_{run.parts[1]}_loss_curve.png",
            early_stop_epoch=selected_epoch,
            model_name=model_display_name(run, include_ca_criterion=False),
            max_loss=max_loss,
        )
        print(f"Saved {plot_path}")


if __name__ == "__main__":
    main()
