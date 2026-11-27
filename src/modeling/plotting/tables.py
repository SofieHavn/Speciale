import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from modeling.result_paths import add_ca_prediction_mode_argument, resolve_ca_results_dir


CLASS_LEVELS = ("order", "family", "genus", "species")
TEST_DATASET_LABELS = {
	"bjerge_pad": "Bjerge (pad)",
	"bjerge_resize": "Bjerge (resize)",
	"cnw_pad": "CNW (pad)",
	"cnw_discard": "CNW (discard)",
	"cnw_resize": "CNW (resize)",
	"gbif": "GBIF test",
	"ip102_pad": "IP102 (pad)",
	"ip102_discard": "IP102 (discard)",
	"ip102_resize": "IP102 (resize)",
}
VALIDATION_SUBSET_LABELS = {
	"bjerge_species": "Validation subset: Bjerge species",
}
METRIC_COLUMNS = (
	"loss",
	"order_acc",
	"family_acc",
	"genus_acc",
	"species_acc",
	"fpa",
	"tice",
	"wap",
)
GBIF_MODEL_LABELS = (
	("vanilla_single", "Vanilla single"),
	("vanilla_single_small", "Vanilla single*"),
	("simple_hierarchical", "Simple hierarchical"),
	("consistency_aware", "Consistency-aware"),
)

# TODO: unsure about current names
TEST_HISTORY_KEYS = {
	"gbif_test": "gbif",
	"bjerge_test": "bjerge_pad",
	"ip102_pad_test": "ip102_pad",
	"ip102_discard_test": "ip102_discard",
	"ip102_resize_test": "ip102_resize",
	"cnw_pad_test": "cnw_pad",
	"cnw_discard_test": "cnw_discard",
	"cnw_resize_test": "cnw_resize",
}


def _write_latex_table(dataframe, output_path, caption, label, float_format):
	def escape_latex(value):
		text = str(value)
		replacements = {
			"\\": r"\textbackslash{}",
			"&": r"\&",
			"%": r"\%",
			"$": r"\$",
			"#": r"\#",
			"_": r"\_",
			"{": r"\{",
			"}": r"\}",
			"~": r"\textasciitilde{}",
			"^": r"\textasciicircum{}",
		}
		return "".join(replacements.get(character, character) for character in text)

	def format_cell(value, column):
		if pd.isna(value):
			return "--"
		if isinstance(value, (int, float)) and not isinstance(value, bool):
			if column in {"Support", "Epoch"}:
				return str(int(value))
			return float_format(value)
		return escape_latex(value)

	column_alignments = []
	flexible_column_used = False
	for column in dataframe.columns:
		if pd.api.types.is_numeric_dtype(dataframe[column]):
			column_alignments.append("r")
		elif not flexible_column_used:
			column_alignments.append("X")
			flexible_column_used = True
		else:
			column_alignments.append("l")
	column_spec = " ".join(column_alignments)
	headers = " & ".join(
		f"\\textbf{{{escape_latex(column)}}}" for column in dataframe.columns
	)
	rows = [
		" & ".join(
			format_cell(value, column)
			for column, value in zip(dataframe.columns, row)
		) + r" \\"
		for row in dataframe.itertuples(index=False, name=None)
	]
	body = "\n".join(rows)
	latex = (
		"\\begin{table}[htbp]\n"
		"\\centering\n"
		f"\\caption{{{escape_latex(caption)}}}\n"
		f"\\label{{{label}}}\n"
		f"\\begin{{tabularx}}{{\\linewidth}}{{@{{}} {column_spec} @{{}}}}\n"
		"\\toprule\n"
		f"{headers} \\\\\n"
		"\\midrule\n"
		f"{body}\n"
		"\\bottomrule\n"
		"\\end{tabularx}\n"
		"\\end{table}\n"
	)
	output_path.write_text(latex, encoding="utf-8")


def create_hardest_class_tables(
	results_dir, output_dir, top_n=20, dataset_key="val", save_name=None
):
	created = []
	for level in CLASS_LEVELS:
		csv_path = results_dir / f"{dataset_key}_{level}_hard_classes.csv"
		if not csv_path.is_file():
			continue

		dataframe = pd.read_csv(csv_path)
		required = {"class_name", "precision", "recall", "f1"}
		missing = required - set(dataframe.columns)
		if missing:
			raise ValueError(
				f"{csv_path} is missing required columns: {sorted(missing)}"
			)

		dataframe = dataframe.sort_values("f1", ascending=True).head(top_n)
		columns = ["class_name", "precision", "recall", "f1"]
		accuracy_columns = [
			f"{accuracy_level}_accuracy"
			for accuracy_level in CLASS_LEVELS
			if f"{accuracy_level}_accuracy" in dataframe.columns
		]
		columns.extend(accuracy_columns)
		if "fpa" in dataframe.columns:
			columns.append("fpa")
		if "tice" in dataframe.columns:
			columns.append("tice")
		if "support" in dataframe.columns:
			columns.append("support")

		column_labels = {
			"class_name": "Class",
			"precision": "Precision",
			"recall": "Recall",
			"f1": "F1 score",
			"fpa": "FPA",
			"tice": "TICE",
			"support": "Support",
		}
		column_labels.update({
			f"{accuracy_level}_accuracy": f"{accuracy_level.title()} Acc."
			for accuracy_level in CLASS_LEVELS
		})
		table = dataframe[columns].rename(
			columns=column_labels
		)
		caption = (
			f"{top_n} hardest {level} classes by F1 score"
			if len(dataframe) == top_n
			else f"Hardest {level} classes by F1 score"
		)
		prefix = f"{save_name}_" if save_name else ""
		output_path = output_dir / f"{prefix}{dataset_key}_{level}_hardest_classes.tex"
		_write_latex_table(
			table,
			output_path,
			caption=caption,
			label=f"tab:{level}-hardest-classes",
			float_format="%.3f".__mod__,
		)
		created.append(output_path)

	return created


def create_evaluation_table(results_dir, output_dir, save_name=None):
	rows = []
	history_files = [("Validation", results_dir / "val_history.csv")]
	for csv_path in sorted(results_dir.glob("val_subset_history_*.csv")):
		subset_key = csv_path.stem.removeprefix("val_subset_history_")
		dataset_label = VALIDATION_SUBSET_LABELS.get(
			subset_key,
			f"Validation subset: {subset_key.replace('_', ' ').title()}",
		)
		history_files.append((dataset_label, csv_path))

	for csv_path in sorted(results_dir.glob("test_history_*.csv")):
		dataset_key = csv_path.stem.removeprefix("test_history_")
		dataset_label = TEST_DATASET_LABELS.get(
			dataset_key,
			f"{dataset_key.replace('_', ' ').title()} test",
		)
		history_files.append((dataset_label, csv_path))

	for dataset_name, csv_path in history_files:
		if not csv_path.is_file():
			continue

		dataframe = pd.read_csv(csv_path)
		if dataframe.empty:
			continue
		latest = dataframe.iloc[-1]
		row = {"Dataset": dataset_name}
		for metric in METRIC_COLUMNS:
			if metric in dataframe.columns:
				row[metric] = latest[metric]
		rows.append(row)

	if not rows:
		return None

	table = pd.DataFrame(rows).rename(
		columns={
			"loss": "Loss",
			"order_acc": "Order Acc.",
			"family_acc": "Family Acc.",
			"genus_acc": "Genus Acc.",
			"species_acc": "Species Acc.",
			"fpa": "FPA",
			"tice": "TICE",
			"wap": "wAP",
		}
	)
	prefix = f"{save_name}_" if save_name else ""
	output_path = output_dir / f"{prefix}evaluation_results.tex"
	_write_latex_table(
		table,
		output_path,
		caption="Evaluation metrics by dataset",
		label="tab:evaluation-results",
		float_format="%.3f".__mod__,
	)
	return output_path


def create_comparison_table(run_directories, output_dir, domain):
	rows = []
	epochs = set()
	for model_name, _, results_dir in run_directories:
		history_files = [("Validation", results_dir / "val_history.csv")]
		for csv_path in sorted(results_dir.glob("test_subset_history_*.csv")):
			subset_key = csv_path.stem.removeprefix("test_subset_history_")
			dataset_label = VALIDATION_SUBSET_LABELS.get(
				subset_key,
				f"Validation subset: {subset_key.replace('_', ' ').title()}",
			)
			history_files.append((dataset_label, csv_path))

		for csv_path in sorted(results_dir.glob("test_history_*.csv")):
			dataset_key = csv_path.stem.removeprefix("test_history_")
			dataset_label = TEST_DATASET_LABELS.get(
				dataset_key,
				f"{dataset_key.replace('_', ' ').title()} test",
			)
			history_files.append((dataset_label, csv_path))

		for dataset_name, csv_path in history_files:
			if not csv_path.is_file():
				continue
			dataframe = pd.read_csv(csv_path)
			if dataframe.empty:
				continue
			latest = dataframe.iloc[-1]
			row = {
				"Model": model_name,
				"Dataset": dataset_name,
			}
			if "epoch" in dataframe.columns:
				epoch = latest["epoch"]
				if pd.notna(epoch):
					epoch_number = float(epoch)
					epoch = (
						int(epoch_number)
						if epoch_number.is_integer()
						else epoch_number
					)
					epochs.add(epoch)
			for metric in METRIC_COLUMNS:
				if metric in dataframe.columns:
					row[metric] = latest[metric]
			rows.append(row)

	if not rows:
		return None

	table = pd.DataFrame(rows).rename(
		columns={
			"loss": "Loss",
			"order_acc": "Order Acc.",
			"family_acc": "Family Acc.",
			"genus_acc": "Genus Acc.",
			"species_acc": "Species Acc.",
			"fpa": "FPA",
			"tice": "TICE",
			"wap": "wAP",
		}
	)
	output_dir = Path(output_dir)
	output_dir.mkdir(parents=True, exist_ok=True)
	output_path = output_dir / "evaluation_comparison.tex"
	epoch_labels = ", ".join(str(epoch) for epoch in sorted(epochs))
	epoch_caption = (
		f"epoch {epoch_labels}"
		if len(epochs) == 1
		else f"epochs {epoch_labels}"
		if epochs
		else "epoch unavailable"
	)
	_write_latex_table(
		table,
		output_path,
		caption=(
			f"{domain.title()} domain, {epoch_caption}: "
			"model evaluation metrics by dataset"
		),
		label=f"tab:{domain}-evaluation-comparison",
		float_format="%.3f".__mod__,
	)
	return output_path


def _dataset_history(dataset):
	is_validation = dataset == "val"
	if is_validation:
		history_filename = "val_history.csv"
		dataset_set_label = "validation"
	else:
		history_key = TEST_HISTORY_KEYS.get(
			dataset,
			dataset.removesuffix("_test"),
		)
		dataset_label = TEST_DATASET_LABELS.get(
			history_key,
			f"{history_key.replace('_', ' ').title()} test",
		)
		dataset_set_label = (
			dataset_label
			if dataset_label.lower().endswith("test")
			else f"{dataset_label} test"
		)
		history_filename = f"test_history_{history_key}.csv"
	return history_filename, dataset_set_label


def create_gbif_model_comparison_table(
	run_directories,
	output_dir,
	domain,
	dataset="gbif_test",
	ca_prediction_mode=None,
	save_name=None,
):
	model_runs = {}
	for model_name, run_id, results_dir in run_directories:
		if model_name not in dict(GBIF_MODEL_LABELS):
			continue
		if model_name in model_runs:
			raise ValueError(
				f"Multiple runs selected for {model_name}; select one run per model."
			)
		model_runs[model_name] = (run_id, Path(results_dir))

	if not model_runs:
		return None

	rows = []
	is_validation = dataset == "val"
	history_filename, dataset_set_label = _dataset_history(dataset)

	for model_name, display_name in GBIF_MODEL_LABELS:
		if model_name not in model_runs:
			continue
		run_id, results_dir = model_runs[model_name]
		csv_path = results_dir / history_filename
		if not csv_path.is_file():
			metrics_kind = "validation" if is_validation else "test"
			raise FileNotFoundError(
				f"{metrics_kind.title()} metrics missing for "
				f"{display_name} run {run_id}: {csv_path}"
			)
		dataframe = pd.read_csv(csv_path)
		if dataframe.empty:
			raise ValueError(f"GBIF test metrics are empty: {csv_path}")

		latest = dataframe.iloc[-1]
		rows.append({
			"Model": display_name,
			**{
				metric: latest[metric] if metric in dataframe.columns else pd.NA
				for metric in METRIC_COLUMNS
			},
		})

	table = pd.DataFrame(rows).rename(
		columns={
			"loss": "Loss",
			"order_acc": "Order Acc.",
			"family_acc": "Family Acc.",
			"genus_acc": "Genus Acc.",
			"species_acc": "Species Acc.",
			"fpa": "FPA",
			"tice": "TICE",
			"wap": "wAP",
		}
	)
	output_dir = Path(output_dir)
	output_dir.mkdir(parents=True, exist_ok=True)
	output_path = output_dir / (
		f"{save_name}.tex" if save_name else f"{dataset}_model_comparison.tex"
	)
	_write_latex_table(
		table,
		output_path,
		caption=(
			f"{domain.title()} domain: model evaluation metrics on the "
			f"{dataset_set_label} set"
			+ (
				f" (CA: {ca_prediction_mode} predictions)"
				if ca_prediction_mode and "consistency_aware" in model_runs
				else ""
			)
		),
		label=f"tab:{domain}-{dataset}-model-comparison",
		float_format="%.3f".__mod__,
	)
	return output_path


def create_ca_prediction_mode_comparison_table(
	run_dir, output_dir, domain, dataset, save_name=None
):
	history_filename, dataset_label = _dataset_history(dataset)
	rows = []
	for disabled, label in ((True, "Raw"), (False, "Ensemble")):
		csv_path = resolve_ca_results_dir(run_dir, disabled) / history_filename
		if not csv_path.is_file():
			raise FileNotFoundError(f"CA {label.lower()} metrics missing: {csv_path}")
		dataframe = pd.read_csv(csv_path)
		if dataframe.empty:
			raise ValueError(f"CA {label.lower()} metrics are empty: {csv_path}")
		missing = set(METRIC_COLUMNS) - {"loss"} - set(dataframe.columns)
		if missing:
			raise ValueError(f"Metrics missing from {csv_path}: {sorted(missing)}")
		latest = dataframe.iloc[-1]
		if "epoch" not in dataframe.columns or pd.isna(latest["epoch"]):
			raise ValueError(f"Evaluation epoch missing from {csv_path}")
		rows.append({
			"Prediction mode": label,
			"Epoch": latest["epoch"],
			**{
				metric: latest[metric] if metric in dataframe.columns else pd.NA
				for metric in METRIC_COLUMNS
			},
		})
	table = pd.DataFrame(rows).rename(columns={
		"loss": "Loss",
		"order_acc": "Order Acc.",
		"family_acc": "Family Acc.",
		"genus_acc": "Genus Acc.",
		"species_acc": "Species Acc.",
		"fpa": "FPA",
		"tice": "TICE",
		"wap": "wAP",
	})
	output_dir = Path(output_dir)
	output_dir.mkdir(parents=True, exist_ok=True)
	output_path = output_dir / (
		f"{save_name}.tex"
		if save_name
		else f"{dataset}_ca_prediction_mode_comparison.tex"
	)
	_write_latex_table(
		table,
		output_path,
		caption=(
			f"{domain.title()} domain: CA prediction modes on the "
			f"{dataset_label} set (run {Path(run_dir).name})"
		),
		label=f"tab:{domain}-{dataset}-ca-prediction-modes",
		float_format="%.3f".__mod__,
	)
	return output_path


def generate_latex_tables(
	results_dir, output_dir=None, top_n=20, dataset_key="val", save_name=None
):
	results_dir = Path(results_dir)
	output_dir = Path(output_dir) if output_dir else results_dir
	if top_n <= 0:
		raise ValueError("top_n must be greater than zero")
	if not results_dir.is_dir():
		raise FileNotFoundError(f"Results directory does not exist: {results_dir}")

	output_dir.mkdir(parents=True, exist_ok=True)
	created = create_hardest_class_tables(
		results_dir,
		output_dir,
		top_n,
		dataset_key,
		save_name,
	)
	evaluation_table = create_evaluation_table(results_dir, output_dir, save_name)
	if evaluation_table is not None:
		created.append(evaluation_table)
	if not created:
		raise FileNotFoundError(
			f"No hardest-class or evaluation CSVs found in {results_dir}"
		)
	return created


def _parse_save_name(value):
	if value.endswith(".tex"):
		value = value[:-4]
	if not value or value in {".", ".."} or "/" in value or "\\" in value:
		raise argparse.ArgumentTypeError("save name must be a filename, not a path")
	return value


def main():
	parser = argparse.ArgumentParser(
		description="Generate LaTeX tables from saved model evaluation CSV files."
	)
	parser.add_argument("--results_dir", type=Path, required=True)
	parser.add_argument("--output_dir", type=Path, default=None)
	parser.add_argument(
		"--save_name", "--save-name", type=_parse_save_name, default=None,
		help=(
			"Output filename without .tex for comparison tables; for multiple "
			"tables, prefix each filename with this name."
		),
	)
	parser.add_argument("--top_n", type=int, default=20)
	comparison_group = parser.add_mutually_exclusive_group()
	comparison_group.add_argument(
		"--gbif-model-run-ids",
		nargs="+",
		metavar="RUN_ID",
		help=(
			"Generate only the GBIF test comparison table using one or more run "
			"IDs. Pair these with --gbif-models in the same order."
		),
	)
	comparison_group.add_argument(
		"--ca-mode-comparison-run-id",
		help="Compare the raw and ensemble results for this CA run ID.",
	)
	parser.add_argument(
		"--gbif-models",
		nargs="+",
		choices=[model_name for model_name, _ in GBIF_MODEL_LABELS],
		default=None,
		metavar="MODEL",
		help=(
			"Model folders paired with --gbif-model-run-ids. Defaults to all "
			"models in display order; specify a subset to omit models."
		),
	)
	parser.add_argument(
		"--domain",
		choices=["plants", "insects"],
		default="insects",
		help="Domain used in the table caption and label.",
	)
	parser.add_argument(
		"--dataset",
		default="gbif_test",
		help="Test dataset to compare (default: gbif_test).",
	)
	add_ca_prediction_mode_argument(parser)
	args = parser.parse_args()

	if args.ca_mode_comparison_run_id:
		if args.gbif_models is not None or args.disable_test_time_ensemble is not None:
			parser.error(
				"--ca-mode-comparison-run-id compares both modes and cannot be "
				"combined with --gbif-models or --disable-test-time-ensemble"
			)
		run_dir = args.results_dir / "consistency_aware" / args.ca_mode_comparison_run_id
		output_dir = args.output_dir or args.results_dir / "plots" / args.domain
		output_path = create_ca_prediction_mode_comparison_table(
			run_dir, output_dir, args.domain, args.dataset, save_name=args.save_name
		)
		print(f"Saved {output_path}")
		return

	if args.gbif_model_run_ids:
		model_names = args.gbif_models or [
			model_name for model_name, _ in GBIF_MODEL_LABELS
		]
		if len(model_names) != len(args.gbif_model_run_ids):
			parser.error(
				"--gbif-models and --gbif-model-run-ids must contain the same "
				"number of values; specify --gbif-models when selecting a subset."
			)
		model_runs = []
		for model_name, run_id in zip(model_names, args.gbif_model_run_ids):
			results_dir = args.results_dir / model_name / run_id
			if model_name == "consistency_aware":
				results_dir = resolve_ca_results_dir(
					results_dir, args.disable_test_time_ensemble
				)
			model_runs.append((model_name, run_id, results_dir))
		ca_mode = next(
			(
				results_dir.name
				for model_name, run_id, results_dir in model_runs
				if model_name == "consistency_aware"
				and results_dir != args.results_dir / model_name / run_id
			),
			None,
		)
		output_dir = args.output_dir or args.results_dir / "plots" / args.domain
		output_path = create_gbif_model_comparison_table(
			model_runs,
			output_dir,
			args.domain,
			dataset=args.dataset,
			ca_prediction_mode=ca_mode,
			save_name=args.save_name,
		)
		print(f"Saved {output_path}")
		return

	if args.gbif_models is not None:
		parser.error("--gbif-models requires --gbif-model-run-ids")

	results_dir = resolve_ca_results_dir(
		args.results_dir, args.disable_test_time_ensemble
	)
	for output_path in generate_latex_tables(
		results_dir,
		args.output_dir,
		args.top_n,
		save_name=args.save_name,
	):
		print(f"Saved {output_path}")


if __name__ == "__main__":
	main()
