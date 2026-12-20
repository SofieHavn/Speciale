import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from modeling.result_paths import add_ca_prediction_mode_argument, resolve_ca_results_dir


CLASS_LEVELS = ("order", "family", "genus", "species")
CA_LOSS_WEIGHTS_HEADER = r"$\alpha_{loss}$ / $\beta_{loss}$"
TEST_DATASET_LABELS = {
	"bjerge": "TL test",
	"bjerge_pad": "TL (pad)",
	"bjerge_resize": "TL (resize)",
	"cnw_pad": "CNW (pad)",
	"cnw_discard": "CNW (discard)",
	"cnw_resize": "CNW (resize)",
	"gbif": "GBIF test",
	"ip102_pad": "IP102 (pad)",
	"ip102_discard": "IP102 (discard)",
	"ip102_resize": "IP102 (resize)",
}
VALIDATION_SUBSET_LABELS = {
	"bjerge_species": "Validation subset: TL species",
}
TEST_SUBSET_LABELS = {
	"ip102_species_subset": ("ip102_species", "GBIF test (IP102 species)"),
	"bjerge_species_subset": ("bjerge_species", "GBIF test (TL species)"),
	"cnw_species_subset": ("cnw_species", "GBIF test (CNW species)"),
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
	("vanilla_single", "VS"),
	("vanilla_single_small", "VS*"),
	("simple_hierarchical", "SH"),
	("consistency_aware", "CA"),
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


def _write_latex_table(
	dataframe, output_path, caption, label, float_format, highlight_best=False,
	plain_tabular=False, italic_columns=(),
):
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

	best_values = {}
	if highlight_best:
		for column in dataframe.select_dtypes(include="number").columns:
			if column == "Epoch":
				continue
			values = dataframe[column].dropna()
			if not values.empty:
				best_values[column] = (
					values.min()
					if column in {"Loss", "TICE"}
					else values.max()
				)

	def format_cell(value, column):
		if pd.isna(value):
			return "--"
		if isinstance(value, (int, float)) and not isinstance(value, bool):
			if column in {"Support", "Epoch"}:
				text = str(int(value))
			else:
				text = float_format(value)
			if column in best_values and value == best_values[column]:
				return f"\\textbf{{{text}}}"
			return text
		text = escape_latex(value)
		if column in italic_columns and value != "--":
			return f"\\textit{{{text}}}"
		return text

	column_alignments = []
	flexible_column_used = False
	for column in dataframe.columns:
		if pd.api.types.is_numeric_dtype(dataframe[column]):
			column_alignments.append("r")
		elif not plain_tabular and not flexible_column_used:
			column_alignments.append("X")
			flexible_column_used = True
		else:
			column_alignments.append("l")
	column_spec = " ".join(column_alignments)
	headers = " & ".join(
		f"\\textbf{{{column if column == CA_LOSS_WEIGHTS_HEADER else escape_latex(column)}}}"
		for column in dataframe.columns
	)
	rows = [
		" & ".join(
			format_cell(value, column)
			for column, value in zip(dataframe.columns, row)
		) + r" \\"
		for row in dataframe.itertuples(index=False, name=None)
	]
	body = "\n".join(rows)
	table_begin = (
		f"\\begin{{tabular}}{{{column_spec}}}\n"
		if plain_tabular
		else f"\\begin{{tabularx}}{{\\linewidth}}{{@{{}} {column_spec} @{{}}}}\n"
	)
	table_end = "\\end{tabular}\n" if plain_tabular else "\\end{tabularx}\n"
	latex = (
		"\\begin{table}[htbp]\n"
		"\\centering\n"
		"\\footnotesize\n"
		f"\\caption{{{escape_latex(caption)}}}\n"
		f"\\label{{{label}}}\n"
		f"{table_begin}"
		"\\toprule\n"
		f"{headers} \\\\\n"
		"\\midrule\n"
		f"{body}\n"
		"\\bottomrule\n"
		f"{table_end}"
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
	if dataset in TEST_SUBSET_LABELS:
		subset_key, label = TEST_SUBSET_LABELS[dataset]
		return f"test_subset_history_{subset_key}.csv", label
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


def create_level_accuracy_macro_f1_table(results_dir, output_dir, domain, save_name=None):
	results_dir = Path(results_dir)
	history_path = results_dir / "test_history_gbif.csv"
	f1_path = results_dir / "gbif_test_macrof1_without_unk.csv"
	history = pd.read_csv(history_path)
	f1 = pd.read_csv(f1_path)
	accuracy_columns = [f"{level}_acc" for level in CLASS_LEVELS]
	missing_columns = set(accuracy_columns) - set(history.columns)
	if missing_columns:
		raise ValueError(f"{history_path} is missing columns: {', '.join(sorted(missing_columns))}")
	if history.empty:
		raise ValueError(f"{history_path} has no accuracy rows")
	missing_columns = {"level", "macro_f1"} - set(f1.columns)
	if missing_columns:
		raise ValueError(f"{f1_path} is missing columns: {', '.join(sorted(missing_columns))}")
	if f1["level"].duplicated().any():
		raise ValueError(f"{f1_path} contains duplicate levels")
	f1 = f1.set_index("level")
	missing_levels = set(CLASS_LEVELS) - set(f1.index)
	if missing_levels:
		raise ValueError(f"{f1_path} is missing levels: {', '.join(sorted(missing_levels))}")

	accuracies = pd.to_numeric(history.iloc[-1][accuracy_columns], errors="raise")
	macro_f1 = pd.to_numeric(f1.loc[list(CLASS_LEVELS), "macro_f1"], errors="raise")
	if accuracies.isna().any() or macro_f1.isna().any():
		raise ValueError("Accuracy and macro F1 values must not be missing")
	table = pd.DataFrame([
		{"Metric": "Level accuracy", **{
			level.title(): accuracies[f"{level}_acc"] for level in CLASS_LEVELS
		}},
		{"Metric": "Level macro F1", **{
			level.title(): macro_f1[level] for level in CLASS_LEVELS
		}},
	])
	output_dir = Path(output_dir)
	output_dir.mkdir(parents=True, exist_ok=True)
	output_path = output_dir / f"{save_name or 'gbif_test_accuracy_macro_f1'}.tex"
	_write_latex_table(
		table, output_path,
		caption=f"{domain.title()}: GBIF test accuracy and macro F1 by taxonomic level (macro F1 includes only classes with test samples)",
		label=f"tab:{domain}-gbif-test-accuracy-macro-f1",
		float_format="%.3f".__mod__,
	)
	return output_path


def create_gbif_model_comparison_table(
	run_directories,
	output_dir,
	domain,
	dataset="gbif_test",
	ca_prediction_mode=None,
	save_name=None,
	include_ca_loss_weights=False,
	include_criterion=False,
	checkpoint_dir=None,
	datasets=None,
):
	if (include_ca_loss_weights or include_criterion) and checkpoint_dir is None:
		raise ValueError("A checkpoint directory is required to include checkpoint metadata.")
	datasets = [dataset] if datasets is None else list(datasets)
	if not datasets or len(datasets) != len(set(datasets)):
		raise ValueError("Datasets must be nonempty and must not contain duplicates.")
	model_runs = []
	seen_runs = set()
	for model_name, run_id, results_dir in run_directories:
		if model_name not in dict(GBIF_MODEL_LABELS):
			continue
		if (model_name, run_id) in seen_runs:
			raise ValueError(
				f"Run {run_id} selected more than once for {model_name}."
			)
		seen_runs.add((model_name, run_id))
		model_runs.append((model_name, run_id, Path(results_dir)))

	if not model_runs:
		return None

	rows = []
	dataset_labels = [_dataset_history(key)[1] for key in datasets]

	for model_name, display_name in GBIF_MODEL_LABELS:
		runs = [(run_id, results_dir) for name, run_id, results_dir in model_runs
			if name == model_name]
		for run_id, results_dir, dataset_key in (
			(run_id, results_dir, dataset_key)
			for run_id, results_dir in runs
			for dataset_key in datasets
		):
			history_filename, dataset_set_label = _dataset_history(dataset_key)
			csv_path = results_dir / history_filename
			latest = {}
			if not csv_path.is_file():
				print(f"WARNING: Metrics missing for {display_name} run {run_id}: {csv_path}", flush=True)
				latest = {metric: pd.NA for metric in METRIC_COLUMNS}
			else:
				dataframe = pd.read_csv(csv_path)
				if not dataframe.empty:
					latest = dataframe.iloc[-1].to_dict()
				else:
					print(f"WARNING: Empty metrics file for {display_name} run {run_id}: {csv_path}", flush=True)
					latest = {metric: pd.NA for metric in METRIC_COLUMNS}
			metadata = {}
			if include_ca_loss_weights or include_criterion:
				# Only try to load checkpoint metadata if we have valid epoch data
				if "epoch" in latest and not pd.isna(latest["epoch"]):
					try:
						metadata = _checkpoint_metadata(
							Path(checkpoint_dir) / model_name / run_id,
							latest,
							model_name == "consistency_aware",
							csv_path,
							include_weights=include_ca_loss_weights,
							include_criterion=include_criterion,
						)
					except (FileNotFoundError, ValueError) as e:
						print(f"WARNING: {e}", flush=True)
						meta_keys = {}
						if include_ca_loss_weights:
							meta_keys.update({"Alpha DE": "--", "Beta IN": "--"})
						if include_criterion:
							meta_keys.update({"Criterion": "--", "Epoch": pd.NA})
						metadata = meta_keys
				else:
					# No valid epoch in CSV, can't load checkpoint metadata
					print(f"WARNING: Evaluation epoch missing from {csv_path}", flush=True)
					meta_keys = {}
					if include_ca_loss_weights:
						meta_keys.update({"Alpha DE": "--", "Beta IN": "--"})
					if include_criterion:
						meta_keys.update({"Criterion": "--", "Epoch": pd.NA})
					metadata = meta_keys
			rows.append({
				"Model": (
					f"{display_name} ({run_id})"
					if len(runs) > 1 and (
						not include_ca_loss_weights
						or model_name != "consistency_aware"
					)
					else display_name
				),
				**({"Dataset": dataset_set_label} if len(datasets) > 1 else {}),
				**metadata,
				**{
					metric: latest.get(metric, pd.NA)
					for metric in METRIC_COLUMNS
				},
			})

	table = pd.DataFrame(rows).rename(
		columns={
			"loss": "Loss",
			"order_acc": "Order",
			"family_acc": "Family",
			"genus_acc": "Genus",
			"species_acc": "Species",
			"fpa": "FPA",
			"tice": "TICE",
			"wap": "wAP",
		}
	)
	
	if include_ca_loss_weights and "Alpha DE" in table.columns and "Beta IN" in table.columns:
		weights = table["Alpha DE"].astype(str) + " / " + table["Beta IN"].astype(str)
		table = table.drop(columns=["Alpha DE", "Beta IN"])
		position = (
			table.columns.get_loc("Criterion") + 1
			if "Criterion" in table.columns
			else 0
		)
		table.insert(position, CA_LOSS_WEIGHTS_HEADER, weights)
		# Remove Model column if all entries are the same (all CA)
		if "Model" in table.columns and table["Model"].nunique() == 1:
			table = table.drop(columns=["Model"])

	if include_criterion:
		table["Epoch"] = pd.to_numeric(table["Epoch"], errors="coerce")
	
	for col in METRIC_COLUMNS:
		renamed_col = {
			"loss": "Loss",
			"order_acc": "Order",
			"family_acc": "Family",
			"genus_acc": "Genus",
			"species_acc": "Species",
			"fpa": "FPA",
			"tice": "TICE",
			"wap": "wAP",
		}.get(col, col)
		if renamed_col in table.columns:
			table[renamed_col] = pd.to_numeric(table[renamed_col], errors="coerce")
	output_dir = Path(output_dir)
	output_dir.mkdir(parents=True, exist_ok=True)
	dataset_name = "_".join(datasets)
	output_path = output_dir / (
		f"{save_name}.tex" if save_name else f"{dataset_name}_model_comparison.tex"
	)
	
	# Determine label suffix based on flags
	label_suffix = ""
	if include_ca_loss_weights and include_criterion:
		label_suffix = "-alpha-beta-criterion"
	elif include_ca_loss_weights:
		label_suffix = "-alpha-beta"
	elif include_criterion:
		label_suffix = "-criterion"
	
	_write_latex_table(
		table,
		output_path,
		caption=(
			f"{domain.title()}: Model evaluation metrics on the "
			f"{', '.join(dataset_labels)} {'set' if len(datasets) == 1 else 'sets'}. "
			"Level metrics refers to the accuracy at that level"
			+ (
				f" ({ca_prediction_mode} predictions)"
				if ca_prediction_mode and any(
					name == "consistency_aware" for name, _, _ in model_runs
				)
				else ""
			)
		),
		label=f"tab:{domain}-{dataset_name}-model-comparison{label_suffix}",
		float_format="%.3f".__mod__,
		highlight_best=True,
		plain_tabular=include_criterion,
		italic_columns=("Criterion",) if include_criterion else (),
	)
	return output_path


def _checkpoint_metadata(checkpoint_dir, latest, is_ca, csv_path, include_weights=True, include_criterion=True):
	if "epoch" not in latest or pd.isna(latest["epoch"]):
		raise ValueError(f"Evaluation epoch missing from {csv_path}")
	epoch = float(latest["epoch"])
	if not epoch.is_integer() or epoch < 1:
		raise ValueError(f"Invalid evaluation epoch in {csv_path}: {latest['epoch']}")
	epoch = int(epoch)
	checkpoint_path = checkpoint_dir / f"checkpoint_epoch_{epoch}.pt"
	if not checkpoint_path.is_file():
		checkpoint_path = checkpoint_dir / f"best_checkpoint_epoch_{epoch}.pt"
	if not checkpoint_path.is_file():
		raise FileNotFoundError(
			f"No checkpoint for evaluation epoch {epoch} in {checkpoint_dir}"
		)

	import torch

	checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
	metadata = {}
	
	if include_criterion:
		criterion = checkpoint.get("early_stopping_metric")
		if criterion is None:
			print(f"WARNING: Early-stopping metric missing from {checkpoint_path}")
			criterion = "loss"
		metadata["Criterion"] = "wAF1" if criterion == "hier_macro_f1" else criterion
		checkpoint_epoch = checkpoint.get("epoch")
		if checkpoint_epoch is None or checkpoint_epoch != epoch - 1:
			raise ValueError(f"Checkpoint epoch does not match {checkpoint_path}")
		metadata["Epoch"] = epoch
	
	if include_weights:
		metadata["Alpha DE"] = "--"
		metadata["Beta IN"] = "--"
		if is_ca:
			hyperparameters = checkpoint.get("hyperparameters", {})
			for key, label in (("alpha_de", "Alpha DE"), ("beta_in", "Beta IN")):
				if key not in hyperparameters or hyperparameters[key] is None:
					raise ValueError(f"{key} missing from {checkpoint_path}")
				metadata[label] = str(hyperparameters[key])
	
	return metadata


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
			**{
				metric: latest[metric] if metric in dataframe.columns else pd.NA
				for metric in METRIC_COLUMNS
			},
		})
	table = pd.DataFrame(rows).rename(columns={
		"loss": "Loss",
		"order_acc": "Order",
		"family_acc": "Family",
		"genus_acc": "Genus",
		"species_acc": "Species",
		"fpa": "FPA",
		"tice": "TICE",
		"wap": "wAP",
	})
	for col in METRIC_COLUMNS:
		renamed_col = {
			"loss": "Loss",
			"order_acc": "Order",
			"family_acc": "Family",
			"genus_acc": "Genus",
			"species_acc": "Species",
			"fpa": "FPA",
			"tice": "TICE",
			"wap": "wAP",
		}.get(col, col)
		if renamed_col in table.columns:
			table[renamed_col] = pd.to_numeric(table[renamed_col], errors="coerce")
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
			f"{domain.title()}: Consistency-aware model prediction modes on the "
			f"{dataset_label}"
		),
		label=f"tab:{domain}-{dataset}-ca-prediction-modes",
		float_format="%.3f".__mod__,
		highlight_best=True,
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
	comparison_group.add_argument(
		"--level-accuracy-macro-f1",
		action="store_true",
		help="Compare GBIF test accuracy and macro F1 for classes with test samples from CSVs in the specified run directory.",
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
		"--include-ca-loss-weights",
		action="store_true",
		help=(
			"Include CA alpha DE and beta IN "
			"from each run's evaluation checkpoint."
		),
	)
	parser.add_argument(
		"--include-criterion",
		action="store_true",
		help=(
			"Include the early-stopping criterion "
			"from each run's evaluation checkpoint."
		),
	)
	parser.add_argument(
		"--checkpoint-dir",
		type=Path,
		default=None,
		help=(
			"Checkpoint root for --include-ca-loss-weights or --include-criterion "
			"(default: checkpoints alongside results_dir)."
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
		nargs="+",
		default=["gbif_test"],
		help="Datasets to compare (default: gbif_test); multiple datasets require --gbif-model-run-ids.",
	)
	add_ca_prediction_mode_argument(parser)
	args = parser.parse_args()

	if args.level_accuracy_macro_f1:
		if args.dataset != ["gbif_test"]:
			parser.error("--level-accuracy-macro-f1 requires --dataset gbif_test")
		if (
			args.gbif_models is not None
			or args.disable_test_time_ensemble is not None
			or args.include_ca_loss_weights
			or args.include_criterion
			or args.checkpoint_dir is not None
		):
			parser.error(
				"--level-accuracy-macro-f1 expects the run's results directory directly "
				"and cannot be combined with model, checkpoint, or prediction-mode options"
			)
		output_path = create_level_accuracy_macro_f1_table(
			args.results_dir, args.output_dir or args.results_dir, args.domain,
			save_name=args.save_name,
		)
		print(f"Saved {output_path}")
		return

	if args.ca_mode_comparison_run_id:
		if len(args.dataset) != 1:
			parser.error("--ca-mode-comparison-run-id requires exactly one dataset")
		if (
			args.gbif_models is not None
			or args.disable_test_time_ensemble is not None
			or args.include_ca_loss_weights
			or args.include_criterion
			or args.checkpoint_dir is not None
		):
			parser.error(
				"--ca-mode-comparison-run-id compares both modes and cannot be "
				"combined with --gbif-models, checkpoint options, "
				"or --disable-test-time-ensemble"
			)
		run_dir = args.results_dir / "consistency_aware" / args.ca_mode_comparison_run_id
		output_dir = args.output_dir or args.results_dir / "plots" / args.domain
		output_path = create_ca_prediction_mode_comparison_table(
			run_dir, output_dir, args.domain, args.dataset[0], save_name=args.save_name
		)
		print(f"Saved {output_path}")
		return

	if args.gbif_model_run_ids:
		if args.checkpoint_dir is not None and not args.include_ca_loss_weights and not args.include_criterion:
			parser.error("--checkpoint-dir requires --include-ca-loss-weights or --include-criterion")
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
			dataset=args.dataset[0],
			datasets=args.dataset,
			ca_prediction_mode=ca_mode,
			save_name=args.save_name,
			include_ca_loss_weights=args.include_ca_loss_weights,
			include_criterion=args.include_criterion,
			checkpoint_dir=args.checkpoint_dir or args.results_dir.parent / "checkpoints",
		)
		print(f"Saved {output_path}")
		return

	if args.gbif_models is not None:
		parser.error("--gbif-models requires --gbif-model-run-ids")
	if len(args.dataset) != 1:
		parser.error("Multiple datasets require --gbif-model-run-ids")
	if args.include_ca_loss_weights:
		parser.error("--include-ca-loss-weights requires --gbif-model-run-ids")
	if args.include_criterion:
		parser.error("--include-criterion requires --gbif-model-run-ids")
	if args.checkpoint_dir is not None:
		parser.error("--checkpoint-dir requires --include-ca-loss-weights or --include-criterion")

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
