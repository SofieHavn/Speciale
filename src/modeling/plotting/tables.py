import argparse
from pathlib import Path

import pandas as pd


CLASS_LEVELS = ("order", "family", "genus", "species")
EVALUATION_FILES = (
	("Validation", "val_history.csv"),
	("Bjerge test", "test_history_bjerge.csv"),
	("IP102 test", "test_history_ip102.csv"),
)
METRIC_COLUMNS = (
	"order_acc",
	"family_acc",
	"genus_acc",
	"species_acc",
	"fpa",
	"tice",
	"wap",
)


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


def create_hardest_class_tables(results_dir, output_dir, top_n=20):
	created = []
	for level in CLASS_LEVELS:
		csv_path = results_dir / f"{level}_hard_classes.csv"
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
		if "support" in dataframe.columns:
			columns.append("support")

		table = dataframe[columns].rename(
			columns={
				"class_name": "Class",
				"precision": "Precision",
				"recall": "Recall",
				"f1": "F1-score",
				"support": "Support",
			}
		)
		output_path = output_dir / f"{level}_hardest_classes.tex"
		_write_latex_table(
			table,
			output_path,
			caption=f"{top_n} hardest {level} classes by F1-score",
			label=f"tab:{level}-hardest-classes",
			float_format="%.3f".__mod__,
		)
		created.append(output_path)

	return created


def create_evaluation_table(results_dir, output_dir):
	rows = []
	for dataset_name, filename in EVALUATION_FILES:
		csv_path = results_dir / filename
		if not csv_path.is_file():
			continue

		dataframe = pd.read_csv(csv_path)
		if dataframe.empty:
			continue
		latest = dataframe.iloc[-1]
		if dataset_name == "Validation" and "epoch" in dataframe.columns:
			dataset_label = f"Validation (epoch {int(latest['epoch'])})"
		else:
			dataset_label = dataset_name
		row = {"Dataset": dataset_label}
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
	output_path = output_dir / "evaluation_results.tex"
	_write_latex_table(
		table,
		output_path,
		caption="Evaluation metrics by dataset",
		label="tab:evaluation-results",
		float_format="%.3f".__mod__,
	)
	return output_path


def generate_latex_tables(results_dir, output_dir=None, top_n=20):
	results_dir = Path(results_dir)
	output_dir = Path(output_dir) if output_dir else results_dir
	if top_n <= 0:
		raise ValueError("top_n must be greater than zero")
	if not results_dir.is_dir():
		raise FileNotFoundError(f"Results directory does not exist: {results_dir}")

	output_dir.mkdir(parents=True, exist_ok=True)
	created = create_hardest_class_tables(results_dir, output_dir, top_n)
	evaluation_table = create_evaluation_table(results_dir, output_dir)
	if evaluation_table is not None:
		created.append(evaluation_table)
	if not created:
		raise FileNotFoundError(
			f"No hardest-class or evaluation CSVs found in {results_dir}"
		)
	return created


def main():
	parser = argparse.ArgumentParser(
		description="Generate LaTeX tables from saved model evaluation CSV files."
	)
	parser.add_argument("--results_dir", type=Path, required=True)
	parser.add_argument("--output_dir", type=Path, default=None)
	parser.add_argument("--top_n", type=int, default=20)
	args = parser.parse_args()

	for output_path in generate_latex_tables(
		args.results_dir,
		args.output_dir,
		args.top_n,
	):
		print(f"Saved {output_path}")


if __name__ == "__main__":
	main()
