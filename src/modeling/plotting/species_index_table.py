import argparse
import csv
from pathlib import Path


def escape_latex(text):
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
    return "".join(replacements.get(char, char) for char in text)


def write_table(index_csv, output):
    with index_csv.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"matrix_index", "class_id", "class_name"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing columns in {index_csv}: {sorted(missing)}")
        rows = list(reader)

    if not rows:
        raise ValueError(f"Class index CSV is empty: {index_csv}")

    lines = [
        r"% Requires \usepackage{longtable} and \usepackage{booktabs}.",
        r"\begin{longtable}{rrl}",
        r"\caption{Species index for the confusion matrix.}\\",
        r"\toprule",
        r"Matrix index & Class ID & Species \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        r"Matrix index & Class ID & Species \\",
        r"\midrule",
        r"\endhead",
        r"\midrule",
        r"\multicolumn{3}{r}{Continued on next page}\\",
        r"\endfoot",
        r"\bottomrule",
        r"\endlastfoot",
    ]
    for row in rows:
        matrix_index = int(row["matrix_index"])
        class_id = int(row["class_id"])
        name = row["class_name"]
        if matrix_index < 0 or not name or not name.strip():
            raise ValueError(f"Invalid class index row: {row}")
        lines.append(f"{matrix_index} & {class_id} & {escape_latex(name)} " + r"\\")
    lines.append(r"\end{longtable}")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved: {output}")


def main():
    parser = argparse.ArgumentParser(
        description="Create an appendix table from a confusion-matrix class index CSV."
    )
    parser.add_argument("--class-index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_table(args.class_index, args.output)


if __name__ == "__main__":
    main()
