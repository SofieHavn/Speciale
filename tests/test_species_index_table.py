import csv
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "src/modeling/plotting/species_index_table.py"


class SpeciesIndexTableTest(unittest.TestCase):
    def test_matrix_index_option_uses_displayed_positions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = root / "index.csv"
            index.write_text(
                "matrix_index,class_id,class_name\n0,10,Species A\n1,42,Species B\n",
                encoding="utf-8",
            )
            output = root / "index.tex"
            result = subprocess.run(
                [sys.executable, str(SCRIPT), "--class-index", str(index),
                 "--output", str(output), "--matrix-index"],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            table = output.read_text(encoding="utf-8")
            self.assertIn(r"Matrix index & Species \\", table)
            self.assertIn(r"0 & Species A \\", table)
            self.assertIn(r"1 & Species B \\", table)

    def test_table_uses_class_ids_and_escapes_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = root / "index.csv"
            with index.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(["matrix_index", "class_id", "class_name", "support"])
                writer.writerow([0, 10, "Species A", 5])
                writer.writerow([1, 42, "Species_B & C", 0])
            output = root / "index.tex"
            result = subprocess.run(
                [sys.executable, str(SCRIPT), "--class-index", str(index),
                 "--output", str(output)],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            table = output.read_text(encoding="utf-8")
            self.assertIn(r"\begin{longtable}{rl}", table)
            self.assertIn(r"10 & Species A \\", table)
            self.assertIn(r"42 & Species\_B \& C \\", table)
            self.assertNotIn("Matrix index", table)
            self.assertIn(r"\end{longtable}", table)

    def test_missing_columns_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = root / "index.csv"
            index.write_text("matrix_index,class_id\n0,10\n", encoding="utf-8")
            output = root / "index.tex"
            result = subprocess.run(
                [sys.executable, str(SCRIPT), "--class-index", str(index),
                 "--output", str(output)],
                capture_output=True, text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("class_name", result.stderr)
            self.assertFalse(output.exists())

    @unittest.skipUnless(shutil.which("pdflatex"), "pdflatex is not installed")
    def test_long_table_compiles_across_pages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = root / "index.csv"
            with index.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(["matrix_index", "class_id", "class_name"])
                for i in range(150):
                    writer.writerow([i, i + 10, f"Species_{i} & test"])
            output = root / "index.tex"
            generated = subprocess.run(
                [sys.executable, str(SCRIPT), "--class-index", str(index),
                 "--output", str(output)],
                capture_output=True, text=True,
            )
            self.assertEqual(generated.returncode, 0, generated.stderr)
            (root / "main.tex").write_text(
                "\\documentclass{memoir}\n"
                "\\usepackage{booktabs}\n\\usepackage{longtable}\n"
                "\\begin{document}\n\\input{index.tex}\n\\end{document}\n",
                encoding="utf-8",
            )
            result = subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                cwd=root, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout)
            pages = re.search(r"Output written on main\.pdf \((\d+) pages?", result.stdout)
            self.assertIsNotNone(pages, result.stdout)
            self.assertGreater(int(pages.group(1)), 1)


if __name__ == "__main__":
    unittest.main()
