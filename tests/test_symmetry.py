from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import pandas as pd


SCRIPT = Path(__file__).resolve().parents[1] / "src/modeling/metrics/symmetry.py"


class SymmetryCliTest(unittest.TestCase):
    def run_analysis(self, root, rows, *extra):
        predictions = root / "predictions.csv"
        pd.DataFrame(rows, columns=[
            "true_class_id", "predicted_class_id", "true_species", "predicted_species",
        ]).to_csv(predictions, index=False)
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--predictions", str(predictions),
             "--output-dir", str(root / "output"), "--dataset-key", "test", *extra],
            capture_output=True, text=True,
        )

    def test_counts_are_reconstructed_and_normalized_by_true_class(self):
        rows = ([(10, 10, "A", "A")] * 8 + [(10, 20, "A", "B")] * 2
                + [(20, 20, "B", "B")] * 3 + [(20, 10, "B", "A")]
                + [(20, 30, "B", "C")])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = self.run_analysis(
                root, rows, "--min-pair-errors", "1", "--min-species-errors", "1"
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            output = root / "output"
            global_df = pd.read_csv(output / "test_species_symmetry_global.csv")
            self.assertAlmostEqual(global_df.loc[0, "global_symmetry"], 2 / 3)
            pairs = pd.read_csv(output / "test_species_symmetry_pairs.csv")
            ab = pairs[(pairs.species_a == "A") & (pairs.species_b == "B")].iloc[0]
            self.assertAlmostEqual(ab.rate_a_to_b, 0.2)
            self.assertAlmostEqual(ab.rate_b_to_a, 0.2)
            self.assertEqual(ab.raw_errors, 3)
            bc = pairs[(pairs.species_a == "B") & (pairs.species_b == "C")].iloc[0]
            self.assertEqual(bc.rate_b_to_a, 0)
            species = pd.read_csv(output / "test_species_symmetry_per_species.csv")
            self.assertEqual(species.set_index("species").loc["C", "support"], 0)

    def test_no_errors_produces_empty_tables_with_headers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = self.run_analysis(root, [(1, 1, "A", "A")])
            self.assertEqual(result.returncode, 0, result.stderr)
            output = root / "output"
            self.assertEqual(
                pd.read_csv(output / "test_species_symmetry_global.csv").iloc[0, 0], 1
            )
            self.assertTrue(pd.read_csv(output / "test_species_symmetry_pairs.csv").empty)
            self.assertTrue(pd.read_csv(output / "test_species_symmetry_per_species.csv").empty)

    def test_default_thresholds_do_not_filter_global_symmetry(self):
        rows = [(1, 1, "A", "A")] * 8 + [(1, 2, "A", "B")] * 2
        rows += [(2, 2, "B", "B")] * 9 + [(2, 1, "B", "A")]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = self.run_analysis(root, rows)
            self.assertEqual(result.returncode, 0, result.stderr)
            output = root / "output"
            self.assertAlmostEqual(
                pd.read_csv(output / "test_species_symmetry_global.csv").iloc[0, 0],
                2 / 3,
            )
            self.assertTrue(pd.read_csv(output / "test_species_symmetry_pairs.csv").empty)
            self.assertTrue(pd.read_csv(output / "test_species_symmetry_per_species.csv").empty)

    def test_invalid_predictions_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self.run_analysis(Path(tmp), [("bad", 1, "A", "B")])
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Unable to parse", result.stderr)


if __name__ == "__main__":
    unittest.main()
