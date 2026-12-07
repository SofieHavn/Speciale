from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from modeling.plotting.tables import main


class ModelComparisonTableTest(unittest.TestCase):
    def test_multiple_datasets_across_models_and_missing_results(self):
        models = ("vanilla_single", "vanilla_single_small", "simple_hierarchical", "consistency_aware")
        datasets = ("ip102_pad", "ip102_resize", "ip102_discard")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for model_index, model in enumerate(models):
                run = root / model / "run"
                if model == "consistency_aware":
                    run = run / "raw"
                run.mkdir(parents=True)
                for dataset_index, dataset in enumerate(datasets):
                    if model == "simple_hierarchical" and dataset == "ip102_resize":
                        continue
                    pd.DataFrame({
                        "species_acc": [0.1 * (model_index + 1) + 0.01 * dataset_index]
                    }).to_csv(run / f"test_history_{dataset}.csv", index=False)
            args = [
                "tables.py", "--results_dir", str(root), "--output_dir", str(root),
                "--gbif-model-run-ids", *("run" for _ in models),
                "--gbif-models", *models, "--dataset", *datasets,
                "--disable-test-time-ensemble", "True", "--save_name", "ip102",
            ]
            output = StringIO()
            with patch.object(sys, "argv", args), redirect_stdout(output):
                main()

            latex = (root / "ip102.tex").read_text()
            rows = [line for line in latex.splitlines() if " & IP102 (" in line]
            self.assertEqual(len(rows), 12)
            self.assertIn("VS & IP102 (pad) test", rows[0])
            self.assertIn("0.100", rows[0])
            self.assertIn("SH & IP102 (resize) test", rows[7])
            self.assertIn("--", rows[7])
            self.assertIn("CA & IP102 (discard) test", rows[11])
            self.assertIn("0.420", rows[11])
            self.assertIn("raw predictions", latex)
            self.assertIn("Metrics missing for SH run run", output.getvalue())

    def test_single_dataset_keeps_existing_table_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "vanilla_single" / "run"
            run.mkdir(parents=True)
            pd.DataFrame({"species_acc": [0.5]}).to_csv(
                run / "test_history_gbif.csv", index=False
            )
            args = [
                "tables.py", "--results_dir", str(root), "--output_dir", str(root),
                "--gbif-model-run-ids", "run", "--gbif-models", "vanilla_single",
                "--dataset", "gbif_test",
            ]
            with patch.object(sys, "argv", args), redirect_stdout(StringIO()):
                main()
            latex = (root / "gbif_test_model_comparison.tex").read_text()
            self.assertIn("VS &", latex)
            self.assertNotIn(r"\textbf{Dataset}", latex)
            self.assertIn("GBIF test set", latex)

    def test_gbif_and_shared_species_subsets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "consistency_aware" / "run" / "raw"
            run.mkdir(parents=True)
            for filename, accuracy in (
                ("test_history_gbif.csv", 0.1),
                ("test_subset_history_ip102_species.csv", 0.2),
                ("test_subset_history_bjerge_species.csv", 0.3),
            ):
                pd.DataFrame({"species_acc": [accuracy]}).to_csv(run / filename, index=False)
            args = [
                "tables.py", "--results_dir", str(root), "--output_dir", str(root),
                "--gbif-model-run-ids", "run", "--gbif-models", "consistency_aware",
                "--dataset", "gbif_test", "ip102_species_subset", "bjerge_species_subset",
                "--disable-test-time-ensemble", "True", "--save_name", "subsets",
            ]
            with patch.object(sys, "argv", args), redirect_stdout(StringIO()):
                main()
            latex = (root / "subsets.tex").read_text()
            for label, accuracy in (
                ("GBIF test", "0.100"),
                ("GBIF test (IP102 species)", "0.200"),
                ("GBIF test (TL species)", "0.300"),
            ):
                row = next(line for line in latex.splitlines() if f"CA & {label} &" in line)
                self.assertIn(accuracy, row)


if __name__ == "__main__":
    unittest.main()
