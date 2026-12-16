import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from modeling.analysis.count_parameters import count_parameters


class CountParametersTest(unittest.TestCase):
    def test_excludes_frozen_parameters_from_trainable_count(self):
        model = nn.Sequential(nn.Linear(3, 2), nn.Linear(2, 1))
        model[0].requires_grad_(False)
        self.assertEqual(count_parameters(model), (11, 3))

    def test_cli_counts_models_using_training_class_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            hierarchy = Path(directory) / "occurrences.csv"
            hierarchy.write_text(
                "gbifID,order,family,genus,species\n"
                "1,order1,family1,genus1,species1\n"
                "2,order1,family1,genus2,species2\n"
            )
            result = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "src/modeling/analysis/count_parameters.py"),
                    "--hierarchy-path",
                    str(hierarchy),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
        self.assertIn(
            "Class counts (including <UNK>): "
            "{'order': 2, 'family': 2, 'genus': 3, 'species': 3}",
            result.stdout,
        )
        self.assertIn("Vanilla single\nTotal parameters: 24,567,370\n"
                      "Trainable parameters: 24,567,370", result.stdout)
        self.assertIn("Simple hierarchical\nTotal parameters: 24,565,194\n"
                      "Trainable parameters: 24,565,194", result.stdout)
        self.assertIn("CA\nTotal parameters: 25,716,298\n"
                      "Trainable parameters: 25,716,298", result.stdout)


if __name__ == "__main__":
    unittest.main()
