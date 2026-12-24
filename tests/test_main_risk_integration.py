import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier

import main


class MainRiskIntegrationTests(unittest.TestCase):
    def test_test_predictions_are_assessed_and_saved(self):
        X_train = np.asarray([[-3], [-2], [-1], [1], [2], [3]], dtype=float)
        y_train = np.asarray([0, 0, 0, 1, 1, 1])
        X_test = np.asarray([[-2.5], [2.5]], dtype=float)
        y_test = np.asarray([0, 1])
        models = {
            "Tree": DecisionTreeClassifier(random_state=42),
            "NormalOnly": DummyClassifier(strategy="constant", constant=0),
        }

        with patch("main.get_models", return_value=models):
            results = main.train_and_evaluate(X_train, X_test, y_train, y_test)

        risk_assessments = results[4]
        self.assertEqual(len(risk_assessments), len(X_test) * len(models))
        attack_rows = risk_assessments[risk_assessments["Test_sample"] == 1]
        self.assertTrue(attack_rows["Models_disagree"].all())
        self.assertTrue((attack_rows["Recommendation"] == "human_review").all())

        with tempfile.TemporaryDirectory() as output_dir:
            main.save_outputs(*results, output_dir=output_dir)
            output_path = os.path.join(output_dir, "risk_assessments.csv")
            self.assertTrue(os.path.isfile(output_path))
            saved = pd.read_csv(output_path)
            self.assertEqual(len(saved), len(risk_assessments))
            self.assertIn("Recommendation", saved.columns)


if __name__ == "__main__":
    unittest.main()
