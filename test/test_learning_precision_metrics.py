"""Independent evaluation covers tied rankings, crisp violations and shared parameters."""

import unittest

import numpy as np

from benchmarks.learning_precision_metrics import (
    binary_auroc,
    classification_metrics,
    evaluate_parameters,
    predict_probabilities,
    summarize_results,
    transitivity_metrics,
)


class TestLearningPrecisionMetrics(unittest.TestCase):
    def test_auroc_ordering_and_ties(self) -> None:
        self.assertEqual(binary_auroc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]), 0.75)
        self.assertEqual(binary_auroc([0, 1, 0, 1], [0.2, 0.8, 0.1, 0.9]), 1.0)
        self.assertEqual(binary_auroc([0, 1, 0, 1], [0.8, 0.2, 0.9, 0.1]), 0.0)
        self.assertEqual(binary_auroc([0, 1, 1, 0], [0.5, 0.5, 0.5, 0.5]), 0.5)
        self.assertEqual(binary_auroc([1, 0, 1, 0], [0.9, 0.9, 0.1, 0.1]), 0.5)
        self.assertIsNone(binary_auroc([1, 1], [0.1, 0.9]))

    def test_classification_metrics_expose_all_negative_predictions(self) -> None:
        metrics = classification_metrics([0, 1, 0, 1], [0.1, 0.2, 0.3, 0.4])
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["positive_accuracy"], 0.0)
        self.assertEqual(metrics["negative_accuracy"], 1.0)
        self.assertEqual(metrics["prevalence"], 0.5)
        self.assertEqual(metrics["predicted_positive_rate"], 0.0)
        self.assertAlmostEqual(metrics["brier"], 0.275)
        self.assertEqual(classification_metrics([1], [0.5])["accuracy"], 1.0)

    def test_known_transitivity_truth_and_crisp_violation_counts(self) -> None:
        metrics = transitivity_metrics([[1, 1, 0], [1, 1, 1], [0, 1, 0], [0.5, 0.5, 0.4]])
        self.assertEqual(metrics["triple_count"], 4)
        self.assertEqual(metrics["antecedent_count"], 3)
        self.assertEqual(metrics["violation_count"], 2)
        self.assertAlmostEqual(metrics["conditional_violation_rate"], 2 / 3)
        self.assertEqual(metrics["unconditional_violation_rate"], 0.5)
        self.assertEqual(transitivity_metrics([[1, 1, 0]])["transitivity_sat"], 0.0)
        # For an all-true triple the implication is .9999, then forall stabilizes it again.
        self.assertAlmostEqual(transitivity_metrics([[1, 1, 1]])["transitivity_sat"], 0.9999**2)

    def test_vacuous_crisp_transitivity_is_unavailable_not_zero(self) -> None:
        metrics = transitivity_metrics([[0, 0, 0], [0.1, 0.9, 0.2]])
        self.assertEqual(metrics["antecedent_count"], 0)
        self.assertEqual(metrics["violation_count"], 0)
        self.assertIsNone(metrics["conditional_violation_rate"])
        self.assertEqual(metrics["unconditional_violation_rate"], 0.0)

    def test_same_parameters_have_identical_common_float64_metrics(self) -> None:
        random = np.random.default_rng(81)
        weight = random.normal(size=(16, 1)).astype(np.float32)
        bias = np.array([0.1], dtype=np.float32)
        pairs = random.normal(size=(12, 2, 8)).astype(np.float32)
        triples = random.normal(size=(15, 3, 8)).astype(np.float32)
        labels = np.tile([0, 1], 6)
        native = evaluate_parameters(weight, bias, pairs.reshape(12, 16), labels, triples)
        accurate = evaluate_parameters(weight.copy(), bias.copy(), pairs.copy(), labels, triples)
        self.assertEqual(native, accurate)
        logits = pairs.reshape(12, 16).astype(np.float64) @ weight.astype(np.float64) + bias
        expected = 1 / (1 + np.exp(-logits[:, 0]))
        probabilities = predict_probabilities(weight, bias, pairs.reshape(12, 16))
        self.assertEqual(probabilities.dtype, np.dtype("float64"))
        np.testing.assert_allclose(probabilities, expected, rtol=1e-15, atol=1e-15)

    def test_sigmoid_is_finite_for_extreme_logits(self) -> None:
        values = predict_probabilities([[1.0]], [0.0], [[-1000.0], [1000.0]])
        np.testing.assert_array_equal(values, [0.0, 1.0])

    def test_paired_summary_measures_seed_variation_and_missing_arms(self) -> None:
        records = []
        for seed, (native, accurate) in enumerate(((0.5, 0.6), (0.7, 0.72), (0.9, 0.88))):
            for mode, value in (("native", native), ("accurate", accurate)):
                records.append(
                    {
                        "status": "ok",
                        "config": {
                            "regime": "n128",
                            "domain_size": 128,
                            "seed": seed,
                            "mode": mode,
                            "optimizer": "SGD",
                            "steps": 10,
                            "profile": "main",
                        },
                        "evaluation_split": "test",
                        "final_metrics": {"accuracy": value},
                    }
                )
        result = summarize_results(records)
        accuracy = next(row for row in result["summary"] if row["metric"] == "accuracy")
        self.assertEqual(accuracy["paired_seeds"], 3)
        self.assertAlmostEqual(accuracy["native_seed_sd"], 0.2)
        differences = np.array([0.1, 0.02, -0.02])
        self.assertAlmostEqual(accuracy["delta_mean"], differences.mean())
        standard_error = differences.std(ddof=1) / np.sqrt(3)
        self.assertAlmostEqual(accuracy["delta_standard_error"], standard_error)
        self.assertAlmostEqual(
            accuracy["delta_ci95_high"], differences.mean() + 4.302652730 * standard_error
        )
        incomplete = summarize_results(records[:-1])
        self.assertEqual(len(incomplete["unavailable_pairs"]), 1)
        self.assertEqual(incomplete["unavailable_pairs"][0]["seed"], 2)


if __name__ == "__main__":
    unittest.main()
