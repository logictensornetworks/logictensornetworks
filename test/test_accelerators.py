"""Result packaging must preserve failures and reject misleading comparisons."""

import json
import math
from pathlib import Path
import tempfile
import unittest
import zipfile

from benchmarks.accelerators import compare_pair, make_archive, matrix, prepare_output


def record() -> dict:
    """Return a complete small worker result for comparisons."""
    return {
        "status": "ok",
        "initial_parameters": [[[0.2], [0.4]], [0.1]],
        "initial_gradients": [[[0.03], [0.01]], [0.02]],
        "one_update_parameters": [[[0.2015], [0.4005]], [0.101]],
        "final_parameters": [[[0.21], [0.41]], [0.11]],
        "initial_sat": 0.6,
        "one_update_sat": 0.61,
        "final_sat": 0.7,
    }


class TestAcceleratorResults(unittest.TestCase):
    def test_identical_results_pass_and_gradient_mismatch_is_retained(self) -> None:
        left, right = record(), record()
        self.assertEqual(compare_pair(left, right)["status"], "ok")
        right["initial_gradients"][0][0][0] += 0.01
        result = compare_pair(left, right)
        self.assertEqual(result["status"], "mismatch")
        self.assertFalse(result["fields"]["initial_gradients"]["passed"])
        self.assertGreater(result["fields"]["initial_gradients"]["max_abs_difference"], 0.009)

    def test_shape_nonfinite_missing_and_failed_results_cannot_pass(self) -> None:
        right = record()
        right["initial_parameters"] = [0.2, 0.4, 0.1]
        self.assertEqual(compare_pair(record(), right)["status"], "mismatch")
        right = record()
        right["final_sat"] = math.nan
        self.assertEqual(compare_pair(record(), right)["status"], "mismatch")
        right = record()
        del right["final_parameters"]
        self.assertEqual(compare_pair(record(), right)["status"], "mismatch")
        self.assertEqual(compare_pair(record(), {"status": "error"})["status"], "unavailable")

    def test_archive_preserves_failures_without_adjacent_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "run"
            prepare_output(output)
            (output / "result.json").write_text(json.dumps({"status": "error"}))
            (output / "worker.log").write_text("No Apple GPU is available\n")
            (root / "private.txt").write_text("must not be packaged")
            archive = make_archive(output)
            with zipfile.ZipFile(archive) as bundle:
                self.assertEqual(set(bundle.namelist()), {"run/result.json", "run/worker.log"})
                self.assertIn(b'"error"', bundle.read("run/result.json"))
            with self.assertRaises(FileExistsError):
                prepare_output(output)
            self.assertTrue((root / "private.txt").exists())

    def test_smoke_covers_both_backends_and_devices_without_large_jobs(self) -> None:
        jobs = matrix("smoke", ("torch", "tensorflow"), ("cpu", "gpu"), 1)
        self.assertEqual(len(jobs), 16)
        self.assertEqual({job["case"]["kind"] for job in jobs}, {"checks", "neural", "relations", "kb_facts"})
        self.assertEqual({job["device"] for job in jobs}, {"cpu", "gpu"})
        self.assertTrue(all(job["steps"] == 3 for job in jobs))
