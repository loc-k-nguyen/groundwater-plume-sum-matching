import unittest

import numpy as np

from plume_audit.demo import synthetic_pair
from plume_audit.evaluation import EPSILON, decode_log10, evaluate_frame
from plume_audit.replay import run_replay


class EvaluationRegressionTests(unittest.TestCase):
    def setUp(self):
        self.target, self.cached = synthetic_pair()

    def test_identity_scale_removes_the_archived_floor_artifact(self):
        raw_sum = decode_log10(self.cached).sum()
        report = evaluate_frame(self.target, self.cached, supplied_sum=raw_sum, cached_log_diagnostic=True)
        self.assertEqual(report["scale"], 1.0)
        self.assertEqual(report["delta_log_ssim"], 0.0)
        self.assertEqual(report["delta_iou"], 0.0)
        self.assertGreater(abs(report["raw_log_ssim"] - report["raw_cached_log_ssim_diagnostic"]), 0.01)

    def test_synthetic_scale_matches_sum_and_worsens_overlap(self):
        report = evaluate_frame(self.target, self.cached)
        self.assertAlmostEqual(report["corrected_sum"], report["supplied_sum"], places=10)
        self.assertGreater(report["delta_log_ssim"], 0.0)
        self.assertLess(report["delta_iou"], 0.0)
        self.assertEqual(report["threshold_crossings"]["gained_false_positive"], 240)
        self.assertAlmostEqual(sum(report["log_ssim_components"].values()), report["delta_log_ssim"], places=5)

    def test_all_zero_prediction_is_infeasible_for_a_positive_total(self):
        report = evaluate_frame(self.target, np.full_like(self.cached, -22.0))
        self.assertEqual(report["status"], "infeasible_zero_prediction_sum")
        self.assertEqual(report["raw_sum"], 0.0)
        self.assertIsNone(report["corrected_sum"])
        self.assertIsNone(report["delta_iou"])
        self.assertIsNone(report["delta_log_ssim"])

    def test_empty_masks_leave_iou_undefined(self):
        target = np.zeros((8, 8))
        cached = np.full((8, 8), np.log10(EPSILON))
        report = evaluate_frame(target, cached)
        self.assertEqual(report["corrected_sum"], 0.0)
        self.assertIsNone(report["corrected_iou"])
        self.assertIsNone(report["corrected_log_ssim"])

    def test_replay_keeps_all_75_summaries(self):
        rows = run_replay()
        self.assertEqual(len(rows), 75)
        ssim = next(r for r in rows if (r["analysis"], r["configuration"], r["endpoint"]) ==
                    ("oracle", "FNO-TC", "delta_ssim"))
        self.assertAlmostEqual(ssim["mean"], 0.0026662203082481904, places=12)
        self.assertAlmostEqual(ssim["holm_p"], 0.009765625, places=12)


if __name__ == "__main__":
    unittest.main()
