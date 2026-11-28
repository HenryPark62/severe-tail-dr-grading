import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from scripts.analyze_reviewer_revision import hierarchical_bootstrap, metrics_from_arrays, exact_sign_flip
from scripts.reviewer_revision_pipeline import immutable_json
from scripts.audit_dr_dataset_provenance import audit_entry
from scripts.run_phase0_aptos import RunConfig, make_manifest_external_loaders
from src.rmor_losses import squared_emd_loss


class ReviewerRevisionTests(unittest.TestCase):
    def test_nonfinite_sign_flip_is_not_significant(self):
        self.assertTrue(np.isnan(exact_sign_flip(np.array([0.1, np.nan]))))

    def test_fractional_grades_rejected(self):
        with self.assertRaises(ValueError):
            metrics_from_arrays(np.array([1.5]), np.array([1]), 2)

    def test_lock_cannot_be_replaced(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lock.json"
            immutable_json(path, {"coefficient": 1})
            immutable_json(path, {"coefficient": 1})
            with self.assertRaises(ValueError):
                immutable_json(path, {"coefficient": 2})

    def test_bootstrap_point_is_mean_seed_qwk(self):
        labels = np.array([0, 0, 1, 2, 4])
        pred = np.array([[[0, 0, 1, 2, 4], [4, 4, 4, 4, 4]]])
        names, point, _ = hierarchical_bootstrap(labels, pred, 3, 7, 2)
        expected = np.mean([metrics_from_arrays(labels, row, 2)["qwk"] for row in pred[0]])
        self.assertAlmostEqual(point[0, names.index("qwk")], expected)

    def test_squared_emd_is_zero_for_exact_one_hot_prediction(self):
        logits = torch.full((2, 5), -100.0)
        logits[0, 1] = 100.0
        logits[1, 4] = 100.0
        loss = squared_emd_loss([logits], torch.tensor([1, 4]))
        self.assertAlmostEqual(float(loss), 0.0, places=7)

    def test_directional_and_referral_metrics(self):
        labels = np.array([0, 4, 1, 3])
        predictions = np.array([2, 1, 0, 4])
        metrics = metrics_from_arrays(labels, predictions, referral_threshold=2)
        self.assertEqual(metrics["actual_severe"], 0.5)
        self.assertEqual(metrics["severe_undergrade"], 0.25)
        self.assertEqual(metrics["severe_overgrade"], 0.25)
        self.assertEqual(metrics["referral_sensitivity"], 0.5)
        self.assertEqual(metrics["referral_specificity"], 0.5)

    def test_hierarchical_bootstrap_preserves_paired_zero_delta(self):
        labels = np.arange(20) % 5
        base = np.stack([(labels + shift) % 5 for shift in (0, 1, 0)])
        predictions = np.stack([base, base])
        _, point, samples = hierarchical_bootstrap(
            labels, predictions, n=30, random_seed=7, referral_threshold=2
        )
        np.testing.assert_allclose(point[0], point[1])
        np.testing.assert_allclose(samples[:, 0], samples[:, 1], equal_nan=True)

    def test_confirmatory_manifest_must_be_explicitly_unseen(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "images").mkdir()
            (root / "labels.csv").write_text("id_code,diagnosis\na,0\n", encoding="utf-8")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"datasets": [{
                "name": "fresh", "role": "confirmatory", "previously_seen": True,
                "csv": str(root / "labels.csv"), "image_dir": str(root / "images")
            }]}), encoding="utf-8")
            cfg = RunConfig(
                seed=1, data_root=root, output_dir=root / "out", image_size=8,
                resolutions=(8,), max_train=None, max_val=None, batch_size=1,
                epochs=1, lr=1e-3, lambda_reg=1, lambda_by_method={}, tail_lambda=1,
                num_workers=0, backbone="compact", pretrained=False,
                freeze_backbone=False, save_predictions=False,
                external_manifest=manifest,
            )
            with self.assertRaises(ValueError):
                make_manifest_external_loaders(cfg)

    def test_provenance_placeholders_fail_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images = root / "images"
            images.mkdir()
            (images / "a.png").write_bytes(b"image")
            labels = root / "labels.csv"
            labels.write_text("id_code,diagnosis\na,0\n", encoding="utf-8")
            entry = {
                "name": "test", "role": "exploratory", "csv": str(labels),
                "image_dir": str(images), "append_ext": ".png",
                "source_url": "https://example.com", "citation": "Document exact source",
                "license": "known", "download_date": "2026-01-01",
                "label_provenance": "known", "exclusion_rule": "none",
            }
            result, _ = audit_entry(entry, root, root / "manifest.json", False)
            self.assertEqual(result["status"], "FAIL")
            self.assertIn("citation", result["issues"][0])


if __name__ == "__main__":
    unittest.main()
