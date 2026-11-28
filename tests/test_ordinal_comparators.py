import unittest
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F

from scripts.run_phase0_aptos import RunConfig, compute_loss
from src.rmor_losses import cdw_ce_loss, corn_class_log_probs, corn_loss


CFG = RunConfig(
    seed=0, data_root=Path("."), output_dir=Path("."), image_size=224,
    resolutions=(112, 168, 224), max_train=None, max_val=None, batch_size=4,
    epochs=1, lr=5e-5, lambda_reg=3.0, lambda_by_method={}, tail_lambda=5.0,
    num_workers=0, backbone="convnext_tiny", pretrained=False,
    freeze_backbone=False, save_predictions=False,
)


class CornTests(unittest.TestCase):
    def test_loss_matches_conditional_task_definition(self):
        torch.manual_seed(0)
        logits = torch.randn(6, 5)
        targets = torch.tensor([0, 1, 2, 3, 4, 2])
        total, count = 0.0, 0
        for task in range(4):
            for row, label in enumerate(targets.tolist()):
                if label >= task:
                    total += F.binary_cross_entropy_with_logits(
                        logits[row, task], torch.tensor(float(label > task))
                    ).item()
                    count += 1
        self.assertAlmostEqual(corn_loss([logits], targets).item(), total / count, places=5)

    def test_fifth_output_is_ignored(self):
        logits = torch.randn(3, 5, requires_grad=True)
        corn_loss([logits], torch.tensor([0, 2, 4])).backward()
        self.assertTrue(torch.all(logits.grad[:, 4] == 0))

    def test_implied_probabilities_match_survival(self):
        torch.manual_seed(1)
        logits = torch.randn(8, 5)
        probs = corn_class_log_probs(logits).softmax(dim=1)
        survival = torch.sigmoid(logits[:, :4]).cumprod(dim=1)
        self.assertTrue(torch.allclose(probs.sum(dim=1), torch.ones(8), atol=1e-6))
        for k in range(4):
            self.assertTrue(torch.allclose(probs[:, k + 1:].sum(dim=1), survival[:, k], atol=1e-5))

    def test_confident_correct_logits_give_correct_argmax(self):
        targets = torch.tensor([0, 1, 2, 3, 4])
        logits = torch.full((5, 5), -20.0)
        for row, label in enumerate(targets.tolist()):
            logits[row, :label] = 20.0
        self.assertTrue(torch.equal(corn_class_log_probs(logits).argmax(dim=1), targets))
        self.assertLess(corn_loss([logits], targets).item(), 1e-6)


class CdwAlphaTests(unittest.TestCase):
    def test_alpha_comes_from_lambda_reg(self):
        torch.manual_seed(2)
        logits = [torch.randn(4, 5) for _ in range(3)]
        targets = torch.tensor([0, 1, 3, 4])
        expected = cdw_ce_loss(logits, targets, alpha=3.0)
        self.assertAlmostEqual(compute_loss("cdw_ce_alpha", logits, targets, CFG).item(), expected.item(), places=6)
        changed = compute_loss("cdw_ce_alpha", logits, targets, replace(CFG, lambda_reg=1.0))
        self.assertNotAlmostEqual(changed.item(), expected.item(), places=4)

    def test_legacy_cdw_ce_keeps_alpha_one(self):
        logits = [torch.randn(4, 5)]
        targets = torch.tensor([0, 1, 3, 4])
        self.assertAlmostEqual(
            compute_loss("cdw_ce", logits, targets, CFG).item(),
            cdw_ce_loss(logits, targets, alpha=1.0).item(), places=6,
        )


if __name__ == "__main__":
    unittest.main()
