"""CPU smoke tests on synthetic tensors (added for the code release; no data, no GPU).

Run from the release root: python -m unittest discover -s tests -v
"""

import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from scripts.run_phase0_aptos import RunConfig, compute_loss  # noqa: E402
from src.rmor_losses import (  # noqa: E402
    corn_class_log_probs,
    high_resolution_missed_referral_loss,
    high_resolution_severe_tail_loss,
    mixed_resolution_ce,
)
import analyze_detilting  # noqa: E402
import generate_theory_figure as theory  # noqa: E402

# Losses of the paper: main panel, ordinal comparators, referral cost (CDW-CE alpha and the squared-CDF
# coefficient are passed as lambda_reg, as in the experiment commands).
PAPER_METHODS = ("mixed_ce", "tail_only", "edo_tail_split", "balanced_softmax", "weighted_focal",
                 "corn", "cdw_ce_alpha", "ce_squared_emd", "tail_referral")
CFG = RunConfig(seed=0, data_root=Path("data"), output_dir=Path("out"), image_size=224,
                resolutions=(112, 168, 224), max_train=None, max_val=None, batch_size=8, epochs=1,
                lr=5e-5, lambda_reg=1.0, lambda_by_method={}, tail_lambda=5.0, num_workers=0,
                backbone="convnext_tiny", pretrained=False, freeze_backbone=False, save_predictions=False)


def synthetic(views=3, batch=16, seed=0):
    gen = torch.Generator().manual_seed(seed)
    logits = [torch.randn(batch, 5, generator=gen, requires_grad=True) for _ in range(views)]
    targets = torch.arange(batch) % 5
    return logits, targets


class LossSmoke(unittest.TestCase):
    def test_every_paper_loss_is_finite_and_differentiable(self):
        for method in PAPER_METHODS:
            with self.subTest(method=method):
                logits, targets = synthetic()
                loss = compute_loss(method, logits, targets, CFG)
                self.assertEqual(loss.dim(), 0)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                grads = [g.grad for g in logits if g.grad is not None]
                self.assertTrue(grads and all(torch.isfinite(g).all() for g in grads))

    def test_single_resolution_losses(self):
        for method in ("mixed_ce", "tail_only"):
            logits, targets = synthetic(views=1)
            self.assertTrue(torch.isfinite(compute_loss(method, logits, targets, replace(CFG, resolutions=(224,)))))

    def test_tail_guard_definition(self):
        logits, targets = synthetic()
        probs = logits[-1].softmax(dim=1)
        far = (torch.arange(5)[None, :] - targets[:, None]).abs() >= 2
        expected_tail = (probs * far).sum(dim=1).mean()
        tail = high_resolution_severe_tail_loss(logits, targets)
        self.assertTrue(torch.allclose(tail, expected_tail, atol=1e-6))
        ce = torch.stack([F.cross_entropy(z, targets) for z in logits]).mean()
        self.assertTrue(torch.allclose(mixed_resolution_ce(logits, targets), ce, atol=1e-6))
        total = compute_loss("tail_only", logits, targets, CFG)
        self.assertTrue(torch.allclose(total, ce + 5.0 * expected_tail, atol=1e-5))

    def test_referral_term(self):
        logits, targets = synthetic()
        below = logits[-1].softmax(dim=1)[:, :2].sum(dim=1)
        expected = (below * (targets >= 2)).mean()
        self.assertTrue(torch.allclose(high_resolution_missed_referral_loss(logits, targets), expected, atol=1e-6))

    def test_corn_probabilities(self):
        logits, _ = synthetic(views=1)
        probs = corn_class_log_probs(logits[0]).exp()
        self.assertTrue(torch.allclose(probs.sum(dim=1), torch.ones(len(probs)), atol=1e-5))
        self.assertTrue((probs >= 0).all())


class TheorySmoke(unittest.TestCase):
    def test_population_optimum_and_exact_detilting(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            eta = rng.dirichlet(np.ones(5))
            lam = float(rng.choice([1.0, 5.0, 15.0]))
            p, a = theory.tail_optimum(eta, lam)
            self.assertAlmostEqual(p.sum(), 1.0, places=9)
            self.assertLessEqual(a @ p, a @ eta + 1e-12)  # the tilt never raises the severe tail
            objective = lambda q: -eta @ np.log(q) + lam * a @ q  # noqa: E731
            for _ in range(5):  # p is the minimum over the simplex
                q = np.clip(p + 1e-3 * rng.normal(size=5), 1e-9, None)
                self.assertLessEqual(objective(p), objective(q / q.sum()) + 1e-12)
            recovered, defined = analyze_detilting.detilt(p[None, :], lam)
            if defined[0]:  # Theorem (identifiability): the inverse returns the posterior
                self.assertTrue(np.allclose(recovered[0], eta, atol=1e-8))


if __name__ == "__main__":
    unittest.main()
