import argparse
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from scripts.run_phase0_aptos import (
    AptosMultiResolutionDataset,
    RunConfig,
    compute_loss,
    make_loaders,
    make_train_augment,
    minimum_flags,
)

from src.rmor_losses import high_resolution_missed_referral_loss

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_advisor_experiments as runner  # noqa: E402


RESOLUTIONS = (16, 24, 32)


def write_aptos(root: Path, n: int = 4) -> None:
    aptos = root / "APTOS"
    for split, folder in [("train_1.csv", "train_images"), ("valid.csv", "val_images")]:
        (aptos / folder).mkdir(parents=True)
        lines = ["id_code,diagnosis"]
        for i in range(n):
            # Asymmetric image so flips and rotations change the pixels.
            array = np.zeros((40, 40, 3), dtype=np.uint8)
            array[:10, :25] = 200 + i
            array[30:, 35:, 1] = 120
            Image.fromarray(array).save(aptos / folder / f"img{i}.png")
            lines.append(f"img{i},{i % 5}")
        (aptos / split).write_text("\n".join(lines) + "\n", encoding="utf-8")


def config(root: Path, augment: str) -> RunConfig:
    return RunConfig(
        seed=0, data_root=root, output_dir=root / "out", image_size=32,
        resolutions=RESOLUTIONS, max_train=None, max_val=None, batch_size=2,
        epochs=1, lr=1e-4, lambda_reg=0.25, lambda_by_method={}, tail_lambda=5.0,
        num_workers=0, backbone="compact", pretrained=False, freeze_backbone=False,
        save_predictions=False, train_augment=augment,
    )


class AugmentationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        write_aptos(self.root)
        self.csv = self.root / "APTOS" / "train_1.csv"
        self.images = self.root / "APTOS" / "train_images"

    def tearDown(self):
        self.tmp.cleanup()

    def dataset(self, augment):
        return AptosMultiResolutionDataset(self.csv, self.images, RESOLUTIONS, 32, augment=augment)

    def test_none_is_identity(self):
        self.assertIsNone(make_train_augment("none"))
        plain = AptosMultiResolutionDataset(self.csv, self.images, RESOLUTIONS, 32)
        self.assertTrue(torch.equal(plain[0][0], self.dataset(None)[0][0]))

    def test_unknown_name_is_rejected(self):
        with self.assertRaises(ValueError):
            make_train_augment("strong")

    def test_all_views_see_the_same_augmented_image(self):
        flip = transforms.RandomHorizontalFlip(p=1.0)
        views, _ = self.dataset(flip)[0]
        reference = Image.open(self.images / "img0.png").convert("RGB").transpose(Image.FLIP_LEFT_RIGHT)
        normalize = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        for index, resolution in enumerate(RESOLUTIONS):
            expected = transforms.Compose([
                transforms.Resize((resolution, resolution)),
                transforms.Resize((32, 32)),
                transforms.ToTensor(),
                normalize,
            ])(reference)
            self.assertTrue(torch.allclose(views[index], expected))

    def test_fundus_v1_is_deterministic_for_a_seed(self):
        data = self.dataset(make_train_augment("fundus_v1"))
        torch.manual_seed(7)
        first = torch.stack([data[i][0] for i in range(len(data))])
        torch.manual_seed(7)
        second = torch.stack([data[i][0] for i in range(len(data))])
        torch.manual_seed(8)
        third = torch.stack([data[i][0] for i in range(len(data))])
        self.assertTrue(torch.equal(first, second))
        self.assertFalse(torch.equal(first, third))

    def test_augmentation_only_on_training_loader(self):
        train, val = make_loaders(config(self.root, "fundus_v1"))
        self.assertIsNotNone(train.dataset.augment)
        self.assertIsNone(val.dataset.augment)
        train, val = make_loaders(config(self.root, "none"))
        self.assertIsNone(train.dataset.augment)


class MinimumFlagTests(unittest.TestCase):
    def test_flags(self):
        self.assertEqual(minimum_flags(0.2, float("inf")), (True, True))
        self.assertEqual(minimum_flags(0.2, 0.2), (False, True))
        self.assertEqual(minimum_flags(0.3, 0.2), (False, False))
        self.assertEqual(minimum_flags(0.1, 0.2), (True, True))

    def test_earliest_and_latest_epochs_on_a_history(self):
        best, earliest, latest = float("inf"), None, None
        for epoch, mae in enumerate([0.30, 0.20, 0.25, 0.20, 0.22], start=1):
            new, at = minimum_flags(mae, best)
            if new:
                best, earliest = mae, epoch
            if at:
                latest = epoch
        self.assertEqual((earliest, latest), (2, 4))


class RunnerPlanTests(unittest.TestCase):
    def setUp(self):
        self.args = argparse.Namespace(data_root=Path("data"), execute=False)
        self.cfg = {"training": {"backbone": "convnext_tiny", "pretrained": True, "image_size": 224,
                                 "resolutions": [112, 168, 224], "batch_size": 16, "epochs": 30,
                                 "learning_rate": 5e-05, "num_workers": 0,
                                 "checkpoint_selection": "internal_mae"}}

    def test_plan_counts_and_flags(self):
        c5 = runner.c5_plans(self.args, self.cfg)
        tuning = runner.tuning_plans(self.args, self.cfg)
        c14 = runner.c14_plans(self.args, self.cfg)
        self.assertEqual((len(c5), len(tuning), len(c14)), (10, 16, 10))
        outputs = [p["output"] for p in c5 + tuning + c14]
        self.assertEqual(len(outputs), len(set(outputs)))
        for plan in c5:
            self.assertIn("--external-datasets", plan["command"])
            self.assertIn(plan["command"][plan["command"].index("--tail-lambda") + 1], {"2.0", "10.0"})
        for plan in tuning:
            self.assertNotIn("--external-datasets", plan["command"])
            self.assertIn(plan["seed"], runner.TUNING_SEEDS)
            self.assertIn(plan["family"], {"squared_cdf", "cdw"})
        for plan in c14:
            self.assertEqual(plan["command"][plan["command"].index("--train-augment") + 1], "fundus_v1")
            self.assertEqual(plan["command"][plan["command"].index("--epochs") + 1], "30")

    def test_tuning_seeds_disjoint_from_confirmation_seeds(self):
        self.assertFalse(set(runner.TUNING_SEEDS) & set(runner.SEEDS))
        self.assertNotIn(101, runner.TUNING_SEEDS)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.saved = runner.FAMILIES
        self.args = argparse.Namespace(data_root=Path("data"), execute=False)
        families = {}
        for family, (method, flag, candidates, paper, _) in runner.FAMILIES.items():
            families[family] = (method, flag, candidates, paper, root / f"{family}_{{c}}" / "seed101")
        runner.FAMILIES = families
        self.root = root

    def tearDown(self):
        runner.FAMILIES = self.saved
        self.tmp.cleanup()

    def write(self, path: Path, mae: float) -> None:
        path.mkdir(parents=True, exist_ok=True)
        (path / "summary.csv").write_text(f"dataset,mae_high\naptos_valid,{mae}\n", encoding="utf-8")

    def build(self, mae_of):
        tuning = []
        for family in runner.TUNED_FAMILIES:
            _, _, candidates, _, seed101 = runner.FAMILIES[family]
            for value in candidates:
                self.write(Path(str(seed101).format(c=runner.coef_name(value))), mae_of(family, value, 101))
                for seed in runner.TUNING_SEEDS:
                    out = self.root / "new" / f"{family}_{value}" / f"seed{seed}"
                    self.write(out, mae_of(family, value, seed))
                    tuning.append(dict(family=family, coefficient=value, output=str(out)))
        return runner.select(tuning)

    def test_ties_go_to_smaller_and_paper_values_need_no_runs(self):
        paper = {f: runner.FAMILIES[f][3] for f in runner.TUNED_FAMILIES}
        selection = self.build(lambda f, v, s: 0.17 if v == paper[f] else 0.20)
        self.assertEqual({f: selection[f]["selected"] for f in paper}, paper)
        self.assertEqual(runner.conditional_plans(self.args, {"training": RUN_TRAINING}, selection), [])
        tie = self.build(lambda f, v, s: 0.18)
        self.assertEqual(tie["squared_cdf"]["selected"], 0.25)
        self.assertEqual(tie["cdw"]["selected"], 1.0)
        self.assertNotIn("tail", tie)

    def test_conditional_runs(self):
        def mae(f, v, s):
            if f == "squared_cdf":
                return 0.15 if v == 0.5 else 0.20      # changed: five runs
            return 0.15 if v == 1.0 else 0.20          # unchanged
        plans = runner.conditional_plans(self.args, {"training": RUN_TRAINING}, self.build(mae))
        self.assertEqual(len(plans), 5)
        self.assertTrue(all(p["method"] == "ce_squared_emd" for p in plans))
        cdw = runner.conditional_plans(
            self.args, {"training": RUN_TRAINING},
            self.build(lambda f, v, s: 0.15 if (f, v) in {("squared_cdf", 0.5), ("cdw", 3.0)} else 0.2))
        self.assertEqual(len(cdw), 10)
        self.assertEqual({p["method"] for p in cdw}, {"ce_squared_emd", "cdw_ce_alpha"})


class ReferralTests(unittest.TestCase):
    def setUp(self):
        self.args = argparse.Namespace(data_root=Path("data"), execute=False)
        self.cfg = {"training": RUN_TRAINING}

    def test_loss_is_expected_missed_referral_cost(self):
        probs = torch.tensor([[0.1, 0.2, 0.3, 0.2, 0.2],
                              [0.5, 0.3, 0.1, 0.05, 0.05],
                              [0.2, 0.2, 0.2, 0.2, 0.2]])
        logits = probs.log()
        targets = torch.tensor([3, 1, 2])
        # Only grades >= 2 count: 0.3 for the first image, 0.4 for the third.
        loss = high_resolution_missed_referral_loss([logits * 0, logits], targets)
        self.assertAlmostEqual(loss.item(), (0.3 + 0.4) / 3, places=6)

    def test_compute_loss_adds_both_terms(self):
        logits = [torch.randn(4, 5), torch.randn(4, 5)]
        targets = torch.tensor([0, 2, 3, 4])
        cfg = config(Path("."), "none")
        cfg = RunConfig(**{**cfg.__dict__, "lambda_reg": 2.0})
        expected = (compute_loss("tail_only", logits, targets, cfg)
                    + 2.0 * high_resolution_missed_referral_loss(logits, targets))
        self.assertTrue(torch.allclose(compute_loss("tail_referral", logits, targets, cfg), expected))

    def test_tuning_plans(self):
        plans = runner.referral_tuning_plans(self.args, self.cfg)
        self.assertEqual(len(plans), 9)
        self.assertEqual(len({p["output"] for p in plans}), 9)
        for plan in plans:
            command = plan["command"]
            self.assertNotIn("--external-datasets", command)
            self.assertEqual(command[command.index("--tail-lambda") + 1], "5.0")
            self.assertEqual(float(command[command.index("--lambda-reg") + 1]), plan["coefficient"])
            self.assertEqual(plan["method"], "tail_referral")
        self.assertFalse(set(runner.REFERRAL_TUNING_SEEDS) & set(runner.SEEDS))

    def test_selection_and_confirmation_plans(self):
        with tempfile.TemporaryDirectory() as tmp:
            saved = runner.OUT.copy()
            runner.OUT["referral_tuning"] = Path(tmp) / "tuning"
            runner.OUT["referral"] = Path(tmp) / "confirm"
            try:
                plans = runner.referral_tuning_plans(self.args, self.cfg)
                for plan in plans:
                    out = Path(plan["output"])
                    out.mkdir(parents=True)
                    mae = 0.17 if plan["coefficient"] == 2.0 else 0.18
                    (out / "summary.csv").write_text(f"dataset,mae_high\naptos_valid,{mae}\n",
                                                     encoding="utf-8")
                selection = runner.select_referral(plans)
                self.assertEqual(selection["referral"]["selected"], 2.0)
                runner.immutable_json(runner.OUT["referral_tuning"] / "selection.json", selection)
                confirm = runner.referral_plans(self.args, self.cfg)
                self.assertEqual(len(confirm), 5)
                for plan in confirm:
                    self.assertIn("--external-datasets", plan["command"])
                    self.assertEqual(plan["command"][plan["command"].index("--lambda-reg") + 1], "2.0")
            finally:
                runner.OUT.clear()
                runner.OUT.update(saved)


RUN_TRAINING = {"backbone": "convnext_tiny", "pretrained": True, "image_size": 224,
                "resolutions": [112, 168, 224], "batch_size": 16, "epochs": 30,
                "learning_rate": 5e-05, "num_workers": 0, "checkpoint_selection": "internal_mae"}


if __name__ == "__main__":
    unittest.main()
