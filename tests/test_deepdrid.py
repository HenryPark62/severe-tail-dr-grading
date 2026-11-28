import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_deepdrid as analysis  # noqa: E402
import build_deepdrid_labels as builder  # noqa: E402


COLUMNS = ["patient_id", "image_id", "image_path", "Overall quality", "left_eye_DR_Level",
           "right_eye_DR_Level", "patient_DR_Level", "Clarity", "Field definition", "Artifact"]


def write_set(images: Path, folder: str, rows: list[tuple[str, str, str, str]]) -> None:
    (images / folder).mkdir(parents=True)
    with (images / folder / f"{folder}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for image_id, left, right, quality in rows:
            patient = image_id.split("_")[0]
            image = images / folder / "Images" / patient / f"{image_id}.jpg"
            image.parent.mkdir(parents=True, exist_ok=True)
            image.write_bytes(b"jpg")
            writer.writerow({"patient_id": patient, "image_id": image_id,
                             "image_path": f"\\{folder}\\{patient}\\{image_id}.jpg",
                             "Overall quality": quality, "left_eye_DR_Level": left,
                             "right_eye_DR_Level": right, "patient_DR_Level": "", "Clarity": "",
                             "Field definition": "", "Artifact": ""})


class DeepDRiDLabelTests(unittest.TestCase):
    def test_filled_eye_column_gives_the_grade(self):
        with tempfile.TemporaryDirectory() as tmp:
            images = Path(tmp)
            write_set(images, "train", [("1_l1", "2", "", "1"), ("1_r1", "", "0", "0"),
                                        ("2_l3", "", "4", "1")])
            rows = builder.read_set(images, "A", "train", 3)
        self.assertEqual([r["diagnosis"] for r in rows], [2, 0, 4])
        self.assertEqual([r["eye_suffix_mismatch"] for r in rows], [0, 0, 1])
        self.assertEqual([r["patient"] for r in rows], ["A:1", "A:1", "A:2"])
        self.assertEqual(rows[0]["id_code"], "train/Images/1/1_l1")

    def test_both_or_no_eye_grade_fails(self):
        for left, right in (("1", "1"), ("", "")):
            with tempfile.TemporaryDirectory() as tmp:
                images = Path(tmp)
                write_set(images, "train", [("1_l1", left, right, "1")])
                with self.assertRaises(ValueError):
                    builder.read_set(images, "A", "train", 1)

    def test_ungradable_images_are_excluded_and_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            images = Path(tmp)
            write_set(images, "train", [("1_l1", "5", "", "0"), ("1_r1", "", "3", "1")])
            rows = builder.read_set(images, "A", "train", 2)
            record = builder.write(rows, images, images / "out.csv")
            with (images / "out.csv").open(newline="", encoding="utf-8") as handle:
                kept = list(csv.DictReader(handle))
        self.assertEqual([r["id_code"] for r in kept], ["train/Images/1/1_r1"])
        self.assertEqual(record["by_set"]["A"]["ungradable_excluded"], 1)

    def test_grade_outside_range_fails(self):
        with self.assertRaises(ValueError):
            builder.grade("6", "x")


def fake_frame(labels: np.ndarray, predictions: np.ndarray, patients: np.ndarray) -> pd.DataFrame:
    probs = np.full((len(labels), 5), 0.01)
    probs[np.arange(len(labels)), predictions] = 0.96
    frame = pd.DataFrame({f"prob_{k}": probs[:, k] for k in range(5)})
    frame["label"], frame["prediction"] = labels, predictions
    frame["patient"], frame["overall_quality"] = patients, 1
    return frame


class DeepDRiDAnalysisTests(unittest.TestCase):
    def test_patient_weights_are_shared_within_patient(self):
        patients = np.array(["A:1"] * 4 + ["A:2"] * 4 + ["B:1"] * 4)
        weights = analysis.patient_weights(patients, 50, 0)
        self.assertEqual(weights.shape, (50, 12))
        np.testing.assert_array_equal(weights[:, 0], weights[:, 3])
        np.testing.assert_array_equal(weights.sum(axis=1), np.full(50, 12.0))

    def test_holm_verdicts(self):
        rng = np.random.default_rng(0)
        samples = {"H1": rng.normal(-1, 0.1, 2000), "H2": rng.normal(1, 0.1, 2000),
                   "H3": rng.normal(0, 0.1, 2000)}
        rows = [{"id": k, "boot_p": analysis.bootstrap_p(v)} for k, v in samples.items()]
        verdicts = {r["id"]: r["verdict"] for r in analysis.holm(rows, samples)}
        self.assertEqual(verdicts, {"H1": "confirmed", "H2": "reversal", "H3": "not confirmed"})

    # Code release: the H3/H4 comparators are read from the tuning-stage output, which is not distributed.
    @unittest.skipUnless(analysis.SELECTION.is_file(), "needs experiments/revision_tuning_v2/selection.json")
    def test_hypotheses_on_synthetic_predictions(self):
        rng = np.random.default_rng(1)
        n = 200
        labels = rng.integers(0, 5, n)
        patients = np.repeat([f"A:{i}" for i in range(n // 4)], 4)
        far = np.where(labels >= 2, labels - 2, labels + 2)
        comparators = [h["comparator"] for h in analysis.hypotheses()]
        cache = {}
        for model in {analysis.TG, *comparators}:
            seeds = {}
            for seed in analysis.SEEDS:
                wrong = rng.random(n) < (0.02 if model == analysis.TG else 0.3)
                seeds[seed] = fake_frame(labels, np.where(wrong, far, labels), patients)
            cache[(model, "deepdrid")] = seeds
        pooled = {"deepdrid": {m: analysis.Pooled(s) for (m, _), s in cache.items()}}
        weights = {"deepdrid": analysis.patient_weights(patients, 500, 0)}
        table = analysis.run_hypotheses(cache, pooled, weights, "primary", adjust=True)
        self.assertEqual(list(table.verdict), ["confirmed"] * 4)
        self.assertTrue((table.seed_high < 0).all())

    def test_secondary_tables_on_synthetic_predictions(self):
        rng = np.random.default_rng(2)
        n = 120
        labels = rng.integers(0, 5, n)
        patients = np.repeat([f"B:{i}" for i in range(n // 4)], 4)
        far = np.where(labels >= 2, labels - 2, labels + 2)
        error_rates = {analysis.TG: 0.05, "CE": 0.2, f"{analysis.TG} + augmentation": 0.05,
                       "CE + augmentation": 0.1, f"{analysis.TG} (lambda 2)": 0.06,
                       f"{analysis.TG} (lambda 2) [latest]": 0.06}
        cache = {}
        for model, rate in error_rates.items():
            cache[(model, "deepdrid")] = {
                seed: fake_frame(labels, np.where(rng.random(n) < rate, far, labels), patients)
                for seed in analysis.SEEDS}
        pooled = {"deepdrid": {m: analysis.Pooled(s) for (m, _), s in cache.items()}}
        weights = {"deepdrid": analysis.patient_weights(patients, 300, 0)}
        augmentation = analysis.augmentation_contrasts(cache, pooled, weights)
        interaction = augmentation.loc[augmentation.contrast.str.startswith("interaction")]
        self.assertEqual(len(interaction), 3)
        # TG gains nothing from augmentation while CE halves its errors: positive interaction in e.
        self.assertGreater(float(interaction.loc[interaction.metric == "severe2", "point"].iloc[0]), 0)
        rule = analysis.checkpoint_rule(cache, pooled, weights)
        self.assertEqual(set(rule.model), {f"{analysis.TG} (lambda 2)"})
        summary = analysis.model_summary(cache)
        self.assertEqual(list(analysis.lambda_curve(summary)["lambda"]), [0, 2, 5])


if __name__ == "__main__":
    unittest.main()
