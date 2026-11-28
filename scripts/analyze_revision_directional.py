"""Post-hoc directional audit of the existing five-seed main panel."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy import stats

from analyze_revision_30epoch_main import SEEDS, METHODS, DATASETS, prediction_path
from analyze_reviewer_revision import metrics_from_arrays, exact_sign_flip

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/revision_directional_analysis"


def main():
    rows, grades, confusion, audit = [], [], [], []
    for dataset in DATASETS:
        reference = None
        for method in METHODS:
            for seed in SEEDS:
                path = prediction_path(seed, method, dataset)
                frame = pd.read_csv(path, dtype={"image_id": str}).sort_values("image_id")
                if frame.image_id.isna().any() or frame.image_id.duplicated().any():
                    raise ValueError(f"invalid IDs: {path}")
                alignment = list(zip(frame.image_id, frame.label))
                if reference is None:
                    reference = alignment
                if alignment != reference:
                    raise ValueError(f"unpaired images/labels: {path}")
                p = frame[[f"prob_{i}" for i in range(5)]].to_numpy(float)
                if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1, atol=1e-5):
                    raise ValueError(f"invalid probabilities: {path}")
                if not np.array_equal(p.argmax(1), frame.prediction):
                    raise ValueError(f"argmax mismatch: {path}")
                y, pred = frame.label.to_numpy(), frame.prediction.to_numpy()
                metrics = metrics_from_arrays(y, pred, 2)
                key = dict(dataset=dataset, method=method, seed=seed)
                rows.append({**key, **metrics})
                error = pred - y
                for grade in range(5):
                    mask = y == grade
                    grades.append({**key, "grade": grade, "count": int(mask.sum()),
                                   "recall": float((pred[mask] == grade).mean()),
                                   "severe_undergrade": float((error[mask] <= -2).mean()),
                                   "severe_overgrade": float((error[mask] >= 2).mean()),
                                   "severe_contribution": float((mask & (abs(error) >= 2)).mean())})
                    for predicted_grade in range(5):
                        confusion.append({**key, "true_grade": grade, "predicted_grade": predicted_grade,
                                          "count": int((mask & (pred == predicted_grade)).sum())})
                audit.append({**key, "rows": len(frame), "path": str(path.relative_to(ROOT)),
                              "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    seeds = pd.DataFrame(rows)
    paired = []
    for dataset in DATASETS:
        block = seeds[seeds.dataset == dataset]
        tail = block[block.method == "tail_only"].set_index("seed").loc[list(SEEDS)]
        for comparator in METHODS:
            if comparator == "tail_only":
                continue
            other = block[block.method == comparator].set_index("seed").loc[list(SEEDS)]
            for metric in seeds.columns[3:]:
                delta = (tail[metric] - other[metric]).to_numpy(float)
                half = stats.t.ppf(.975, len(delta)-1) * delta.std(ddof=1) / np.sqrt(len(delta))
                paired.append(dict(dataset=dataset, comparator=comparator, metric=metric,
                                   mean_delta=delta.mean(), ci_low=delta.mean()-half,
                                   ci_high=delta.mean()+half, sign_flip_p=exact_sign_flip(delta)))
    OUT.mkdir(parents=True, exist_ok=True)
    seeds.to_csv(OUT / "seed_metrics.csv", index=False)
    seeds.groupby(["dataset", "method"]).agg({c: ["mean", "std"] for c in seeds.columns[3:]}).to_csv(OUT / "method_summary.csv")
    pd.DataFrame(paired).to_csv(OUT / "paired_seed_intervals.csv", index=False)
    pd.DataFrame(grades).to_csv(OUT / "grade_metrics.csv", index=False)
    pd.DataFrame(confusion).to_csv(OUT / "confusion_counts.csv", index=False)
    pd.DataFrame(audit).to_csv(OUT / "prediction_audit.csv", index=False)
    (OUT / "metadata.json").write_text(json.dumps({
        "design": "post-hoc analysis, not preregistered",
        "referral_rule": "argmax grade >= 2; grade-based proxy, not clinical utility",
        "severe_rule": "absolute grade error >= 2",
        "inference": "paired training-seed t intervals and exact sign-flip; unadjusted exploratory comparisons",
        "limitations": "patient independence unverified; historical external exposure unchanged",
        "files_validated": len(audit),
    }, indent=2), encoding="utf-8")
    print(f"Validated {len(audit)} prediction files; wrote {OUT}")


if __name__ == "__main__":
    main()
