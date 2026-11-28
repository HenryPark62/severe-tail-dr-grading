# Reviewer Revision Protocol v2

This protocol addresses the six reviewer-level limitations without mixing the
historical exploratory results with a new confirmatory claim.

## Design

1. Hyperparameters are selected from APTOS internal validation only. Tuning
   commands contain no external dataset arguments.
2. The matched panel includes squared EMD and CDW-CE ordinal baselines in
   addition to CE, balanced softmax, weighted focal, and Tail-guarded.
3. Three tuning seeds and ten disjoint confirmation seeds are used.
4. Inference includes seed-level paired intervals and a paired hierarchical
   bootstrap that resamples both training seeds and image IDs.
5. Dataset CSVs, image inventories, label ranges, duplicate IDs, split overlap,
   checksums, and provenance metadata are audited.
6. Evaluation reports severe undergrading, severe overgrading, and referable-DR
   sensitivity, specificity, PPV, NPV, and balanced accuracy at grade 2.

Messidor-2, IDRiD, and DDR are tagged `exploratory_external` because their
results were visible during earlier development. A new dataset is treated as
confirmatory only when its manifest explicitly sets `previously_seen` to
`false`.

## Experiment Volume

- APTOS-only tuning: 27 runs
- Locked confirmation: 60 runs
- Total: 87 ConvNeXt-Tiny runs, each with 30 epochs

Completed runs are skipped. A non-empty incomplete run directory triggers an
error and must be audited rather than silently overwritten.

## Commands

```powershell
python scripts\reviewer_revision_pipeline.py plan

python scripts\audit_dr_dataset_provenance.py `
  --data-root "C:\path\to\data" `
  --output-dir experiments\reviewer_revision_v2\provenance `
  --strict

python scripts\reviewer_revision_pipeline.py tune `
  --data-root "C:\path\to\data" --execute

python scripts\reviewer_revision_pipeline.py select `
  --data-root "C:\path\to\data"

python scripts\reviewer_revision_pipeline.py confirm `
  --data-root "C:\path\to\data" `
  --confirmatory-manifest configs\confirmatory_datasets.json `
  --execute

python scripts\analyze_reviewer_revision.py `
  --confirmatory-manifest configs\confirmatory_datasets.json
```

Use `configs/confirmatory_datasets.example.json` as the schema for a genuinely
untouched external dataset. Do not relabel a historically inspected dataset as
confirmatory.

## Locked Selection Rule

For Tail-guarded and squared EMD separately, retain candidates whose mean APTOS
validation MAE is within 0.01 of the CE mean. Select the retained candidate
with the lowest severe-tail risk, breaking ties by MAE, QWK, and then the
smaller coefficient. If no candidate satisfies the MAE margin, select the
minimum-MAE candidate. The resulting coefficients and configuration hash are
written to `locked_protocol.json` before any external evaluation.

## Current Provenance Blockers

The structural audit found no missing images, duplicate IDs, out-of-range
labels, or APTOS train-validation ID overlap. Submission metadata still needs
real download dates and license records, and the exact source of the
Messidor-2 five-grade labels and four-image difference must be documented.
