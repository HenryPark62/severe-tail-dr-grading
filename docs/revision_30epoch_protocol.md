# Locked 30-Epoch Revision Protocol

## Purpose

Replace the undertrained three-epoch main comparison with a matched-budget
five-seed comparison. The primary candidate is direct severe-tail
regularization (`tail_only`); split EDO is retained as a component ablation.

## Fixed training protocol

- Seeds: 7, 42, 123, 2024, 2025.
- Backbone: ImageNet-pretrained ConvNeXt-Tiny.
- Views: 112, 168 and 224, each resized to 224 x 224 before the shared model.
- Optimizer: AdamW, learning rate 5e-5, weight decay 1e-3.
- Batch size: 16.
- Maximum epochs: 30.
- DataLoader workers: 0, to avoid the observed Windows worker failure.
- Checkpoint rule: earliest minimum MAE on the fixed APTOS internal validation split.
- No stochastic image augmentation, matching the original controlled protocol.

## Methods in the new main panel

- Mixed CE (`mixed_ce`).
- Direct severe-tail regularization (`tail_only`, tail weight 5).
- Split batch EDO (`edo_tail_split`, EDO weight 2 and tail weight 5).
- Balanced softmax (`balanced_softmax`).
- Weighted focal (`weighted_focal`, gamma 2 with the fixed APTOS class counts).

No method-specific hyperparameter search is performed in this revision run.

## External-data firewall

Messidor-2, IDRiD and DDR are evaluation-only datasets. They are not used for
gradient updates, epoch selection, early stopping, loss-weight selection or
method selection. Each external evaluation occurs only after the internally
selected checkpoint has been loaded. Checkpoint and dataset-label CSV hashes
are recorded for the fixed-checkpoint evaluations.

## Execution order and outputs

1. Evaluate the 15 already trained CE, tail-only and split-EDO checkpoints:
   `experiments/revision_30epoch_external_v1`.
2. Train and externally evaluate balanced softmax and weighted focal:
   `experiments/revision_30epoch_baselines_v1`.
3. Launcher logs:
   `experiments/revision_30epoch_pipeline_v1`.
4. A separate smoke test is retained at
   `experiments/revision_external_smoke_seed7_ce` and is not included in the
   final aggregation.

All final comparisons must use the five fixed seeds and the selected checkpoint
for every method. Existing three-epoch results remain provenance-preserving
legacy results and may only be reported as a supplementary convergence contrast.

## Manuscript update gate

Do not replace manuscript tables piecemeal. Update the title, abstract, methods,
results, figures, discussion and conclusion only after all 25 method-seed
summaries are complete and the five-seed paired analysis has been checked.
