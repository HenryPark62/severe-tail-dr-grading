# Ordinal-loss comparator experiment (locked 2026-10-20)

Purpose: compare the tail guard with published ordinal losses under the same
backbone, data, seeds, and checkpoint rule, so that an advantage over prior
methods can be measured on metrics those papers do not report (severe-error
rate, MAE).

## Scope decision

The approved plan was four comparators (CORAL, CORN, CDW-CE, SORD; 28 runs).
After review, two were dropped as redundant:

- CORAL: superseded by CORN from the same group (rank-consistent binary
  decomposition without the shared-weight constraint). One method from this
  family is enough.
- SORD: distance-based soft labels act on the whole predicted distribution,
  the same family as the CE + squared-CDF comparator already in the paper.

Kept:

| Family | Method | Status |
|---|---|---|
| Rank decomposition | CORN (Shi, Cao, Raschka 2023) | new, 5 runs |
| Distance-weighted CE | CDW-CE (Polat et al., ESWA 2025) | new, 4 tuning + 5 runs |
| CDF / Earth mover | CE + squared-CDF | done (revision_ordinal_limited5) |

Total: 14 new runs. Polat et al. compare CDW-CE against CORN, so this pair also
matches how the CDW-CE paper positions itself.

## Fixed training protocol

Identical to the main panel: ImageNet-pretrained ConvNeXt-Tiny, three views
(112/168/224, all fed at 224), batch 16, 30 epochs, AdamW lr 5e-5, weight decay
1e-3, num_workers 0, checkpoint = earliest minimum APTOS validation MAE.
Each loss is applied to every view and averaged, as for the other comparators.

## Methods

- CDW-CE: `-sum_{i != y} log(1 - p_i) * |i - y|^alpha`, used alone (no CE term),
  as in the original paper. Method name `cdw_ce_alpha`, alpha passed through
  `--lambda-reg`.
- CORN: conditional binary tasks P(y > k | y > k-1) on the first four outputs
  (the fifth output is unused and receives no gradient). Class probabilities
  are P(y = k) = P(y > k-1) - P(y > k).

## Tuning (CDW-CE only)

- alpha in {1, 2, 3, 5}; one tuning seed (101), APTOS validation only, as for
  the squared-CDF coefficient.
- Selection: lowest APTOS validation MAE at the selected checkpoint; ties go to
  the smaller alpha.
- CORN has no loss hyperparameter.

## Evaluation

- Seeds 7, 42, 123, 2024, 2025.
- External: Messidor-2, IDRiD official 516 (`idrid_official`), DDR. External
  data are never used for tuning or checkpoint selection.
- Decision rule for every method, including CORN: argmax of the class
  probabilities. CORN's native rank decoding (count of P(y > k) > 0.5) is
  reported as a secondary sensitivity analysis.
- Primary metrics: actual severe-error rate (|error| >= 2) and MAE.
  Secondary: QWK, label-conditioned severe-tail risk, calibration.
- Results are reported as obtained, whether favorable or not.

## Execution

`python scripts/run_ordinal_comparators.py --execute` runs at most two jobs at
once. CDW-CE confirmation runs start only after all four tuning runs finish and
the selection is written to `selection.json`.
Outputs: `experiments/revision_ordinal_comparators_v1/`.
