# Advisor-review experiments: protocol (final draft, 2026-10-27)

Covers advisor comments C5 (penalty-weight sensitivity), C16 (multi-seed
tuning of comparator coefficients), C14 (augmentation), symmetric tuning of
the tail-guard coefficient, and a confirmatory evaluation on an untouched
external dataset (DeepDRiD). Status: FINAL DRAFT; it becomes binding at the
lock step (Section 10). No run starts before the lock.

Principles:
1. A hypothesis generated on exploratory data is tested unchanged on new data.
2. Every loss coefficient is tuned by the same internal procedure.
3. The scope of each claim matches its unit of inference.

Every result defined here is reported as obtained, favorable or not. No run,
metric, dataset, or exclusion is added after results are seen, except the
conditional runs defined in Sections 4 and 5.

## 1. Fixed training configuration (all new runs)

ImageNet-pretrained ConvNeXt-Tiny; three views resized to 112/168/224 and fed
at 224; batch 16; 30 epochs; AdamW, lr 5e-5 (constant), weight decay 1e-3;
`num_workers=0`; every loss averaged over the three views. Identical to the
main panel.

Checkpoints: the earliest epoch with the minimum APTOS validation MAE
(primary) and, new for these runs, the latest epoch with that minimum
(`best_internal_mae_latest.pt`, secondary; advisor C15). Saving the second
checkpoint does not change training.

External sets for every confirmation run: Messidor-2, IDRiD official 516,
DDR, and DeepDRiD (Section 7). External data are never used for tuning,
checkpoint selection, or stopping. At most two training jobs run at once.

## 2. Prior information disclosed before any new run

These facts are known now and will be stated in the manuscript whatever the
new results show:
- lambda_tail = 5 came from a frozen-feature screen (seed 42, Split EDO
  objective) that also scored the external sets (manuscript Appendix B).
- Tail-only replaced Split EDO as the primary method after the 30-epoch
  external results were seen.
- An internal-only end-to-end screen exists (`experiments/reviewer_revision_v2/
  tuning`, seed 101, same configuration as Section 1): APTOS validation MAE
  0.1667 (CE), 0.1776 (lambda 1), 0.1667 (lambda 2), 0.1721 (lambda 5),
  0.1831 (lambda 10); T2 0.0374, 0.0394, 0.0371, 0.0307, 0.0294.

Consequence: Messidor-2, IDRiD, and DDR are exploratory for every claim;
DeepDRiD is the only confirmatory evidence.

## 3. C5: penalty-weight sensitivity sweep

Runs: `tail_only` with lambda 2 and 10, seeds 7, 42, 123, 2024, 2025
(10 runs). Existing runs supply lambda 0 (CE) and 5 for the same seeds.
Output: `experiments/revision_lambda_sweep_v1/`.

Role: a sensitivity curve over lambda in {0, 2, 5, 10}, not a selection
step. The main configuration stays lambda = 5 (principle 1). Differences in
internal MAE between lambda values are a few images out of 366, so the curve
and the trend tests carry the information.

Theory test (Theorem 1) on APTOS validation:

| Quantity | Predicted direction in lambda |
|---|---|
| T2 (label-conditioned severe tail) | decreasing |
| Validation NLL of the 224 output (CE part) | increasing |
| Fitted temperature tau (Section 8) | increasing |
| Adjacent share of predicted error mass | increasing |

Per seed: Spearman correlation between lambda and the quantity over the four
values. Report the five correlations, their mean, a one-sample t-test, and
the exact sign-flip p-value. A direction is called supported only if all five
correlations have the predicted sign (sign-flip p = 0.0625, the minimum
attainable); otherwise it is reported as not resolved.

External report: QWK, MAE, e, e3, T2, referral-boundary errors for every
lambda and dataset (mean +- SD); paired seed-level and image-cluster
bootstrap differences of lambda 2 and 10 against lambda 5 and against CE.

## 4. Symmetric coefficient tuning (C16 and tail guard)

One procedure for all three tuned losses:

Tuning seeds 101, 202, 303 are the tuning seeds registered in
`configs/reviewer_revision_v2.json`; only 101 was run before.

| Loss | Candidates | Seed 101 (existing, config verified) |
|---|---|---|
| Tail-guarded (`tail_only`) | lambda in {1, 2, 5, 10} | `reviewer_revision_v2/tuning/tail_lambda_*` |
| CE + squared-CDF | coefficient in {0.25, 0.5, 1, 2} | `reviewer_revision_v2/tuning/emd_lambda_*` |
| CDW-CE | alpha in {1, 2, 3, 5} | `revision_ordinal_comparators_v1/tuning/cdw_alpha_*` |

New tuning runs: seeds 202 and 303 for every candidate: 4 x 2 x 3 = 24 runs
(tail guard 8, comparators 16). APTOS only; no external evaluation.
Output: `experiments/revision_tuning_v2/`.

Selection: lowest mean APTOS validation MAE over seeds 101, 202, 303 at the
earliest-minimum checkpoint; ties go to the smaller coefficient.

Conditional confirmation runs (seeds 7, 42, 123, 2024, 2025, all external
sets):
- CE + squared-CDF: none if 2 is selected again; otherwise 5.
- CDW-CE: none if alpha 1 is selected again; otherwise 5.
- Tail-guarded: none if lambda 2, 5, or 10 is selected (C5 and main runs
  cover it); 5 if lambda 1 is selected.

Reporting: comparators use the newly selected coefficients in the main tables
(old ones in an appendix if they differ). The tail guard is reported at
lambda = 5 (main) and, if different, at its selected lambda as
"Tail-guarded (tuned)", which is the fair comparison with the tuned
comparators.

## 5. C14: effect of training augmentation

Runs: `mixed_ce` and `tail_only` (lambda 5) with augmentation, seeds 7, 42,
123, 2024, 2025 (10 runs). Output: `experiments/revision_augmentation_v1/`.

Augmentation `fundus_v1`, training images only, applied once per image before
the three views are formed: RandomHorizontalFlip(0.5), RandomVerticalFlip(0.5),
RandomRotation(+-15 degrees, black fill), ColorJitter(brightness 0.1,
contrast 0.1). No augmentation for validation or external images. Seeded
torch generator, `num_workers=0`.

Analysis: (1) augmented TG minus augmented CE, seed-level and bootstrap;
(2) interaction (TG_aug - CE_aug) - (TG - CE), paired by seed; (3)
augmentation effect within each loss, for context.

## 6. Order of execution

1. C5 sweep (10 runs).
2. Tuning block (24 runs), then selection written to `selection.json`.
3. Conditional confirmation runs (0, 5, 10, or 15).
4. C14 augmentation (10 runs).
5. DeepDRiD evaluation, once, after every checkpoint is final.
Each step is analysed and written into the manuscript before the next one
needs attention, so a stop at any point leaves completed results usable.

## 7. Confirmatory evaluation on DeepDRiD (no training)

Dataset: DeepDRiD regular fundus images (Patterns 2022,
doi:10.1016/j.patter.2022.100512; github.com/deepdrdoc/DeepDRiD,
CC-BY-SA-4.0); ICDR 0-4 grades per image, assigned per eye by two
ophthalmologists with senior adjudication; four images per patient (macula-
and disc-centred per eye); Shanghai screening programmes. Never used in this
project.

Primary analysis set: labelled Set-A (300 patients, 1,200 images) and Set-B
(100 patients, 400 images): 1,600 images, 400 patients. Set-C (400 images) is
a secondary set only if its labels are in the released files, decided from
the file list at download and recorded in the manifest. Label: per-image DR
grade (per-eye grade copied to both images of the eye if that is the only
form). Quality: all images in the primary analysis; images with overall
quality 0 excluded in a secondary analysis. Preprocessing: the loader and
transforms used for the other external sets.

Blinding: at download only file hashes, image counts, and CSV column names
are recorded. No label distribution, prediction, or metric is computed until
step 5 of Section 6.

Checkpoints: the 50 existing confirmation runs (main panel 25,
single-resolution 10, CE + squared-CDF 5, CORN 5, CDW-CE 5) and every new
confirmation run (C5 10, C14 10, conditional 0-15), earliest-minimum
checkpoint; new runs also at the latest-minimum checkpoint (secondary).

Primary hypotheses (family of four, Holm-adjusted, two-sided):
- H1: e(Tail-guarded, lambda 5) < e(CE)
- H2: MAE(Tail-guarded, lambda 5) < MAE(CE)
- H3: e(Tail-guarded, lambda 5) < e(CDW-CE, final alpha)
- H4: e(Tail-guarded, lambda 5) < e(CE + squared-CDF, final coefficient)

Primary inference: paired patient-cluster bootstrap (2,000 resamples) of the
pooled five-seed predictions, all methods sharing the resamples. A hypothesis
is confirmed if its Holm-adjusted interval excludes zero in the predicted
direction; exclusion in the other direction is reported as a reversal.

Scope of the claim: a confirmed hypothesis states that the five trained
tail-guarded models differ from the five trained comparator models on a new
population. A claim about the loss itself (what retraining would give) rests
on the seed-level paired t-intervals and sign-flip tests, reported for every
hypothesis; with the variance observed so far these are expected to remain
unresolved (about 54 seeds would be needed for H1).

Secondary (reported, unadjusted): Tail-guarded (tuned) versus the tuned
comparators; versus CORN, balanced softmax, weighted focal, Split EDO; QWK;
e3; referral-boundary errors; under/overgrading; calibration before and after
the APTOS-fitted temperature; the lambda curve; the augmentation contrasts;
the quality-filtered and Set-C analyses; latest-minimum checkpoints.

## 8. Common analysis definitions

Metrics as in the manuscript glossary (T2, e, e3, e-, e+, q). Temperature tau
is fitted per run by NLL on APTOS validation and applied unchanged elsewhere.
Image-cluster bootstrap for Messidor-2, IDRiD, DDR (no patient IDs);
patient-cluster bootstrap for DeepDRiD.

## 9. Volume

Fixed: 10 (C5) + 24 (tuning) + 10 (C14) = 44 training runs.
Conditional: +5 per comparator whose selection changes, +5 if the tail guard
selects lambda 1.

| Scenario | Training runs | Approx. time (2 parallel, ~1.85 h/run) | DeepDRiD checkpoints |
|---|---|---|---|
| No selection changes | 44 | ~3.4 days | 70 |
| One change | 49 | ~3.8 days | 75 |
| Two changes | 54 | ~4.2 days | 80 |
| Three changes | 59 | ~4.5 days | 85 |

DeepDRiD evaluation is inference only (a few hours).

## 10. Code changes and lock step

Before any run:
1. `run_phase0_aptos.py`: save `best_internal_mae_latest.pt`; add
   `--train-augment {none,fundus_v1}` (default none, so existing commands are
   unchanged).
2. Runner `scripts/run_advisor_experiments.py`: builds the plans of Sections
   3-5 in the order of Section 6, writes `protocol.json` with this file's
   SHA-256 and the training-code hashes, refuses existing output folders, at
   most two jobs at once, and starts conditional runs only from
   `selection.json`.
3. DeepDRiD: download to its own data folder, manifest for
   `--external-manifest`, hash record, evaluation script for existing
   checkpoints.
4. Tests: augmentation (deterministic per seed, identical across views,
   absent at evaluation); latest-minimum checkpoint logic; a 1-epoch smoke run
   on a small subset; `python -m unittest discover -s tests -v` passes.
5. Lock: record the SHA-256 of this document and of the code in each
   experiment's `protocol.json`. Later changes go to the deviation log with
   date and reason.

## Deviation log

(empty)
