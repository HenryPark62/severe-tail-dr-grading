# Severe-Tail Risk Regularization for Diabetic Retinopathy Grading: Population Analysis and External Validation

Code for the article of the same title (Frontiers in Endocrinology; DOI: `10.3389/fendo.XXXX.XXXXXXX`, to be added
on publication). The repository contains the training, evaluation, statistics, theory checks and figure code used for
every table and figure of the article and its Supplementary Material.

**No data are included.** No images, label files, data splits, predictions, checkpoints or result files are
distributed here: the dataset terms do not allow it (APTOS 2019 competition rules, Messidor-2 licence, DDR
CC BY-NC-SA; see [Data](#data)). The tables and figures can be regenerated from the public datasets with the
commands below; the exceptions are noted in [Where each result comes from](#where-each-result-comes-from).

The proposed objective ("Tail-guarded") is cross-entropy averaged over three input resolutions plus
`lambda_tail * P(|C - y| >= 2)` on the 224-pixel output (`tail_only` in the code, `lambda_tail = 5`).
It is implemented in `src/rmor_losses.py` (`high_resolution_severe_tail_loss`) and selected in
`scripts/run_phase0_aptos.py` (`compute_loss`).

## Contents

```text
src/rmor_losses.py           all losses (CE, tail guard, Split EDO, balanced softmax, weighted focal, CORN,
                             CDW-CE, CE + squared-CDF, missed-referral cost, ...) and the ordinal error tails
scripts/run_phase0_aptos.py  trainer and evaluator (ConvNeXt-Tiny, three views 112/168/224, AdamW, 30 epochs,
                             earliest-minimum APTOS validation MAE checkpoint, per-image prediction export)
scripts/run_*.py             launchers that fix the exact command of every training run
scripts/evaluate_*.py        evaluation of saved checkpoints (external sets, official IDRiD, DeepDRiD)
scripts/build_*_labels.py    label files for the official IDRiD and DeepDRiD releases
scripts/analyze_*.py         statistics (seed-level t-intervals, exact sign-flip tests, image/patient-cluster
                             bootstrap, Holm), calibration and temperature scaling, de-tilting, post hoc tilt
scripts/verify_theory_*.py   numerical checks of the population results
scripts/make_frontiers_tg_figures.py   Figures 1-5 and Supplementary Figures S1-S2
scripts/count_dataset_grades.py        Table 1 (added for this release)
scripts/analyze_error_signatures.py    Supplementary Table S11 (added for this release)
scripts/check_aptos_near_duplicates.py, scripts/aptos_duplicate_sensitivity.py
                             APTOS near-duplicate check and Supplementary Table S18 (added 2026-11-28)
scripts/release_paths.py     local data paths (added for this release)
configs/                     run configuration (reviewer_revision_v2.json), dataset manifest, path template
docs/                        pre-specified protocols and deviation log, as used by the launchers
tests/                       unit and smoke tests (synthetic data, CPU)
```

## Environment

Hardware used for every experiment: one NVIDIA GeForce RTX 5070 Ti (16 GB), Intel Core i7-14700KF, 32 GB RAM,
Windows 11, Python 3.12.10. The GPU was shared with unrelated jobs for part of the time.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # PyTorch CUDA 12.8 wheels; see the comments in the file
```

`requirements.txt` pins the versions used for the experiments. The PyTorch version (2.11.0+cu128) is recorded in
the `config.json` of every training run. The other versions are those of the interpreter that ran the experiments;
they were installed before the first experiment and not changed afterwards. Training downloads the torchvision
ImageNet weights of ConvNeXt-Tiny (`ConvNeXt_Tiny_Weights.IMAGENET1K_V1`, `convnext_tiny-983f1562.pth`).
The figures use Arial and STIX Sans; without Arial, matplotlib substitutes a font and the layout can shift slightly.

Training requires a CUDA GPU: the locked launchers refuse to run without one. The analyses, theory checks, figures and
tests run on a CPU.

Check the installation (CPU, no data, about 10 s):

```bash
python -m unittest discover -s tests -v
```

## Data

Download the datasets from their providers and accept their terms. The code expects the layout below under one data
folder (`data_root`). The layout is that of the copies the authors used; for APTOS, Messidor-2 and DDR these were
the Kaggle copies named in the table (the APTOS split exists only in that copy). Check the label files against the
SHA-256 values below, and use the copies only in line with the terms of the original providers.

| Dataset | Official source | Copy used (layout) | Terms |
|---|---|---|---|
| APTOS 2019 | https://www.kaggle.com/c/aptos2019-blindness-detection | https://www.kaggle.com/datasets/mariaherrerot/aptos2019 (fixed 2930/366/366 split of the 3662 labelled competition images) | competition rules; no redistribution |
| Messidor-2 | images: https://www.adcis.net/en/third-party/messidor2/ ; adjudicated grades (Krause et al. 2018): https://www.kaggle.com/datasets/google-brain/messidor2-dr-grades | https://www.kaggle.com/datasets/mariaherrerot/messidor2preprocess | research and education; no copying or redistribution |
| IDRiD | https://doi.org/10.21227/H25W98 (IEEE DataPort, folder `B. Disease Grading`) | official release | CC BY 4.0 |
| DDR | https://github.com/nkicsl/DDR-dataset | https://www.kaggle.com/datasets/mariaherrerot/ddrdataset (12522 gradable grading images) | CC BY-NC-SA 4.0 |
| DeepDRiD | https://github.com/deepdrdoc/DeepDRiD (commit `56d8af71319803150d0e7b90533e0918c7bf85ee`) | official repository | CC BY-SA 4.0 |

```text
<data_root>/
  APTOS/train_1.csv  valid.csv  (test.csv, not used)    columns id_code, diagnosis
  APTOS/train_images/<id_code>.png   APTOS/val_images/<id_code>.png
  messidor-2/messidor_data.csv                         1744 gradable images: id_code (file name), diagnosis, ...
  messidor-2/messidor-2/preprocess/<id_code>
  DDR/DR_grading.csv                                   id_code (file name), diagnosis
  DDR/DR_grading/DR_grading/<id_code>
  IDRiD_source/B. Disease Grading/...                  official IDRiD grading release (input of the label builder)
  IDRiD_official/                                      written by scripts/build_idrid_official_labels.py
  DeepDRiD/                                            git clone of the DeepDRiD repository
  DeepDRiD_eval/                                       written by scripts/build_deepdrid_labels.py
  IDRiD/idrid_labels.csv  IDRiD/Imagenes/<id>.jpg      earlier 455-image IDRiD copy; see the note below
```

The Kaggle archives nest image folders one level deeper (for example `test_images/test_images/`); move the files
up to the paths above.

SHA-256 of the label files used:

| File | SHA-256 |
|---|---|
| `APTOS/train_1.csv` (2930 images) | `9891ab0a698197cbe15a694ae5e50f4446ec812587697a036e02981cfa44c904` |
| `APTOS/valid.csv` (366 images) | `844684bf04024981310cbfd2e7f158aa9d77afb6f1a1b579f7295523b753f395` |
| `messidor-2/messidor_data.csv` | `5ddc3facb6677851758a407b6a85a8940e2f3a777400029529774a8dd057d4cb` |
| `DDR/DR_grading.csv` | `d9d0c4e5d899675d14cbcc8bf545ed4e660e35f5724d41cc67b825c5a5035721` |
| `IDRiD_official/idrid_official_labels.csv` (generated, 516 images) | `a33d94f59905d5dae3ad9c892059b27ac21a206b96479ba6b62c21b192febf0c` |
| `DeepDRiD_eval/deepdrid_primary.csv` (generated, 1600 images) | `dd04dccd57e6652252124bfc7889b0f9e314403fe390b3feb305ab5e86366590` |
| `DeepDRiD_eval/deepdrid_setc.csv` (generated, 400 images) | `43429f60f2023bc1b4abbb88a2cbac49136c4aad14ad4b0cdceace28df23f562` |
| `IDRiD/idrid_labels.csv` (earlier copy, 455 images) | `93723342bea47bfcff187bae1fabd76ebf8e7002620aff440cad700dbcb4157a` |

The Messidor-2 grades in `messidor_data.csv` agree with the Krause et al. release on all 1744 gradable images
(the four ungradable images of the 1748-image release have no grade).

**IDRiD, two versions.** The article reports IDRiD on the official 516-image release
(`scripts/build_idrid_official_labels.py`, then `scripts/evaluate_idrid_official.py` or the `idrid_official`
dataset of the later launchers; `docs/idrid_official_reevaluation.md`). The first launchers (main panel,
single-resolution ablation, CE + squared-CDF at c = 2, frozen-feature screen) also evaluated an earlier third-party
copy with 455 images (`--external-datasets idrid`, files `IDRiD/idrid_labels.csv` and `IDRiD/Imagenes/`, from the
Kaggle dataset `mariaherrerot/idrid-dataset`). The analyses replace those IDRiD results by the official
re-evaluation (`scripts/idrid_official.py`), with one exception: the IDRiD rows of Supplementary Table S1
(frozen-feature screen) were computed on the 455-image copy. If that copy is not available, the launchers that name
`idrid` need an `IDRiD/` folder in the same format (columns `id_code, diagnosis`; images `<id_code>.jpg`); its
results are not used elsewhere.

### Paths

Copy `configs/paths.example.json` to `configs/paths.json` and set `data_root` (and, if they are elsewhere,
`idrid_grading_source` and `deepdrid_source`), or set the environment variables `STDR_DATA_ROOT`,
`STDR_IDRID_SOURCE` and `STDR_DEEPDRID_SOURCE`. `python scripts/release_paths.py` prints the resolved paths.
Launchers also take `--data-root`.

## Reproducing the article

Run every command from the repository root. Outputs go to `experiments/` and `figures/` (both ignored by git).
The analysis scripts read fixed folder names under `experiments/`, so keep the output roots given here. Launchers
never overwrite a finished run; locked stages write `protocol.json` with the hashes of their inputs and refuse to
continue if an input changes. GPU training is not bit-for-bit deterministic, so retrained models reproduce the
article's numbers up to run-to-run variation, not exactly.

Run times on the hardware above, from the time stamps of the run folders: a three-view 30-epoch run took
2.4-3 h (median about 2.5 h; up to 5 h when two runs shared the GPU), a single-resolution run about 2 h, an
augmented run about 4.5 h. The 127 training runs took about 380 GPU hours. Inference: about 1 h for the external
evaluation of 15 checkpoints, 40 min for the official IDRiD re-evaluation, 3 h for DeepDRiD. The analyses run on a
CPU; they were not timed individually.

### 1. Labels and dataset composition

```bash
python scripts/build_idrid_official_labels.py   # --root "<IDRiD>/B. Disease Grading" -> data_root/IDRiD_official/
python scripts/build_deepdrid_labels.py         # --root <DeepDRiD clone> -> data_root/DeepDRiD_eval/ (prints no grades)
python scripts/count_dataset_grades.py          # Table 1
python scripts/audit_dr_dataset_provenance.py --data-root <data_root>   # optional file and hash audit
```

### 2. Training (GPU)

`D` stands for the data folder. Run the stages in this order; later stages check that earlier ones are complete.

```bash
# Main panel, CE / Tail-guarded / Split EDO, five seeds (15 runs, APTOS only).
# The original seed-7 CE run used 4 data-loader workers (data order unchanged); all other runs used 0.
python scripts/run_revision_convergence.py --data-root D --output-root experiments/revision_convergence_v1 \
    --seeds 7 --conditions multi_ce --num-workers 4 --execute
python scripts/run_revision_convergence.py --data-root D --output-root experiments/revision_convergence_recovery_v1 \
    --seeds 7 --conditions multi_tail multi_split_batch --num-workers 0 --execute
python scripts/run_revision_convergence.py --data-root D --output-root experiments/revision_convergence_remaining4_v1 \
    --seeds 42 123 2024 2025 --conditions multi_ce multi_tail multi_split_batch --num-workers 0 --execute
# External evaluation of those 15 checkpoints, then balanced softmax and weighted focal (10 runs)
python scripts/run_revision_main_pipeline.py --data-root D
# Single-resolution ablation (10 runs)
python scripts/run_single_resolution_30epoch.py --data-root D --execute
# Seed-101/202 end-to-end screen (APTOS only). `tune` plans 27 runs; the original stage was stopped after 14:
# CE and lambda_tail 1, 2, 5, 10 for seeds 101 and 202, and CE + squared-CDF c in {0.25, 0.5, 1, 2} for seed 101.
# No analysis reads the other 13 runs.
python scripts/reviewer_revision_pipeline.py tune --data-root D --execute
# CE + squared-CDF at the seed-101 coefficient c = 2 (5 runs; stops if seed 101 no longer selects c = 2)
python scripts/run_limited_ordinal.py --data-root D --execute
# Official IDRiD re-evaluation of the 40 checkpoints above (inference)
python scripts/evaluate_idrid_official.py
# CORN and CDW-CE: CDW-CE alpha tuning (seed 101), then five seeds each (14 runs, two at a time)
python scripts/run_ordinal_comparators.py --data-root D --execute
# Pre-specified stages (docs/advisor_experiments_protocol_20261027.md, deviations in docs/advisor_experiments_deviations.md)
python scripts/run_advisor_experiments.py --stage c5 --execute               # lambda_tail 2 and 10, five seeds
python scripts/run_advisor_experiments.py --stage tuning --execute           # squared-CDF / CDW-CE, seeds 202, 303
python scripts/run_advisor_experiments.py --stage conditional --execute      # CE + squared-CDF c = 1, five seeds
python scripts/run_advisor_experiments.py --stage c14 --execute              # CE and Tail-guarded with augmentation
python scripts/run_advisor_experiments.py --stage tail_tuning --execute      # lambda_tail tuning, seed 303
python scripts/run_advisor_experiments.py --stage referral_tuning --execute  # lambda_ref 1, 2, 5, seeds 101-303
python scripts/run_advisor_experiments.py --stage referral --execute         # Tail-referral, five seeds
# DeepDRiD, once, after every checkpoint is final (100 checkpoint evaluations, about 3 h)
python scripts/evaluate_deepdrid.py
# Frozen-feature penalty-weight screen (Supplementary Table S1; seed 42, linear head on cached features)
python scripts/run_lambda_sensitivity_grid.py --data-root D
python scripts/summarize_lambda_sensitivity.py
# Model size and timing (Supplementary Table S13)
python scripts/profile_model_complexity.py
```

`scripts/resume_locked_stage.py` restarts an interrupted locked stage one run at a time (used once after an
out-of-memory failure in stage c5). A stage can be stopped after the current run by creating
`STOP_AFTER_CURRENT` in its output folder.

### 3. Analyses (CPU)

```bash
python scripts/analyze_revision_30epoch_main.py      # main panel, paired seed tests, bootstrap, calibration
python scripts/analyze_single_resolution_30epoch.py
python scripts/analyze_limited_ordinal.py
python scripts/analyze_tuning_v2.py
python scripts/analyze_ordinal_comparators.py
python scripts/analyze_advisor_revision.py           # three-grade/referral errors, temperature, ties, ambiguity
python scripts/analyze_lambda_sweep.py
python scripts/analyze_augmentation.py
python scripts/analyze_referral.py
python scripts/analyze_revision_directional.py
python scripts/analyze_error_signatures.py
python scripts/analyze_detilting.py
python scripts/detilt_gap_quantities.py              # de-tilted CE NLL, remaining gap, KL and q shares (Section 3.7)
python scripts/analyze_posthoc_tilt.py               # CE + post hoc tilt vs trained Tail-guarded (+ risk control)
python scripts/analyze_tilt_vs_linear.py             # tilt vs linear cost-sensitive plug-in rule (needs the line above)
python scripts/check_aptos_near_duplicates.py        # perceptual-hash near-duplicates across the APTOS splits (images)
python scripts/aptos_duplicate_sensitivity.py        # internal quantities without the near-duplicates (needs the line above)
python scripts/compute_literature_matched_metrics.py
python scripts/analyze_deepdrid.py                   # H1-H4 with Holm, secondary DeepDRiD analyses
python scripts/verify_theory_numerics.py             # population optimum, bounds, gradient, squared-CDF identities
python scripts/verify_theory_extensions.py           # frontier, decision monotonicity, inverse, comparators
python scripts/make_frontiers_tg_figures.py          # figures/frontiers_tg/{pdf,png}/
```

`verify_theory_numerics.py` (about 1 s) prints, for each checked statement, the largest violation over random
posteriors (an inequality holds when the value is at most 0) or the largest numerical error of an identity.
`verify_theory_extensions.py` (1500 random cases, about 8 min on one CPU thread; the optimizer's RuntimeWarnings
are expected) prints the number of failures per claim (all 0) and writes
`experiments/revision_detilt_20261111/theory_extension_checks.json`.

## Where each result comes from

Folders are under `experiments/`. Numbers in the article tables were transcribed from these files (no script
writes the LaTeX tables, except `single_resolution_ablation.tex`). Not regenerated by the code: the ORDER-DR rows
of Table 10 (taken from Sheng et al. 2026), the illustrative probabilities of Figure 1, and the definitions of
Table 2. The IDRiD rows of Supplementary Table S1 need the earlier 455-image IDRiD copy (see [Data](#data)).

| Article item | Script | Output |
|---|---|---|
| Table 1, dataset composition | `count_dataset_grades.py` | printed |
| Table 2, error quantities | definitions; computed in `analyze_revision_30epoch_main.add_prediction_metrics` and `analyze_advisor_revision.hard_metrics` | - |
| Table 3, main 30-epoch panel | `analyze_revision_30epoch_main.py` | `revision_30epoch_main_analysis/method_summary.csv` |
| Table 4, ordinal comparison | `analyze_ordinal_comparators.py` | `revision_ordinal_comparators_analysis/method_summary.csv` |
| Table 5, ordinal bootstrap | `analyze_ordinal_comparators.py` | `revision_ordinal_comparators_analysis/bootstrap_paired_deltas.csv` |
| Table 6, DeepDRiD hypotheses H1-H4 | `analyze_deepdrid.py` | `revision_deepdrid_analysis/primary_hypotheses.csv` |
| Table 7, DeepDRiD, eight losses | `analyze_deepdrid.py` | `revision_deepdrid_analysis/model_summary.csv` |
| Table 8, three-grade and referral errors | `analyze_advisor_revision.py` | `revision_advisor_analysis_20261027/method_summary.csv`, `paired_seed_deltas.csv` |
| Table 9, exact de-tilting | `analyze_detilting.py`; De-tilted CE row: `detilt_gap_quantities.py` | `revision_detilt_20261111/detilt_means.csv`, `detilt_gap_summary.csv`, `detilt_gap_quantities_20261128.csv` |
| Table 10, published Messidor-2 results | `compute_literature_matched_metrics.py` (rows "This study"); ORDER-DR rows from Sheng et al. 2026 | `literature_comparison_20261020/method_summary.csv` |
| Figure 1, loss schematic | `make_frontiers_tg_figures.py` (illustrative probabilities) | `figures/frontiers_tg/` |
| Figure 2, population optimum | `make_frontiers_tg_figures.py` (closed form of `generate_theory_figure.tail_optimum`) | same |
| Figure 3, IDRiD examples | `make_frontiers_tg_figures.py` (needs the official IDRiD images) | same |
| Figure 4, network schematic | `make_frontiers_tg_figures.py` | same |
| Figure 5, paired differences | `make_frontiers_tg_figures.py` from `revision_30epoch_main_analysis/paired_seed_tests.csv` | same |
| Table S1, frozen-feature screen | `run_lambda_sensitivity_grid.py` -> `run_phase0_cached_features.py`; `summarize_lambda_sensitivity.py` | `cached_lambda_sensitivity_seed42/` |
| Table S2, squared-CDF c = 2 vs c = 1 | `analyze_ordinal_comparators.py` (`analyze_limited_ordinal.py` audits the c = 2 runs) | `revision_ordinal_comparators_analysis/method_summary.csv` |
| Table S3, single-resolution ablation | `analyze_single_resolution_30epoch.py` | `revision_single_resolution_30epoch_analysis/` |
| Tables S4-S5, augmentation | `analyze_augmentation.py` | `revision_augmentation_analysis/summary_by_condition.csv`, `paired_seed_deltas.csv` |
| Figure S1, per-grade severe-tail risk | `make_frontiers_tg_figures.py` from `revision_30epoch_main_analysis/run_metrics.csv` | `figures/frontiers_tg/` |
| Table S6, prediction-level severe risk | `analyze_revision_30epoch_main.py` | `revision_30epoch_main_analysis/prediction_pooled_metrics.csv` |
| Table S7, temperature scaling | `analyze_advisor_revision.py` | `revision_advisor_analysis_20261027/temperature_pooled.csv` |
| Table S10, error direction | `analyze_revision_directional.py` | `revision_directional_analysis/paired_seed_intervals.csv` |
| Table S11, adjacent share of errors | `analyze_error_signatures.py` | `revision_theory_signatures/paired_summary.csv` |
| Table S12, bootstrap intervals | `analyze_revision_30epoch_main.py` | `revision_30epoch_main_analysis/bootstrap_paired_deltas.csv` |
| Figure S2, validation MAE by epoch | `make_frontiers_tg_figures.py` from the training histories | `figures/frontiers_tg/` |
| Table S13, configuration and model size | `profile_model_complexity.py` | `model_complexity/complexity.md` |
| Table S14, same-seed differences | `analyze_revision_30epoch_main.py` | `revision_30epoch_main_analysis/paired_seed_tests.csv` |
| Table S15, penalty-weight sweep | `analyze_lambda_sweep.py` | `revision_lambda_sweep_analysis/summary_by_lambda.csv` |
| Table S16, registered trend tests | `analyze_lambda_sweep.py` | `revision_lambda_sweep_analysis/theory_trends.csv`, `internal_quantities.csv` |
| Table S17, missed-referral cost | `analyze_referral.py` | `revision_referral_analysis/summary.csv` |
| Tables S8-S9 (Supplementary Section S10) and Discussion, CE + post hoc tilt (lambda = 15) vs trained Tail-guarded and CE | `analyze_posthoc_tilt.py` (part 1) | `revision_posthoc_tilt_20261124/posthoc_paired.csv`, `posthoc_summary.csv`, `posthoc_per_seed.csv` |
| Severe-error risk control of the tilt (Learn-then-Test), if reported | `analyze_posthoc_tilt.py` (part 2) | `revision_posthoc_tilt_20261124/risk_control_summary.csv`, `risk_control_splits.csv`, `risk_control_shift.csv`, `report.json` |
| Table S18 (Supplementary Section S16), internal quantities without the APTOS near-duplicates | `check_aptos_near_duplicates.py`, then `aptos_duplicate_sensitivity.py` | `aptos_near_duplicates_20261128/` (`cross_split_pairs.csv`, `summary.json`), `aptos_duplicate_sensitivity_20261128/table_rows.csv`, `summary.md` |
| Tilt vs linear cost-sensitive plug-in rule at matched severe-error rates | `analyze_tilt_vs_linear.py` | `revision_tilt_vs_linear_20261124/tilt_vs_linear.csv`, `tilt_vs_linear_tests.csv` |

Results given only in the text:

| Result | Script | Output |
|---|---|---|
| Coefficient choices (c, alpha, lambda_tail, lambda_ref; three-seed rule) | `analyze_tuning_v2.py`; `run_advisor_experiments.py` (`tail_tuning`, `referral_tuning`) | `revision_tuning_v2_analysis/`, `revision_tuning_v2/selection.json`, `revision_tail_tuning_v1/selection.json`, `revision_referral_tuning_v1/selection.json` |
| Seed-101/202 end-to-end screen (Supplementary Section S3) | `reviewer_revision_pipeline.py tune` | `reviewer_revision_v2/tuning/*/seed*/summary.csv` |
| CORN rank decoding versus arg-max | `analyze_ordinal_comparators.py` | `revision_ordinal_comparators_analysis/corn_native_decoding.csv` |
| Checkpoint ties, latest tie-break | `analyze_advisor_revision.py` | `checkpoint_ties.csv`, `tie_rule_internal_deltas.csv` |
| Adjacent-ambiguity regime and KL bound (Discussion) | `analyze_advisor_revision.py` | `ambiguity_regime.csv` |
| Sandwich bounds (Proposition "Severe tail and excess ordinal risk") | `analyze_advisor_revision.py` | `sandwich_tightness.csv` |
| De-tilted CE NLL, remaining NLL gap (72-96%), predictions that are not tilts (3.4-9.1%), KL reduction (7-11%, ratio of five-seed means), share of the q gap closed (18-39%) | `detilt_gap_quantities.py` | `revision_detilt_20261111/detilt_gap_quantities_20261128.csv` |
| Accuracy cost relative to CE | `analyze_detilting.py` | `revision_detilt_20261111/accuracy_tail_minus_ce.csv` |
| Configuration audit of the runs | `analyze_revision_30epoch_main.py`, `analyze_single_resolution_30epoch.py`, `analyze_limited_ordinal.py` | `config_audit.csv` in each analysis folder |
| DeepDRiD secondary sets, lambda curve, augmentation, calibration | `analyze_deepdrid.py` | `revision_deepdrid_analysis/` |
| Weighted external means | `analyze_advisor_revision.py`, `analyze_ordinal_comparators.py` | `method_summary.csv` |

## Changes made for this release

The scripts are copies of the ones that produced the article's results, with these changes only:

- Local folders that were written into the scripts (data folder, IDRiD and DeepDRiD sources, DeepDRiD manifest)
  are read from `scripts/release_paths.py`.
- `make_frontiers_tg_figures.py`: Figures 3 and 4 read their five IDRiD photographs from the official release. The
  original selection rule picked them from the 455-image copy; the files are byte-identical, and the script checks
  their SHA-256 and official grades. The regenerated Figures 1-5, S1 and S2 are pixel-identical to the article's.
- The figure helper modules `generate_pipeline_figures.py`, `generate_theory_figure.py` and
  `generate_dataset_overlap_figures.py` (imported for shared constants and functions; their own `main` draws
  figures of an earlier manuscript version) write to `figures/earlier_manuscript/`.
- New: `release_paths.py`, `count_dataset_grades.py` (Table 1 had no script), `analyze_error_signatures.py`
  (the original script of Table S11 was not kept; this one reproduces the stored result exactly),
  `detilt_gap_quantities.py` (2026-11-28; stores de-tilting quantities that the text quotes),
  `check_aptos_near_duplicates.py` and `aptos_duplicate_sensitivity.py` (written on 2026-11-28 for the
  near-duplicate disclosure; the first reads the APTOS images from `release_paths.py`, the second only saved
  predictions),
  `tests/test_release_smoke.py`. In `tests/`, a placeholder path was changed and one test that needs a tuning-stage
  output is skipped when that file is absent.
- `docs/advisor_experiments_deviations.md` and `docs/idrid_official_reevaluation.md`: local paths removed.
  `docs/advisor_experiments_protocol_20261027.md` and `docs/ordinal_comparator_protocol.md` are unchanged, so their
  SHA-256 equals the value locked in the original stages.

The original experiments used successive revisions of the two training files, recorded in each run's `config.json`
(`source_sha256`). `src/rmor_losses.py` here is the last revision (`620602a6...`, used by the referral runs); the
released `scripts/run_phase0_aptos.py` differs from its last revision (`90f30c20...`) only in the default data
folder. Earlier revisions added methods and options; for the change that added `--train-augment` and the latest-tie
checkpoint, a regression check gave identical hard predictions.

`analyze_posthoc_tilt.py` and `analyze_tilt_vs_linear.py` are unchanged copies (they contained no local paths).
Both use saved predictions only and the manuscript loader (`analyze_advisor_revision.load`, official IDRiD).

Not included: manuscript build scripts, scripts of other manuscripts and exploratory analyses that the article does
not report, and one-off recovery scripts for interrupted runs.

## Licence

MIT (see `LICENSE`). No third-party code is included. The ConvNeXt-Tiny weights are downloaded by torchvision
(BSD-3-Clause) at run time under their own terms. The datasets are not covered by this licence.

## Citation

See `CITATION.cff`. Please cite the article (DOI to be added after publication).
