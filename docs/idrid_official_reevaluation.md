# IDRiD official-release re-evaluation

Locked 2026-10-20, before any result on the official set was seen.

## Reason

The IDRiD file used so far (`IDRiD/idrid_labels.csv`, `Imagenes/`) is a
third-party repack with 455 images. The official disease-grading set has 516
(413 training + 103 testing). The external test set is replaced with the
official release.

## Rules

1. All 516 official grading images are external test images. None was used
   for training, checkpoint selection, or coefficient choice.
2. Labels: the official `Retinopathy grade` column only.
3. No image is excluded; the label builder fails rather than dropping a row.
4. Preprocessing is unchanged: direct resize of the original JPEG, as for the
   455-image file (those images are also 4288 x 2848 originals).
5. The results replace the 455-image results in the manuscript whether they
   are better or worse.

## Scope

Inference only, from the saved `best_internal_mae.pt` checkpoints:
25 main-panel runs, 10 single-resolution runs, 5 CE + squared-CDF runs.

## Procedure

1. Download "B. Disease Grading" from the official IDRiD release (IEEE
   DataPort) and extract it under
   a local folder (code release: local path removed; see `scripts/release_paths.py`).
2. `python scripts/build_idrid_official_labels.py`
   writes `idrid_official_labels.csv` and `idrid_official_manifest.json`.
3. `python scripts/evaluate_idrid_official.py`
   writes `experiments/revision_idrid_official_v1/{main_30epoch,single_resolution,ordinal_limited}/`.
4. Rerun the analyses and asset exports with IDRiD pointing at the new outputs,
   then compare 455 vs 516 results before editing the manuscript.

## Official data used

- Source: the official `B. Disease Grading` folder (official release,
  CC BY 4.0 licence file included). The dataset folder is read only; generated
  files are in `<data_root>/IDRiD_official/` (code release: local path removed).
- 516 images, grade counts 168 / 25 / 168 / 93 / 62
  (train 134/20/136/74/49, test 34/5/32/19/13).
- Label CSV sha256 `a33d94f5...febf0c` (full value in `idrid_official_manifest.json`).

## Legacy 455-image file vs official release

- All 455 legacy images are byte-identical to official images (375 train,
  80 test).
- 27 of 455 legacy labels (5.9%) differ from the official `Retinopathy grade`:

  | legacy \ official | 0 | 1 | 2 | 3 | 4 |
  |---|---|---|---|---|---|
  | 0 | 118 | 6 | 5 | 0 | 0 |
  | 1 | 0 | 17 | 4 | 1 | 0 |
  | 2 | 0 | 0 | 153 | 1 | 2 |
  | 3 | 0 | 0 | 2 | 82 | 0 |
  | 4 | 0 | 0 | 0 | 6 | 58 |

- 61 official images are missing from the legacy file (38 train, 23 test;
  grades 50/2/4/3/2).

The replacement therefore corrects labels as well as restoring the full set.

## Verification done

- The new evaluation path, pointed at the legacy 455-image file, reproduced
  the stored legacy IDRiD predictions exactly (identical predictions, maximum
  probability difference 0) for seed-123 multi-resolution Tail-guarded and
  seed-42 single-resolution Tail-guarded.
- The label builder was tested on a mock of the official folder layout.
