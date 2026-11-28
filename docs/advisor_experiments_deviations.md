# Deviation log for the advisor experiments protocol

The protocol document `advisor_experiments_protocol_20261027.md` is hash-locked
in each stage's `protocol.json`, so its own deviation log cannot be edited
without breaking the lock. Deviations are recorded here instead.

## 2026-10-28, C5: out-of-memory failure and serial resumption

- Event: `seed2025_tail_lambda2` stopped at epoch 22 of 30 with
  `CUDA error: out of memory` in `loss.backward()` (2026-10-28 01:29). The GPU
  (16 GB) was shared with an unrelated training job, and two C5 runs were
  running in parallel. The queue launcher stopped on the failure. The
  `seed7_tail_lambda10` run, which was already running, continued.
- Handling: the partial folder is kept, unanalysed, under
  `experiments/revision_lambda_sweep_v1_failed/`. The run restarts from scratch
  with the same seed and the locked command, following the precedent of the
  seed-7 DataLoader failure in the main panel.
- Change: the remaining runs execute one at a time
  (`scripts/resume_locked_stage.py`) instead of two at a time
  (`max_parallel: 2` in `protocol.json`). Commands, seeds, data and code hashes
  are unchanged. The number of parallel runs does not enter the training
  computation; it changes only the GPU load.
- Effect on analysis: none planned. The failed partial run is not used.

## 2026-10-28, tuning stage: comparators only (16 runs instead of 24)

- Change: the tuning stage (protocol Section 4) runs only the two comparator
  families named in advisor comment C16, CE + squared-CDF and CDW-CE, with
  seeds 202 and 303 for each of the four candidates (16 runs). The eight
  Tail-guarded tuning runs (lambda 1, 2, 5, 10 with seeds 202 and 303) are not
  run in this stage. Selection rule, candidates, seeds and conditional
  confirmation runs for the comparators are unchanged.
- Reason: C16 asks for multi-seed selection of the comparators. The
  Tail-guarded weight now has end-to-end results for lambda 0, 2, 5 and 10 over
  the five main seeds (stage C5), which cover the advisor's C5 range.
- Disclosure: this decision was taken after the C5 results were seen
  (lambda 5 had the lowest mean APTOS validation MAE among 2, 5 and 10). The
  manuscript states that the tail guard and the comparators were checked by
  different procedures (C5 sweep versus three-seed selection), and that
  lambda 1 was only screened with seed 101.
- Possible extension: whether to add the eight Tail-guarded runs is decided
  after this stage; the decision and its reason will be logged here.
- Execution: one run at a time (`MAX_PARALLEL = 1`), as for the C5 resumption.

## 2026-10-30, after the tuning stage: no extra tuning seeds, no Tail-guarded tuning runs

- Outcome of the locked rule: squared-CDF 1 (paper 2) and CDW-CE 1 (paper 1).
  The five confirmation runs for squared-CDF 1 were launched as locked
  (`experiments/revision_tuning_v2/confirmation`).
- Decision: no further tuning seeds and no Tail-guarded tuning runs. This was
  decided after the tuning results were seen; no criterion for adding seeds had
  been fixed beforehand.
- Reason: the selected candidates beat the runner-up by 2.0 (squared-CDF, 1
  versus 2) and 1.3 (CDW-CE, 1 versus 2) grade steps of total validation error
  over 366 images, in two of three seeds each, against a within-candidate seed
  SD of about 2.5 steps. Two extra seeds would be unlikely to settle this. The
  squared-CDF question is instead answered on the main seeds: weight 2 is the
  main panel and weight 1 is the confirmation stage. The Tail-guarded weight is
  covered by stage C5 (weights 2, 5, 10 over the main seeds).
- Manuscript: the selection margins are reported as within seed noise, and
  squared-CDF is reported at both weights.

## 2026-10-31, DeepDRiD preparation (protocol Sections 7 and 10, step 3)

- Download: official repository github.com/deepdrdoc/DeepDRiD, commit
  56d8af71319803150d0e7b90533e0918c7bf85ee (CC-BY-SA-4.0), shallow clone to
  a local folder (code release: local path removed; see `scripts/release_paths.py`). Done while training stages
  were still running; no checkpoint was evaluated on it.
- Files found: regular-fundus-training (Set-A, 300 patients, 1200 images),
  regular-fundus-validation (Set-B, 100 patients, 400 images), and the online
  evaluation set (Set-C, 100 patients, 400 images) with labels released in
  `Challenge1_labels.xlsx`. Set-C is therefore the secondary set.
- Rules not covered by the protocol, fixed before any label value was read:
  - Each Set-A/B row fills exactly one of `left_eye_DR_Level` and
    `right_eye_DR_Level`; that value is the image's grade. In 11 Set-A rows the
    filled column is the eye opposite to the `l`/`r` letter of the image name;
    the filled column is used and the count is recorded.
  - The release codes grade 5 as "image quality too low to grade". Such
    images are excluded as unlabelled. None occurred (0 of 2000).
  - Patients are keyed per set (`A:`, `B:`, `C:`) for the patient-cluster
    bootstrap.
  - Set-C overall quality comes from `Challenge2_labels.xlsx`.
- Blinding: recorded only file hashes, image and patient counts, column names,
  and which label cells are filled. No grade distribution was computed.
- Outputs: `scripts/build_deepdrid_labels.py` ->
  `data/DeepDRiD_eval/` (`deepdrid_primary.csv`, `deepdrid_setc.csv`,
  `deepdrid_image_sha256.csv`, `deepdrid_manifest.json`); evaluation script
  `scripts/evaluate_deepdrid.py` (refuses to run until every checkpoint is
  final; `--dry-run` reads no labels); analysis script
  `scripts/analyze_deepdrid.py` (H1-H4 with Holm step-down on bootstrap
  p-values and Holm-level percentile intervals, seed-level intervals, and the
  secondary analyses), written before any DeepDRiD prediction exists; tests
  `tests/test_deepdrid.py` (synthetic data only).
- The final comparators of H3 and H4 are read from
  `experiments/revision_tuning_v2/selection.json`: CDW-CE alpha 1 (existing
  runs) and CE + squared-CDF 1 (conditional confirmation runs).

## 2026-11-03, second advisor round (N1, N4): Tail-guarded tuning seed 303

- Trigger: the advisor's second-round comments N1 and N4 ask for an
  internal-only selection of lambda_tail by the same procedure as the
  comparators. This reverses the 2026-10-30 decision not to run Tail-guarded
  tuning runs.
- Runs: `tail_only` with lambda 1, 2, 5, 10 and seed 303 (4 runs, APTOS only,
  no external evaluation), stage `tail_tuning` of
  `scripts/run_advisor_experiments.py`, output
  `experiments/revision_tail_tuning_v1`. Seeds 101 and 202 are the existing
  runs in `experiments/reviewer_revision_v2/tuning/tail_lambda_*`, whose
  configuration matches apart from seed and code revision (the `tail_only`
  path is unchanged).
- Rule, fixed before the runs: the comparator rule, lowest mean APTOS
  validation MAE over seeds 101, 202, 303, ties to the smaller value.
- Use of the result: lambda_tail = 5 stays the primary method. The selected
  value is reported as the internally selected weight. If it is 2, 5 or 10,
  its five-seed and DeepDRiD results already exist (stage C5 and the main
  panel). If it is 1, five-seed confirmation runs of lambda 1 follow.
- Not blind: seeds 101 and 202 (lambda 2 and 5 within 0.001 in mean MAE) and
  the five-seed results for lambda 2, 5 and 10, including DeepDRiD, were known
  when this rule was fixed. The manuscript states this.
- Execution: one run at a time. The GPU is shared with an unrelated job.
- Outcome (2026-11-03, 22:14): the four seed-303 runs completed. Mean APTOS
  validation MAE over seeds 101, 202, 303 was 0.181 (lambda 1), 0.173 (2),
  0.179 (5), 0.179 (10); the rule selects lambda_tail = 2
  (`experiments/revision_tail_tuning_v1/selection.json`). No confirmation runs
  were needed. The manuscript reports lambda 2 from the existing C5 runs: no
  external seed-level interval against CE excludes zero; against CE plus
  squared-CDF (c = 1) the external-mean intervals exclude zero for QWK, MAE,
  e and T2. The DeepDRiD numbers for lambda 2 are existing point estimates and
  the existing lambda-5-minus-lambda-2 bootstrap contrasts; no new DeepDRiD
  analysis was run.

## 2026-11-03, second advisor round (N2, N9): missed-referral cost

- Trigger: N2 and N9 ask for an empirical test of a cost on crossing the
  referral boundary b2 downward. The earlier decision (text only) is reversed
  at the user's request.
- Loss `tail_referral`: CE + lambda_tail * P(|C - y| >= 2) + mu *
  1{y >= 2} P(C <= 1) on the 224 branch, i.e. the expected cost of
  A_yk = lambda_tail 1{|k - y| >= 2} + mu 1{y >= 2, k <= 1}. lambda_tail = 5
  as in Tail-guarded. Implemented as
  `high_resolution_missed_referral_loss` in `src/rmor_losses.py`; `tail_only`
  is unchanged.
- Tuning (stage `referral_tuning`, `experiments/revision_referral_tuning_v1`):
  mu in {1, 2, 5}, seeds 101, 202, 303, APTOS only, 9 runs. Rule fixed before
  the runs: the comparator rule, lowest mean APTOS validation MAE, ties to the
  smaller value.
- Confirmation (stage `referral`, `experiments/revision_referral_v1`): the
  selected mu, five main seeds, evaluated on Messidor-2, IDRiD (official) and
  DDR only. DeepDRiD is not evaluated, so its single confirmatory evaluation
  stays as it was. These results are exploratory and not prespecified.
- Execution: one run at a time on the shared GPU, about 14 runs of 2.5-3 h.
- Outcome (2026-11-05): mean APTOS validation MAE over seeds 101, 202, 303
  was 0.175 (mu 1), 0.173 (2), 0.178 (5); the rule selects mu = 2
  (`experiments/revision_referral_tuning_v1/selection.json`). Five-seed
  analysis: `scripts/analyze_referral.py`, outputs in
  `experiments/revision_referral_analysis`. Missed referable DR, equal-weight
  external mean: 0.183 (mu 2), 0.187 (CE), 0.189 (Tail-guarded), 0.193
  (lambda_tail 2). No seed-level interval for missed or false referable DR
  against CE or Tail-guarded excludes zero on any external set. Against
  lambda_tail 2 on IDRiD, the expected missed-referable mass falls by 0.019
  and false referable DR rises by 0.007 (both intervals exclude zero).
  Severe-error rate, T2, QWK and MAE stay at the Tail-guarded level.
  Between-seed spread of missed referable DR (several points) is larger than
  the mean effect.
