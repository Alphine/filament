# Competition outcome: Solar Filament Segmentation Challenge 2026

Competition `filament-segmentation-2026` (Kaggle, community prediction competition). Deadline 16 November 2026, 11:59:59 UTC. Results below are from the Kaggle leaderboards on 6 December 2026. The companion analysis is in [report.md](report.md); the reproducibility checks are in section 10 of that report.

## 1. Results

| | Public board (about 50% of test) | Private board (about 50% of test) |
|---|---|---|
| Winner (Abderrahman Es-safi) | not recorded | **0.42** |
| Places 2 to 4 | not recorded | 0.41 |
| Places 5 to 49 | not recorded | 0.38 to 0.40 |
| **Our final submission** (58333664, `submission_effv2s_probe.csv`) | **0.38** | **0.35**, rank **547** |
| Our re-run from the public repository (58404199, same rows up to noise) | 0.38 | 0.35 |
| Our earlier pipeline with the instance scorer (58114957, ResNet34 + refiner) | 0.37 | not recorded |

Our public rank was 444 of 1,567 teams on the 17 November snapshot and 336 of 1,458 on the 6 December snapshot (the list shrank after review). The private rank of 547 is the value reported to the team; it is not in the public CSV export.

The public board showed top scores of 0.55 to 0.70 (for example 0.62 for the first place), far above every private score. We had already treated that cluster as suspect when it appeared in the November snapshot. On the private board, the highest score is 0.42.

## 2. What we submitted

**Final submission (EfficientNetV2-S stage-A, `filament_effv2s.py`).** Five U-Nets with an EfficientNetV2-S encoder, one per fold, trained with a soft multi-annotator target (`training/filament_effv2s_stagea.py`).

- Inference: each model predicts the full 2048 x 2048 image in four flip/rotation views; the five maps are averaged.
- Instances: 8-connected regions of `prob > 0.35` with a peak above 0.5, area of at least 100 px and mean probability of at least 0.5.
- Near-limb filter: drop instances whose centroid lies beyond 0.88 of the solar-disk radius.
- Scorer: a LightGBM model on 36 inference-time features, fitted on the 6,460 out-of-fold instances of these models. It drops instances whose predicted matched IoU is below the PQ break-even `tau = 0.1885`.
- Out-of-fold PQ 0.4318; hold-out PQ 0.4309 (50 images); public 0.38; private 0.35.

**Earlier pipeline (ResNet34 stage-A + crop refiner).** Out-of-fold 0.4089; hold-out 0.4427; public 0.37 (0.36 without the scorer).

## 3. Pre-registered gates

Before the EfficientNetV2-S run we registered a rule: it must beat the earlier pipeline on both the out-of-fold set and the hold-out set. It won on out-of-fold (+0.0229, CI95 +0.0166 to +0.0293) and on the public board, and it lost on the hold-out (-0.012, inside that set's standard error). By the registered rule the model was "not adopted". We chose it as the final submission anyway, on the out-of-fold and public evidence, and disclosed this in the report.

The private result (0.35 for the chosen model) does not support that choice. The earlier pipeline's public score was 0.37, so the choice was within noise on the public board already. The lesson is in section 6.

## 4. Other findings that stand

- **Instance-level fusion** of the two instance sets was pre-registered and not adopted (cross features +0.0019, CI95 -0.0002 to +0.0041; 657 out-of-fold images). `analysis/results/fusion_summary.json`.
- **Annotator agreement** on the training data under the same rule gives PQ 0.34, which is a useful reference for how hard the metric is.
- **Reproducibility.** The final submission is reproducible from the public repository and the public weights. From the stored test instances, the stored scorer rebuilds the submitted file byte for byte (1,048 rows). A full 180-image run on Kaggle CPU from the weights (commit `1cd216e`, four kernels, 45 images each) gave 1,047 rows; 1,045 submitted instances are matched at IoU > 0.5 (mean IoU 0.9998), 3 are missing and 2 are new, and 765 rows are identical as RLE strings. The two files agree at PQ 0.9974. The repository tests passed on the Kaggle image (25 tests). Results: `analysis/results/effv2s/e2e_kaggle/summary.json`.

## 5. Why the scores differ

- **Public and private boards are different halves of the same small test set.** The same file scored 0.38 publicly and 0.35 privately. A difference of 0.02 to 0.03 between halves is within the noise of PQ on this many images, so a public rank is a weak guide to the private rank.
- **Ranks bunch.** Many teams sit between 0.38 and 0.40 on the private board. A drop of 0.03 moves a team by a few hundred places.
- **Our out-of-fold and hold-out scores (0.43) were higher than both leaderboard scores.** The earlier pipeline's thresholds were tuned on the hold-out images, and the tau was tuned on out-of-fold instances. Our validation sets were therefore optimistic relative to the leaderboard. We did not measure how much.
- **The test distribution may differ from training.** We had no way to check this with the labels we had. The gap is consistent with it but does not prove it.

## 6. Lessons

1. **Do not chase leaderboard differences smaller than about 0.03.** The public board cannot separate our two pipelines (0.37 and 0.38), and the private board confirmed that the difference was noise.
2. **A failed pre-registered gate should end adoption, or the gate should be re-tested with more data.** We adopted a model that failed the hold-out gate on public evidence that was itself within noise. This was the main decision error of the project.
3. **Treat out-of-fold and hold-out scores as optimistic.** Any threshold or scorer tuned on them will look better than it is on a new split, and we should have tested a fresh held-out split before choosing.
4. **Build the reproducible path first.** The final code path (`filament_effv2s.py`) was written after the submission was made. It was verified later and matches the submitted file, but the work would have been simpler if the path had existed from the start.
5. **Ignore high public scores that no valid method reproduces.** The public top (0.55 to 0.70) was not reachable by a legitimate pipeline, and it did not hold on the private board.
6. **A top-3 target was not realistic for a legitimate pipeline with the methods we had.** The private top (0.42) was about 0.07 above our private score (0.35). Closing that gap would have required a method we did not have, not more tuning.

## 7. Files

- [report.md](report.md): full study, including the fusion and gate analyses.
- `analysis/results/effv2s/e2e_kaggle/summary.json`: the four-kernel re-run summary.
- `analysis/results/fusion_summary.json`: the instance fusion study.
- `models/effv2s_scorer.txt`, `models/effv2s_scorer.json`: the final scorer.
- Kaggle weights dataset: `abukayyisahbasyid/solar-filament-segmentation-2026-weights` (SHA256 in `SHA256SUMS.txt`).
