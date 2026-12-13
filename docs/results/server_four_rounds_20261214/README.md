# Four full server experiments: final stage report

All four pre-specified methods finished40 epochs and each has exactly one independently verified Kaggle submission. **No method exceeded the historical baseline Private0.57960; target0.65 was not achieved.** The four-run budget is exhausted; no further server experiments are authorized. Local BGSF in its separate checkout is outside this phase and is not interrupted.

| Method | Best epoch | Source Macro Global Dice | mIoU | Boundary F1 | Small F1 | Private | Public | Ref |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C1 | 40 | 0.96062779 | 0.92494357 | 0.93219793 | 0.81451449 | 0.47567 | 0.43747 | 59778422 |
| C2 | 40 | 0.96263323 | 0.92861145 | 0.94047532 | 0.81971553 | 0.51224 | 0.46283 | 59778880 |
| C4 | 39 | 0.96246513 | 0.92831363 | 0.94003563 | 0.82085694 | 0.49549 | 0.48660 | 59826454 |
| C10 | 40 | 0.96146792 | 0.92647531 | 0.93675123 | 0.81568945 | 0.48209 | 0.45078 | 59826547 |

## Methods and comparison limits

C1: original inverse-square-root CE weights capped at relative3, training-pixel expected weight normalized to1; CE still divides by valid-pixel count and Dice is unchanged. C2: class-aware pixel-composition image sampling. C4: equal class/scale informed mixture, then50% uniform probability; C2/C4 use replacement and each epoch still has24080 draws/3010 optimizer attempts. C10: native384 auxiliary view at probability.25, original512 CE+Dice primary branch retained, detached stable GT-interior mask radius2, supervised auxiliary CE on bilinearly aligned logits, weight.1 after warmup3/ramp3. No GT downsampling, target training, new pretrained weights, model-size change, or A/B modules. C10 uses source GT rather than the C8 main prediction teacher. Equal KL/CE coefficients do not equate gradient magnitude.

Source code was committed before formal launch at9ae860d711d9cf9d8fb55274b0a592feac6994ac; all runs use seed42, random-init ResNet34-U-Net, classes0-3 and ignore255, 512px, batch8/workers4/AMP, AdamW3e-4/wd1e-4, fixed40-epoch warmup/cosine, train24080/val6020. C1/C2 were paired, then C4/C10 paired, on RX7800XT/ROCm. C1/C2 resumed31; C4/C10 resumed31/28 after explicit user pauses, using full optimizer/AMP/history checkpoints without restarting schedules or spending additional runs. Per-run original/resume environment and config are archived.

The historical cloud baseline has incomplete original environment provenance. Existing local baseline Private0.52883/Public0.49821 is screenshot-sourced without independently bound ref. Neither is a matched ROCm concurrent-training control; no baseline was retrained. One seed and exploratory repeated leaderboard use do not establish significance or an independent final-test result. C4 versus C2 isolates the informed sampling mixture more directly than C1 versus C2, which changes loss weighting and sampling; concurrent GPU execution and source versions across older experiments remain limitations.

## Outcome and sampling cost

C2 has the highest Private among these four (0.51224), still0.06736 below historical baseline and0.13776 below the target. C2/C4 improve some source metrics but both remain below baseline on both leaderboards; source improvement does not establish real-domain generalization. Do not promote C1/C2/C4/C10 as defaults or combine them merely because source Dice is high. C1 stronger weighting is not supported by this real-domain result; the result cannot identify its unique causal mechanism.

Across all40 realized pre-augmentation sampler logs, C2 covers61.7151%-62.6163% distinct images per epoch, maximum9 repeats; C4 covers61.8272%-62.7450%, maximum10 repeats. Mean Water exposure is2.0581%/1.9069%, versus native1.5123%. Exposure changes and reduced scene coverage are measured costs, not prediction improvements or proof of the cause of Kaggle degradation. Full epoch logs remain on server; aggregate numbers are in sampling_summary.json. Regions use eight-connected semantic components, not instances; Other is excluded from small-region sampling. Training-only thresholds are frozen and region matching includes false positives and ignore255.

## Resource cost

| Method | Active epoch hours | Peak allocated MiB |
|---|---:|---:|
| C1 | 8.882 | 2116.63 |
| C2 | 8.838 | 2116.63 |
| C4 | 8.932 | 2116.63 |
| C10 | 9.547 | 2116.63 |

Epoch timing includes training, validation and sampler-exposure bookkeeping, excludes user pause gaps, initial preparation and later submission processing. Paired timings overlap and must not be summed as wall-clock speedup; allocated memory excludes driver and other processes. No throughput superiority claim is made.

## Fixed source failure examples

These are selected worst cases within a fixed32-image source subset, not real-test labels or full-dataset error frequencies. Count objects are semantic regions; a size-bin F1 of0 does not imply no class pixels were predicted. Matching is performed before size bucketing, so matched_pred and matched_truth can differ across bins. A zero-truth/positive-prediction bin is a false-positive case, not a missed-object case. Per-method error_summary.json preserves precision/recall/F1 including null recall. Images remain in ignored downloaded outputs and are not committed.

| Method/class small bin | Image | Pred/truth | Matched pred/truth | F1 |
|---|---|---:|---:|---:|
| C1/buildings_small | 512-2/0000021274-1 | 12/6 | 3/2 | 0.2857 |
| C1/trees_small | 512-1/0000003501-1 | 4/5 | 0/0 | 0.0000 |
| C1/water_small | 512-1/0000004103-1 | 1/0 | 0/0 | 0.0000 |
| C2/buildings_small | 512-1/0000004103-1 | 5/5 | 2/2 | 0.4000 |
| C2/trees_small | 512-1/0000003501-1 | 6/5 | 1/0 | 0.0000 |
| C2/water_small | 512-1/0000004103-1 | 1/0 | 0/0 | 0.0000 |
| C4/buildings_small | 512-2/0000021274-1 | 12/6 | 3/3 | 0.3333 |
| C4/trees_small | 512-1/0000003501-1 | 5/5 | 1/0 | 0.0000 |
| C4/water_small | 512-3/0000004100-1 | 2/4 | 1/1 | 0.3333 |
| C10/buildings_small | 512-3/0000006163-1 | 2/4 | 1/1 | 0.3333 |
| C10/trees_small | 512-1/0000003501-1 | 4/5 | 0/0 | 0.0000 |
| C10/water_small | 512-1/0000004103-1 | 1/0 | 0/0 | 0.0000 |

## Reproducibility, interfaces and next question

Every selected best checkpoint was independently re-evaluated on6020 source validation images; common metrics match exactly. Best/last model,140 optimizer states, AMP and40 history entries were audited; each946-image/3784-row CSV was native-dimension/RLE roundtrip validated. Official read-only history independently confirms exactly one run marker/ref. Main and supplemental artifact downloads were SHA-verified. Full originals, checkpoints, CSV and panels are in outputs/remote_runs/<run>; convenient CSV copies are in outputs/submissions. Generated validation score=null snapshots are preserved; official scores remain separate. Raw upload receipts, signed upload URLs, credentials, raw datasets and weights are excluded from Git.

C1/C2/C4 operate through existing loss/dataset flags. C10 uses optional scale_consistency.objective=supervised_ce; absent objective retains legacy KL, and all-disabled behavior remains baseline. Current C10 validation intentionally forbids stacking A/B/C modules; joint A/B experiments require a separately authorized config-validation extension, fixed comparison and tests, not simply toggling a flag. BGSF is an independent feature branch/checkout and its experiment is not modified by this report.

Recommended next C question: with all24080 training images visited exactly once per epoch, does class-aware batch composition improve minority/small-region performance compared with replacement sampling? It retains scene coverage while isolating batch-composition effects. This is a future hypothesis, not implemented/trained here, not guaranteed effective, and requires new budget. Broader A/B work can address source appearance versus shape stability; no target-derived color statistics, label priors or leaderboard thresholds are fitted in this phase.

Windows operational note: an isolated sidecar already used bounded atomic-JSON replacement retries (WinError5/32/33) during C8/downloads. The tested helper is now promoted into versioned code after all server runs ended; it changes file-writing resilience, not training numerics or Kaggle POST retry policy. Training checkpoints continue to identify their original source commit.
