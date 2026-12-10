# C training-data diagnosis

Training split only: 24,080 images. Labels: 0 Other, 1 Buildings, 2 Water, 3 Trees; 255 ignored.

| Class | Valid pixels | Pixel share | Images containing class | Eight-connected regions |
|---|---:|---:|---:|---:|
| Other | 2,595,717,476 | 41.12970% | 24,080 / 24,080 | 27,923,210 |
| Buildings | 1,738,735,077 | 27.55063% | 24,080 / 24,080 | 1,892,515 |
| Water | 95,442,681 | 1.51231% | 10,185 / 24,080 | 63,697 |
| Trees | 1,881,157,782 | 29.80735% | 24,080 / 24,080 | 1,389,734 |

Ignored pixels: 1,374,504, excluded from the class-share denominator. These are semantic regions, not object instances. Adjacent same-class objects may merge, and label fragments may produce tiny regions.

The legacy presence sampler is not uniform: its probability range is 0.0000311462 to 0.0000556921 (max/min about 1.79), and its effective sample size is 22,188 out of 24,080. Three classes occur in every image, so only Water presence distinguishes image weights; presence alone cannot express within-image pixel imbalance or region scale. The minimum change for C2 is to use foreground pixel fractions relative to global training fractions, while keeping probability clipping and a 50% uniform mixture. This diagnosis does not establish that the new sampler outperforms the legacy sampler.

| Method | Water pixels in simulated draws | Unique fraction | Max repeats |
|---|---:|---:|---:|
| class | 2.04761% | 62.25498% | 7 |
| scale | 1.73348% | 61.47010% | 8 |
| csas | 1.92504% | 62.12209% | 7 |

Uniform original pixel composition: Water 1.51231%. Original presence sampler simulation: Water 2.03301%.
Simulations use NumPy seed 42; these are exposure diagnostics, not model results. Actual per-epoch Torch sampler draws are recorded separately before geometric augmentation.

CE weights (Other, Buildings, Water, Trees): [0.8745636200598403, 1.0685710658000123, 2.6236908601795212, 1.0273241712333743]

Thresholds are fixed from training statistics after separating regions below 16 pixels at 512x512 as micro.
Small/medium upper normalized-area thresholds: [None, [0.002178192138671875, 0.0065765380859375], [0.009402275085449219, 0.021209716796875], [0.001338958740234375, 0.00972747802734375]]

Changing sample exposure does not prove segmentation gains or target-domain generalization.

## Reproduction and cache

Run from the repository root:

```bash
python -m scripts.analyze_data --data-root ../data/syntheworld --output logs/c_train_statistics_v2.json --cache logs/class_scale_cache
python -m scripts.diagnose_c --statistics logs/c_train_statistics_v2.json --output logs/c_sampling_diagnostics.json
python -m scripts.plot_c_diagnosis --statistics logs/c_train_statistics_v2.json --sampling logs/c_sampling_diagnostics.json --output outputs/c_data_figures
```

The first command writes the aggregate JSON plus `c_train_statistics_v2_per_image.json`, which contains each image's class pixel counts and component areas. The per-image artifact and content-addressed cache stay outside Git. Initial analysis is expensive; subsequent runs still verify label content once at startup, but reuse component statistics and never scan all labels each epoch. The cache binds the train manifest, label SHA-256 values, statistics configuration and implementation digest. Changing any bound input invalidates reuse. Validation labels are excluded from this operation.

The experiment fingerprint is `474c395a43e94fec83d756b237d88f21ae6e117aff2a5e9b77d463365c8a34ba`. Aggregate source records are archived in `docs/results/c_train_statistics.json` and `docs/results/c_sampling_diagnostics.json`. Every training run also saves actual per-epoch sampling exposure, including sample counts, coverage and repeats, in `sampling_epoch_*.json`; the table above is a seed-42 NumPy simulation, not those actual Torch draws.
