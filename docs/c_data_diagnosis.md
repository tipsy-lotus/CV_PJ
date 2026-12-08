# C training-data diagnosis

Training split only: 24,080 images. Labels: 0 Other, 1 Buildings, 2 Water, 3 Trees; 255 ignored.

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
